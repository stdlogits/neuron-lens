"""Causal checks of write-side lens reads: does a lens predict what an MLP neuron's pole does?

``measure`` (GPU) runs, for a sample of MLP neurons per layer and both poles, with no lens:

- **steering:** ``s·α·W_down[:, n]`` added to layer ``L``'s MLP output at every valid position
  (``[16, T)``, as the lenses) of neutral contexts (the first full-length documents of the DCLM
  activation slice), at ``α`` = 1× and 4× the pole's typical high activation (``act_top`` in the
  catalog's ``acts`` table). Saved: the mean change in log-probs over
  the valid positions and contexts, ``[V]`` per pole and dose, against an unsteered row in the
  same batch (so batch-shape differences in bf16 kernels do not enter). Adding at every position and
  averaging over outputs sums over offsets, as the R-lens does.
- **ablation in context:** the neuron set to 0 at the position where the pole peaks in each of its
  first ``--top-contexts`` top documents (the ``acts`` table's ``top_doc`` and ``top_pos``). Saved:
  what the firing contributes (clean − ablated log-probs) at that position and summed over it and
  the next ``WINDOW`` positions, averaged over contexts, and the change in log-prob of the token that
  actually comes next.

The doses and ablation sites come from the catalog (the ``acts`` tables; documents from
``catalog.documents``), and every input is saved with the results: the steering contexts, ``α``, and
each ablation's document and position (``top_doc``, ``top_pos``: rows of ``docs.parquet``), so the file
reproduces on its own. ``measure`` saves its progress every ``--save-minutes`` and resumes when rerun.

``score`` (any device) compares each lens's read of ``s·W_down[:, n]`` (its logits
``W_U (γ ⊙ norm(J_L w))``) with those vectors: the Pearson correlation over the vocabulary (tokens
seen 5+ times in the activation corpora) and the top-10 overlap, per layer and lens. The control
pairs each pole's vectors with the read of the next random neuron of the same layer: what any
write of that layer shares (the common mode). A pole's read **predicts** a target when its r passes
the 99th percentile of the control's, pooled over layers (§3: from L5, 95-100% of random poles' writes
predict their 1× steering); the per-layer share of poles that do, and of control pairs (chance).
The per-layer medians and shares use the random picks only; the named poles are listed one by one.

Gemma 4 12B (``NEURON_LENS_MODEL=google/gemma-4-12B``; OLMo 2 and 3 alike): the MLP output passes a post-feedforward
RMSNorm before the residual, so the push is added after it: ``s·α·γ_post ⊙ W_down[:, n]`` times the
norm's scale at each position, the write as it reaches the residual (the lenses' LN rule; the layer
scalar is the model's own); log-probs are after the final softcap; no named poles, random ones only.

    python scripts/checks/causal_lens.py measure
    python scripts/checks/causal_lens.py score  # logit, J (Qwen3-8B) and record
    python scripts/pipeline/fit_lenses.py --lens R --model Qwen/Qwen3-8B --corpus act-chat-qwen3-8b.jsonl --docs 500 --targets out
    python scripts/checks/causal_lens.py score --lenses record#even,record#odd,fit:r-qwen3-8b-L35-act-chat-qwen3-8b \
        --tag chat-vs-dclm  # §1: the chat lens against the halves of the lens of record
    NEURON_LENS_MODEL=google/gemma-4-12B python scripts/checks/causal_lens.py measure --per-layer 24
    NEURON_LENS_MODEL=google/gemma-4-12B python scripts/checks/causal_lens.py score --lenses logit,record
"""
import argparse
import itertools
import json
import os
import random
import time

import pyarrow.parquet as pq
import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from neuron_lens import device as dev_util
from neuron_lens.models import anatomy, experts, geometry, projections, registry
from neuron_lens.data.catalog import MODEL, column, documents, kept, neuron_table
from neuron_lens.data.corpus import act_file, act_slices, lens_docs
from neuron_lens.data.known import EXTERNAL, KNOWN
from neuron_lens.paths import CORPUS_DIR, DATA, SUMMARY
from relp.rules import norm_eps, norm_weight
from neuron_lens.data.stats import pearson

SKIP_FIRST = 16
WINDOW = 8
DOSES = (1.0, 4.0)
PASS_Q = 0.99  # a read predicts its pole's effect past this quantile of the control's r
CAUSAL = DATA / "causal"
SIGNS = geometry.signs(MODEL)  # the poles


def random_neurons(n_layers: int, f: int, per_layer: int, seed: int = 0) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    return [(l, n) for l in range(n_layers) for n in sorted(rng.sample(range(f), per_layer))]


def sample_neurons(n_layers: int, f: int, per_layer: int, seed: int = 0) -> list[tuple[int, int]]:
    """``per_layer`` random neurons of every layer, plus the known and outside-labelled ones (Qwen3-8B's)."""
    if MODEL != registry.QWEN:
        return random_neurons(n_layers, f, per_layer, seed)
    named = {(l, n) for l, n, _ in KNOWN.values()} | {(l, n) for _, _, l, n, _ in EXTERNAL}
    return sorted(set(random_neurons(n_layers, f, per_layer, seed)) | named)


def named_poles() -> dict[tuple[int, int, int], str]:
    """(layer, neuron, sign) -> label for the known and outside-labelled poles (both, if unsigned)."""
    if MODEL != registry.QWEN:
        return {}
    named = {(l, n, s): f"persona experiment: {name}" for name, (l, n, s) in KNOWN.items()}
    for source, label, l, n, s in EXTERNAL:
        for sign in ((s,) if s else (1, -1)):
            named.setdefault((l, n, sign), f"{source}: {label}")
    return named


def _can_prefix_cache(model) -> bool:
    """Whether ``model`` is a sequential decoder stack whose layers ``0..l-1`` can be prefix-cached across
    steering/ablation conditions (including Gemma 4 with PLE and cross-layer KV sharing; excludes BAR models
    like Sprout whose ``readout_router`` consumes every intermediate block)."""
    if not isinstance(getattr(model, "layers", None), torch.nn.ModuleList):
        return False
    if hasattr(model, "readout_router") or getattr(model.config, "routing_block_size", 0):
        return False
    return True


class _SkipLayer(torch.nn.Module):
    """Identity placeholder for prefix-cached decoder layers; the final skipped layer injects cached ``out``."""

    def __init__(self, out: torch.Tensor | None = None):
        super().__init__()
        self.out = out

    def forward(self, hidden_states, *args, **kwargs):
        return hidden_states if self.out is None else self.out


def _forward_from(model, layer: int, input_ids: torch.Tensor, prefix_h: torch.Tensor | None,
                  attention_mask: torch.Tensor | None = None,
                  shared_kv_states: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None) -> torch.Tensor:
    """Run ``model(input_ids=input_ids, ..., use_cache=False).last_hidden_state``, skipping ``layers[:layer]`` when
    ``layer > 0`` and ``prefix_h`` (the cached input to ``layers[layer]`` at batch shape ``input_ids.shape[0]``) is given.
    For models with cross-layer KV sharing (e.g. Gemma 4), ``shared_kv_states`` seeds any ``store``-layer KV entries
    produced before ``layer``."""
    kw: dict = {"input_ids": input_ids, "use_cache": False}
    if attention_mask is not None:
        kw["attention_mask"] = attention_mask
    if shared_kv_states:
        kw["shared_kv_states"] = dict(shared_kv_states)
    if layer == 0 or prefix_h is None:
        return model(**kw).last_hidden_state
    mods = model.layers._modules
    orig = [mods[str(j)] for j in range(layer)]
    pass_mod = _SkipLayer()
    for j in range(layer - 1):
        mods[str(j)] = pass_mod
    mods[str(layer - 1)] = _SkipLayer(prefix_h)
    try:
        return model(**kw).last_hidden_state
    finally:
        for j, m in enumerate(orig):
            mods[str(j)] = m


def _ablate_batch_forward(model, layer: int, clean_ids: torch.Tensor, clean_attn: torch.Tensor,
                          pos_t: torch.Tensor, neu_t: torch.Tensor, *, can_cache: bool,
                          offload_mgr=None) -> torch.Tensor:
    """Run clean (rows ``0..n-1``) and ablated (rows ``n..2n-1``) sequences for one ablation batch.
    When ``can_cache`` and ``layer > 0``, layers ``0..layer-1`` run once on the ``n`` clean rows, the
    residual (and any Gemma 4 ``shared_kv_states``) is duplicated ``[h, h]`` at ``layer``, and
    ``_forward_from(layer, ...)`` runs the rest."""
    n = len(clean_ids)
    ids_2x = torch.cat([clean_ids, clean_ids], dim=0)
    attn_2x = torch.cat([clean_attn, clean_attn], dim=0)
    rows = torch.arange(n, 2 * n, device=clean_ids.device)
    prefix_h = None
    prefix_kv = None
    if can_cache and layer > 0:
        cap: dict = {}

        class _StopPrefix(Exception):
            pass

        def _cap_and_stop(m, a, kw):
            cap["h"] = (a[0] if a else kw["hidden_states"]).detach()
            skv = kw.get("shared_kv_states")
            if skv:
                cap["kv"] = {k: (ks.detach(), vs.detach()) for k, (ks, vs) in skv.items()}
            raise _StopPrefix

        ch = model.layers[layer].register_forward_pre_hook(_cap_and_stop, with_kwargs=True, prepend=True)
        try:
            try:
                model(input_ids=clean_ids, attention_mask=clean_attn, use_cache=False)
            except _StopPrefix:
                pass
        finally:
            ch.remove()
            if offload_mgr is not None:
                offload_mgr.restore()
        h = cap["h"]
        prefix_h = torch.cat([h, h], dim=0)
        if "kv" in cap:
            prefix_kv = {k: (torch.cat([ks, ks], dim=0), torch.cat([vs, vs], dim=0)) for k, (ks, vs) in cap["kv"].items()}
    hooks = _ablation(model.layers[layer], rows, pos_t, neu_t)
    try:
        return _forward_from(model, layer, ids_2x, prefix_h, attention_mask=attn_2x, shared_kv_states=prefix_kv)
    finally:
        for h in hooks:
            h.remove()
        if offload_mgr is not None:
            offload_mgr.restore()


def _capture_prefix(model, ctx: torch.Tensor, layers: list[int], offload_mgr=None,
                    shared_kv_out: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] | None = None) -> dict[int, torch.Tensor]:
    """Capture the unsteered input tensor entering each layer in ``layers`` (all ``> 0``) on ``ctx``, stored on CPU.
    When ``shared_kv_out`` is provided, also records any Gemma 4 ``shared_kv_states`` present at each layer (sharing
    CPU copies across layers that observe the same stored KV tensors)."""
    want = sorted({l for l in layers if l > 0})
    if not want:
        return {}
    cap: dict[int, torch.Tensor] = {}
    kv_dedup: dict[tuple[str, int, int], tuple[torch.Tensor, torch.Tensor]] = {}

    def _cap(m, a, kw, l: int) -> None:
        cap[l] = (a[0] if a else kw["hidden_states"]).detach().cpu()
        if shared_kv_out is not None:
            skv = kw.get("shared_kv_states")
            if skv:
                snap: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                for k, (ks, vs) in skv.items():
                    key = (k, id(ks), id(vs))
                    if key not in kv_dedup:
                        kv_dedup[key] = (ks.detach().cpu(), vs.detach().cpu())
                    snap[k] = kv_dedup[key]
                shared_kv_out[l] = snap

    hooks = [
        model.layers[l].register_forward_pre_hook(lambda m, a, kw, l=l: _cap(m, a, kw, l), with_kwargs=True)
        for l in want
    ]
    try:
        with torch.inference_mode():
            model(input_ids=ctx, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
        if offload_mgr is not None:
            offload_mgr.restore()
    return cap


def _steer_mean_lsm(lm_head, hs: torch.Tensor, V: int, chunk: int | None = None) -> torch.Tensor:
    """Mean log-softmax over positions for each condition in ``hs`` ``[n_cond, n_pos, d]``, batching ``lm_head``
    across conditions while keeping peak logit buffer bounded."""
    n_cond, n_pos, d = hs.shape
    dev = hs.device
    if chunk is None:
        target_bytes = (1024 * 2**20) if dev_util.is_accel(dev) else (256 * 2**20)
        chunk = max(1024, min(4096, target_bytes // max(V * 4, 1)))
        if n_pos <= chunk:
            chunk = max(n_pos, (chunk // n_pos) * n_pos)
    hs_flat = hs.reshape(n_cond * n_pos, d)
    mean = torch.zeros(n_cond, V, device=dev, dtype=torch.float32)
    for off, lsm in lsm_chunks(lm_head, hs_flat, chunk=chunk):
        m = len(lsm)
        if off % n_pos == 0 and m % n_pos == 0:
            c0 = off // n_pos
            k = m // n_pos
            mean[c0:c0 + k] += lsm.view(k, n_pos, V).sum(1)
        else:
            cond_idx = torch.arange(off, off + m, device=dev, dtype=torch.long) // n_pos
            mean.index_add_(0, cond_idx, lsm)
    mean /= n_pos
    return mean


def lsm_chunks(lm_head, h: torch.Tensor, chunk: int = 1024):
    """Log-softmax of ``lm_head(h)`` rows in fp32 (after Gemma's final softcap), ``chunk`` rows at a time."""
    for s in range(0, h.shape[0], chunk):
        yield s, torch.log_softmax(registry.cap(MODEL, lm_head(h[s:s + chunk]).float()), dim=-1)


def _ablate_lsm_chunk_size(V: int) -> int:
    """Vocab-bounded row chunk for streaming ablation log-softmax (``<= 256 MiB`` per chunk, ``>= 64`` rows)."""
    return max(64, (256 << 20) // max(1, V * 4))


def _ablate_accumulate_lsm(
    lm_head,
    h_clean: torch.Tensor,
    h_abl: torch.Tensor,
    lens: list[int],
    key_ids: list[int],
    nxt_toks: list[int],
    sums_pos: torch.Tensor,
    sums_win: torch.Tensor,
    V: int,
    *,
    chunk: int | None = None,
) -> torch.Tensor:
    """Stream clean/ablated ``lm_head`` log-softmax in vocab-bounded chunks and accumulate ``sums_pos``,
    ``sums_win`` in-place without materializing full ``lsm_all`` or ``diff_all`` buffers. Returns a CPU
    ``[len(lens)]`` tensor of ``dlogp_next`` values (NaN where ``nxt_toks[r] < 0``)."""
    dev = h_clean.device
    n_tok = len(h_clean)
    n_part = len(lens)
    dlogp = torch.full((n_part,), float("nan"), dtype=torch.float32)
    if n_tok == 0:
        return dlogp
    row_chunk = _ablate_lsm_chunk_size(V) if chunk is None else chunk
    starts = [0] + list(itertools.accumulate(lens[:-1]))
    starts_t = torch.tensor(starts, device=dev, dtype=torch.long)
    lens_t = torch.tensor(lens, device=dev, dtype=torch.long)
    key_t = torch.tensor(key_ids, device=dev, dtype=torch.long)
    win_keys = key_t.repeat_interleave(lens_t)
    nxt_t = torch.tensor(nxt_toks, device=dev, dtype=torch.long)
    for c0 in range(0, n_tok, row_chunk):
        c1 = min(c0 + row_chunk, n_tok)
        diff = torch.log_softmax(registry.cap(MODEL, lm_head(h_clean[c0:c1]).float()), dim=-1)
        lsm_a = torch.log_softmax(registry.cap(MODEL, lm_head(h_abl[c0:c1]).float()), dim=-1)
        diff.sub_(lsm_a)
        del lsm_a
        sums_win.index_add_(0, win_keys[c0:c1], diff)
        in_blk = (starts_t >= c0) & (starts_t < c1)
        if in_blk.any():
            r_idx = in_blk.nonzero(as_tuple=True)[0]
            local_off = starts_t[r_idx] - c0
            diff_pos_blk = diff[local_off]
            sums_pos.index_add_(0, key_t[r_idx], diff_pos_blk)
            has_nxt = nxt_t[r_idx] >= 0
            if has_nxt.any():
                r_nxt = r_idx[has_nxt]
                vals = diff_pos_blk[has_nxt, nxt_t[r_nxt]].cpu()
                dlogp[r_nxt.cpu()] = vals
            del diff_pos_blk
        del diff
    return dlogp


def _to_text_device(lm, model, device) -> None:
    """Move only the text decoder stack and output head to ``device`` (leaving unused vision/audio towers on CPU)."""
    model.to(device)
    lm_head = lm.get_output_embeddings() if callable(getattr(lm, "get_output_embeddings", None)) else getattr(lm, "lm_head", None)
    if lm_head is not None and lm_head is not model:
        lm_head.to(device)


def catalog_top(layers, f: int, k: int) -> dict:
    """Per layer: each pole's ``act_top`` ``[P, f]`` and its first ``k`` top firings (``top_doc``,
    ``top_pos``, ``top_val``, ``[P, f, k]``), from the catalog's ``acts`` tables (``+`` poles first)."""
    out = {}
    for layer in layers:
        t = pq.read_table(neuron_table("acts", layer), columns=["act_top", "top_doc", "top_pos", "top_val"])
        out[layer] = {"act_top": torch.from_numpy(t.column("act_top").to_numpy().copy()).view(len(SIGNS), f),
                      **{c: column(t, c, k).view(len(SIGNS), f, k) for c in ("top_doc", "top_pos", "top_val")}}
    return out


def _down(blk):
    return anatomy.module(blk, anatomy.parts(blk).down)


def _write(blk):
    """``write(n)`` ``[d]``: neuron ``n``'s ``W_down`` column, a dense or a sparse layer's (``experts.Rows``)."""
    if experts.sparse(blk):
        rows = experts.layer_rows(blk)["write"]
        return lambda n: rows[torch.tensor([n], device=rows.experts.device)][0].to(rows.experts.dtype)
    wd = _down(blk).weight
    return lambda n: wd[:, n]


def _scaled(write, g: torch.Tensor):
    """``write(n)`` times ``g`` (a norm's scale on the MLP's output), in the write's dtype."""
    def scaled(n):
        w = write(n)
        return (g * w.float()).to(w.dtype)
    return scaled


def _ablation(blk, rows: torch.Tensor, pos: torch.Tensor, neu: torch.Tensor) -> list:
    """Hooks that zero neuron ``neu[r]``'s activation at row ``rows[r]``, position ``pos[r]``: a dense MLP's at its down
    projection's input; a sparse one's by taking its write at that activation (``experts.Routed``, its routing weight
    included) back off the MLP's output without materializing a dense ``[ctx_batch, f]`` tensor."""
    if not experts.sparse(blk):
        def ablate(mod, a):
            x = a[0].clone()
            x[rows, pos, neu] = 0
            return (x,)
        return [_down(blk).register_forward_pre_hook(ablate)]
    got = {}

    def target_rows(shape):
        B_s, T_s = shape
        mask = torch.zeros(B_s * T_s, dtype=torch.bool, device=rows.device)
        mask[rows * T_s + pos] = True
        return mask

    tap = experts.Tap(blk.mlp, lambda r: got.__setitem__("r", r), rows=target_rows, compact=True)
    write = experts.layer_rows(blk)["write"]

    def subtract(mod, a, o):
        T = o.shape[1]
        r = got.pop("r")
        E, I = r.E, r.I
        flat_r = rows.long() * T + pos.long()
        neu_l = neu.long()
        act = torch.zeros(len(rows), device=o.device, dtype=torch.float32)
        if len(r.rows) > 0:
            r_key = r.rows * E + r.expert
            order = torch.argsort(r_key)
            r_key_s = r_key[order]
            is_routed = neu_l < E * I
            e_q = (neu_l // I).clamp_max(E - 1)
            i_q = neu_l % I
            q_key = flat_r * E + e_q
            idx = torch.searchsorted(r_key_s, q_key)
            idx_c = idx.clamp_max(len(r_key_s) - 1)
            hit = is_routed & (idx < len(r_key_s)) & (r_key_s[idx_c] == q_key)
            act = torch.where(hit, r.act[order[idx_c], i_q], act)
        if r.shared is not None:
            is_shared = neu_l >= E * I
            sh_i = (neu_l - E * I).clamp(0, r.shared.shape[1] - 1)
            act = torch.where(is_shared, r.shared[flat_r, sh_i], act)
        o = o.clone()
        o[rows, pos] -= (act[:, None] * write[neu]).to(o.dtype)
        return o
    return tap.hooks + [blk.mlp.register_forward_hook(subtract)]


class _LayerOffload:
    """Keep layers ``0..keep-1`` and the text stack's non-layer modules (embeddings, norm, rotary_emb, lm_head — not
    multimodal vision/audio towers) on ``device`` and stream remaining decoder layers one at a time from pinned host
    RAM during forward passes, prefetching the next offloaded layer asynchronously on a CUDA stream."""

    def __init__(self, lm, model, device: torch.device | str, keep: int):
        self.model, self.dev, self.keep = model, torch.device(device), keep
        self.active: int | None = None
        self.prefetch_stream = torch.cuda.Stream(device=self.dev) if (self.dev.type == "cuda" and torch.cuda.is_available()) else None
        self._prefetched: dict[int, tuple[list[torch.Tensor], torch.cuda.Event]] = {}
        layer_ids = {id(t) for lay in model.layers for t in (*lay.parameters(), *lay.buffers())}
        lm_head = lm.get_output_embeddings() if callable(getattr(lm, "get_output_embeddings", None)) else None
        if lm_head is None:
            lm_head = getattr(lm, "lm_head", None)
        text_roots = [model] + ([lm_head] if lm_head is not None and lm_head is not model else [])
        self._moved: list[tuple[torch.Tensor, torch.Tensor]] = []
        moved_ids: set[int] = set()

        def _move(t: torch.Tensor) -> None:
            tid = id(t)
            if tid not in moved_ids:
                moved_ids.add(tid)
                self._moved.append((t, t.data))
                t.data = t.data.to(self.dev)

        for root in text_roots:
            for t in (*root.parameters(), *root.buffers()):
                if id(t) not in layer_ids:
                    _move(t)
        self.saved: dict[int, list[tuple[torch.Tensor, torch.Tensor]]] = {}
        self.hooks = []
        for i, lay in enumerate(model.layers):
            if i < keep:
                for t in (*lay.parameters(), *lay.buffers()):
                    _move(t)
                continue
            for b in lay.buffers():
                if not b.is_floating_point():
                    _move(b)
            ts = [t for t in (*lay.parameters(), *lay.buffers()) if t.is_floating_point()]
            if self.dev.type == "cuda":
                for t in ts:
                    t.data = t.data.pin_memory()
            self.saved[i] = [(t, t.data) for t in ts]
            self.hooks.append(lay.register_forward_pre_hook(lambda m, a, i=i: self.enter(i)))
            self.hooks.append(lay.register_forward_hook(lambda m, a, o, i=i: self.exit(i)))

    def _prefetch(self, i: int) -> None:
        if self.prefetch_stream is None or i not in self.saved or i in self._prefetched:
            return
        with torch.cuda.stream(self.prefetch_stream):
            dev_ts = [orig.to(self.dev, non_blocking=True) for _, orig in self.saved[i]]
            ev = torch.cuda.Event()
            ev.record(self.prefetch_stream)
        self._prefetched[i] = (dev_ts, ev)

    def enter(self, i: int) -> None:
        if self.active == i:
            return
        if self.active is not None:
            self.exit(self.active)
        if i in self._prefetched:
            dev_ts, ev = self._prefetched.pop(i)
            cur_s = torch.cuda.current_stream(self.dev)
            cur_s.wait_event(ev)
            for (t, _), dt in zip(self.saved[i], dev_ts):
                dt.record_stream(cur_s)
                t.data = dt
        else:
            for t, orig in self.saved[i]:
                t.data = orig.to(self.dev, non_blocking=True)
        self.active = i
        self._prefetch(i + 1)

    def exit(self, i: int) -> None:
        if self.active != i:
            return
        la = getattr(self.model.layers[i], "linear_attn", None)
        if la is not None and hasattr(la, "_qkv_cat_cache"):
            delattr(la, "_qkv_cat_cache")
        for t, orig in self.saved[i]:
            t.data = orig
        self.active = None

    def restore(self) -> None:
        if self.active is not None:
            self.exit(self.active)
        if self._prefetched:
            if self.prefetch_stream is not None:
                self.prefetch_stream.synchronize()
            self._prefetched.clear()

    def remove(self) -> None:
        self.restore()
        self.prefetch_stream = None
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        for t, orig in self._moved:
            t.data = orig
        self._moved.clear()


def measure(args) -> None:
    device = args.device
    dev_util.enable_tf32(device)
    tok = AutoTokenizer.from_pretrained(args.model)
    lm = AutoModelForCausalLM.from_pretrained(args.model, dtype=registry.half_dtype(AutoConfig.from_pretrained(args.model)))
    lm = lm.eval().requires_grad_(False)
    from relp.adapters import decoder_stack
    model, lm_head = decoder_stack(lm), lm.get_output_embeddings()
    offload_mgr = _LayerOffload(lm, model, device, args.offload) if args.offload is not None else None
    if offload_mgr is None:
        _to_text_device(lm, model, device)
    NP = len(SIGNS)
    L, f = len(model.layers), experts.stack_width(model)  # a sparse layer's experts' neurons, then its shared expert's
    picks = sample_neurons(L, f, args.per_layer)
    if args.layers:
        picks = [(l, n) for l, n in picks if l in {int(x) for x in args.layers.split(',')}]
    K = args.top_contexts
    top = catalog_top(sorted({l for l, _ in picks}), f, K)
    tokens = documents(args.model)
    ctx_len = min(args.ctx_len, getattr(registry.text_config(args.model), "max_position_embeddings", args.ctx_len))
    ctx = lens_docs(act_file(act_slices(args.model)[0], args.model), tok, 4 * args.contexts, ctx_len, ctx_len)[:args.contexts]
    ctx = torch.tensor(ctx, device=device)
    C, T = ctx.shape
    V = lm_head.weight.shape[0]
    P = len(picks)
    meta = {"model": args.model, "contexts_from": "catalog", "docs": len(tokens), "per_layer": args.per_layer,
            "contexts": C, "ctx_len": T, "doses": list(DOSES), "window": WINDOW, "top_contexts": K}
    path = CAUSAL / f"{registry.stem(args.model)}-causal.pt"
    partial = path.with_name(f"{path.stem}-partial.pt")
    if partial.exists():
        out = torch.load(partial, weights_only=False)
        assert out["meta"] == meta and out["picks"] == picks and torch.equal(out["contexts"], ctx.cpu()), \
            f"{partial} is another run's"
        print(f"resuming {partial}: steering done at {out['done']['steer']}, ablation at {out['done']['ablate']}",
              flush=True)
    else:
        out = {"meta": meta, "picks": picks, "contexts": ctx.cpu(),
               "alpha": torch.tensor([[top[l]["act_top"][p, n].clamp_min(0).item() for p in range(NP)] for l, n in picks]),
               "steer": torch.zeros(P, NP, len(DOSES), V, dtype=torch.float16),
               "ablate_pos": torch.zeros(P, NP, V, dtype=torch.float16),
               "ablate_win": torch.zeros(P, NP, V, dtype=torch.float16),
               "dlogp_next": torch.full((P, NP, K), float("nan")),
               "fired": torch.zeros(P, NP, K),
               "top_doc": torch.full((P, NP, K), -1, dtype=torch.int32),
               "top_pos": torch.full((P, NP, K), -1, dtype=torch.int16),
               "done": {"steer": [], "ablate": []}}
    CAUSAL.mkdir(parents=True, exist_ok=True)
    saved = time.perf_counter()

    def checkpoint() -> None:
        nonlocal saved
        if time.perf_counter() - saved > 60 * args.save_minutes:
            torch.save(out, partial.with_suffix(".tmp"))  # a save cut short leaves the last checkpoint whole
            os.replace(partial.with_suffix(".tmp"), partial)
            saved = time.perf_counter()

    # Steering: conditions (pick, pole, dose), args.cond_batch per forward pass, one layer at a time.
    alpha, steer = out["alpha"], out["steer"]
    todo_steer = [l for l in range(L) if l not in out["done"]["steer"] and any(pl == l for pl, _ in picks)]
    prefix_kv: dict[int, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
    prefix_cache = (
        _capture_prefix(model, ctx, todo_steer, offload_mgr, shared_kv_out=prefix_kv)
        if (_can_prefix_cache(model) and todo_steer)
        else {}
    )
    t0 = time.perf_counter()
    for layer in range(L):
        conds = [(i, p, di) for i, (l, n) in enumerate(picks) if l == layer
                 for p in range(NP) for di in range(len(DOSES))]
        if not conds or layer in out["done"]["steer"]:
            continue
        blk = model.layers[layer]
        wd = _write(blk)  # a neuron's column of W_down, [d]
        post = projections.mlp_norm(blk)  # a norm on the MLP's output (Gemma 4's, OLMo's), or none
        if post is not None:  # what reaches the residual per unit activation: γ_post ⊙ W_down (its scale per position below)
            wd = _scaled(wd, norm_weight(post).float())
        base_h = prefix_cache.pop(layer, None)
        base_h_dev = None if base_h is None else base_h.to(device)
        base_kv = prefix_kv.pop(layer, None)
        base_kv_dev = (
            None
            if base_kv is None
            else {k: (ks.to(device), vs.to(device)) for k, (ks, vs) in base_kv.items()}
        )
        for s in range(0, len(conds), args.cond_batch):
            part = conds[s:s + args.cond_batch]
            # Row 0 is unsteered: the reference, at the same batch shape as the steered rows.
            delta = torch.stack([torch.zeros_like(wd(0))] + [
                SIGNS[p] * DOSES[di] * alpha[i, p].item() * wd(picks[i][1])
                for i, p, di in part])  # [1 + n_c, d]
            rows = delta.to(device).repeat_interleave(C, 0)[:, None, :]
            posmask = (torch.arange(T, device=device) >= SKIP_FIRST)[None, :, None].to(rows.dtype)
            if post is not None:  # after the norm on the MLP's output, at its scale: the LN rule's write
                hook = post.register_forward_hook(lambda mod, a, o, post=post: o + rows * posmask * torch.rsqrt(
                    a[0].float().pow(2).mean(-1, keepdim=True) + norm_eps(post)).to(o.dtype))
            else:
                hook = blk.mlp.register_forward_hook(lambda mod, a, o: o + rows * posmask)
            try:
                with torch.inference_mode():
                    pref = None if base_h_dev is None else base_h_dev.repeat(len(delta), 1, 1)
                    pref_kv = (
                        None
                        if base_kv_dev is None
                        else {k: (ks.repeat(len(delta), 1, 1, 1), vs.repeat(len(delta), 1, 1, 1))
                              for k, (ks, vs) in base_kv_dev.items()}
                    )
                    hs = _forward_from(model, layer, ctx.repeat(len(delta), 1), pref, shared_kv_states=pref_kv)[:, SKIP_FIRST:]
                    hs = hs.reshape(len(delta), -1, hs.shape[-1])
                    mean = _steer_mean_lsm(lm_head, hs, V)
                    diff = (mean[1:] - mean[0]).half().cpu()
                    for c, (i, p, di) in enumerate(part):
                        steer[i, p, di] = diff[c]
            finally:
                hook.remove()
                if offload_mgr is not None:
                    offload_mgr.restore()
        del base_h_dev, base_kv_dev
        out["done"]["steer"].append(layer)
        checkpoint()
        print(f"{time.strftime('%H:%M:%S')} steer L{layer}: {len(conds)} conditions, "
              f"{time.perf_counter() - t0:.0f}s", flush=True)

    # Ablation in context: per (pick, pole), its top documents; clean and ablated rows side by side.
    can_ablate_cache = _can_prefix_cache(model)
    t0 = time.perf_counter()
    for layer in range(L):
        layer_picks = [i for i, (l, _) in enumerate(picks) if l == layer]
        if layer in out["done"]["ablate"] or not layer_picks:
            continue
        pick_slot = {i: idx_p for idx_p, i in enumerate(layer_picks)}
        n_keys = len(layer_picks) * NP
        jobs = []  # (pick index, pole, context slot, doc, pos)
        for i in layer_picks:
            n = picks[i][1]
            for p in range(NP):
                for j in range(K):
                    v = top[layer]["top_val"][p, n, j].item()
                    if v > 0:
                        d, pos = int(top[layer]["top_doc"][p, n, j]), int(top[layer]["top_pos"][p, n, j])
                        jobs.append((i, p, j, d, pos))
                        out["fired"][i, p, j], out["top_doc"][i, p, j], out["top_pos"][i, p, j] = v, d, pos
        jobs.sort(key=lambda x: x[4])  # group similar-length prefixes to avoid padding short contexts to batch max
        sums_pos = torch.zeros(n_keys, V, device=device, dtype=torch.float32)
        sums_win = torch.zeros(n_keys, V, device=device, dtype=torch.float32)
        counts = torch.zeros(n_keys, dtype=torch.long)
        for s in range(0, len(jobs), args.ctx_batch):
            part = jobs[s:s + args.ctx_batch]
            n_part = len(part)
            seqs = [tokens[d][:pos + 1 + WINDOW].long() for _, _, _, d, pos in part]
            Tm = max(len(q) for q in seqs)
            clean_ids = torch.zeros(n_part, Tm, dtype=torch.long)
            clean_attn = torch.zeros_like(clean_ids)
            for r, q in enumerate(seqs):
                clean_ids[r, :len(q)] = q
                clean_attn[r, :len(q)] = 1
            pos_t = torch.tensor([pos for *_, pos in part], device=device)
            neu_t = torch.tensor([picks[i][1] for i, *_ in part], device=device)
            with torch.inference_mode():
                hs = _ablate_batch_forward(
                    model, layer, clean_ids.to(device), clean_attn.to(device),
                    pos_t, neu_t, can_cache=can_ablate_cache, offload_mgr=offload_mgr,
                )
                ends = [min(pos + 1 + WINDOW, len(seqs[r])) for r, (*_, pos) in enumerate(part)]
                lens = [ends[r] - pos for r, (*_, pos) in enumerate(part)]
                h_clean = torch.cat([hs[r, pos:ends[r]] for r, (*_, pos) in enumerate(part)], dim=0)
                h_abl = torch.cat([hs[n_part + r, pos:ends[r]] for r, (*_, pos) in enumerate(part)], dim=0)
                del hs
                key_ids = [pick_slot[i] * NP + p for i, p, *_ in part]
                nxt_toks = [int(seqs[r][pos + 1]) if pos + 1 < len(seqs[r]) else -1 for r, (*_, pos) in enumerate(part)]
                dlogp_vals = _ablate_accumulate_lsm(lm_head, h_clean, h_abl, lens, key_ids, nxt_toks, sums_pos, sums_win, V)
                del h_clean, h_abl
                for kid in key_ids:
                    counts[kid] += 1
                for r, (i, p, j, _, _) in enumerate(part):
                    if nxt_toks[r] >= 0:
                        out["dlogp_next"][i, p, j] = dlogp_vals[r]
        for idx_p, i in enumerate(layer_picks):
            for p in range(NP):
                kid = idx_p * NP + p
                c = int(counts[kid])
                if c > 0:
                    out["ablate_pos"][i, p] = (sums_pos[kid] / c).half().cpu()
                    out["ablate_win"][i, p] = (sums_win[kid] / c).half().cpu()
        out["done"]["ablate"].append(layer)
        checkpoint()
        print(f"{time.strftime('%H:%M:%S')} ablate L{layer}: {len(jobs)} contexts, "
              f"{time.perf_counter() - t0:.0f}s", flush=True)
    if offload_mgr is not None:
        offload_mgr.remove()
    del out["done"]
    torch.save(out, path)
    partial.unlink(missing_ok=True)
    print(f"-> {path}", flush=True)


def overlap(a: torch.Tensor, b: torch.Tensor, k: int = 10) -> torch.Tensor:
    ta, tb = a.topk(k, dim=1).indices, b.topk(k, dim=1).indices
    return torch.tensor([len(set(x.tolist()) & set(y.tolist())) / k for x, y in zip(ta, tb)])


def score(args) -> None:
    from neuron_lens.estimator.lenses import load_lens
    from neuron_lens.units.readout import rms_norm_columns, transport
    from neuron_lens.units.mlp import directions
    from neuron_lens.models.weights import tensors

    saved = torch.load(CAUSAL / f"{registry.stem(args.model)}-causal.pt", weights_only=False)
    picks = saved["picks"]
    tok = AutoTokenizer.from_pretrained(args.model)
    nv = len(tok)  # rows past the tokenizer are padding
    # Undertrained and byte-fallback tokens are left out (catalog.kept): their
    # logits swing widely under any push and would dominate the correlation.
    dev = torch.device(args.device)
    dev_util.enable_tf32(dev)
    kept_ids = kept(args.model)
    keep_vocab = torch.zeros(nv, dtype=torch.bool, device=dev)
    keep_vocab[kept_ids[kept_ids < nv].to(dev)] = True
    nm = projections.names(args.model)
    head = tensors(args.model, [nm["unembed"]])
    unembed = head[nm["unembed"]][:nv].to(dev, torch.float32)
    gamma = projections.final_scale(args.model, dev)
    specs = args.lenses.split(",")
    lenses = {s: load_lens(s, args.model) for s in specs}
    cfg = AutoConfig.from_pretrained(args.model).get_text_config()
    rand = set(random_neurons(cfg.num_hidden_layers, experts.width(args.model), saved["meta"]["per_layer"]))
    named = named_poles()
    named_r = {}  # (pole, target, lens) -> (r, top-10 overlap)
    targets = {"steer 1x": saved["steer"][:, :, 0], "steer 4x": saved["steer"][:, :, 1],
               "ablate pos": saved["ablate_pos"], "ablate win": saved["ablate_win"]}
    fired = (saved["fired"] > 0).any(-1)  # [picks, P]: the pole has top contexts
    layers = sorted({l for l, _ in picks})
    rows = []  # (layer, target, lens, matched r, control r, top-10 overlap), each over the layer's random poles
    for layer in layers:
        idx = [i for i, (l, _) in enumerate(picks) if l == layer]
        is_rand = torch.tensor([picks[i] in rand for i in idx])
        other = torch.arange(len(idx))  # each pick's control: the next random pick of the layer (named: next named)
        for group in (is_rand, ~is_rand):
            other[group] = other[group].roll(1)
        wd = directions(args.model, layer, dev)["write"]  # the write as the residual sees it (Gemma: s · γ_post ⊙ W_down)
        cols = wd[:, [picks[i][1] for i in idx]]
        for s in specs:
            jac = None if lenses[s] is None else lenses[s].get(layer)
            lg = registry.cap(args.model, (unembed @ rms_norm_columns(transport(cols, jac), gamma, centre=geometry.centred(args.model))).T)  # [n, V]
            pred = torch.cat([sg * lg for sg in SIGNS])  # poles +, −
            ctrl = torch.cat([sg * lg[other] for sg in SIGNS])
            NP = len(SIGNS)
            for name, t in targets.items():
                y = torch.cat([t[idx, p, :nv] for p in range(NP)]).to(dev, torch.float32)
                keep = torch.ones(len(y), dtype=torch.bool) if name.startswith("steer") \
                    else torch.cat([fired[idx, p] for p in range(NP)])
                keep &= y.abs().sum(1).cpu() > 0
                pv, cv, yv = pred[:, keep_vocab], ctrl[:, keep_vocab], y[:, keep_vocab]
                r, rc, ov = pearson(pv, yv).cpu(), pearson(cv, yv).cpu(), overlap(pv, yv)
                k = keep & torch.cat([is_rand] * NP)  # the per-layer statistics: random picks only
                if k.any():
                    rows.append((layer, name, s, r[k], rc[k], ov[k]))
                for pi, sign in enumerate(SIGNS):
                    for j, i in enumerate(idx):
                        pole = (layer, picks[i][1], sign)
                        if pole in named and keep[pi * len(idx) + j]:
                            named_r[(pole, name, s)] = (r[pi * len(idx) + j].item(), ov[pi * len(idx) + j].item())
    pooled = {}
    for _, name, s, _, rc, _ in rows:
        pooled.setdefault((name, s), []).append(rc)
    thr = {key: torch.cat(v).quantile(PASS_Q).item() for key, v in pooled.items()}
    stats = {(l, name, s): {"r_q25": r.quantile(0.25).item(), "r_med": r.median().item(), "r_q75": r.quantile(0.75).item(),
                            "control_med": rc.median().item(), "overlap": ov.mean().item(),
                            "pass": (r > thr[name, s]).float().mean().item(),
                            "pass_control": (rc > thr[name, s]).float().mean().item()}
             for l, name, s, r, rc, ov in rows}
    lines = [f"causal check of lens reads, {args.model}: {saved['meta']}",
             "median Pearson r over the vocabulary (matched / control: next sampled neuron's read), "
             "mean top-10 overlap; random picks only (named poles listed after)"]
    for name in targets:
        lines.append(f"\n{name}")
        lines.append("layer " + " ".join(f"{s:>22s}" for s in specs))
        for layer in layers:
            cells = {s: stats.get((layer, name, s)) for s in specs}
            lines.append(f"L{layer:<4d} " + " ".join(
                f"{c['r_med']:6.2f} /{c['control_med']:5.2f} ov {c['overlap']:.2f}" if c else " " * 22
                for c in cells.values()))
    for name in ("steer 1x", "steer 4x"):
        lines.append(f"\n{name}: share of poles whose read predicts it (r past the control's {PASS_Q:.0%} point, pooled "
                     f"over layers: " + ", ".join(f"{s} {thr[name, s]:.2f}" for s in specs) + "; control pairs in brackets)")
        lines.append("layer " + " ".join(f"{s:>14s}" for s in specs))
        for layer in layers:
            cells = [stats.get((layer, name, s)) for s in specs]
            lines.append(f"L{layer:<4d} " + " ".join(
                f"{c['pass']:6.2f} [{c['pass_control']:.2f}]" if c else " " * 14 for c in cells))
    lines.append("\nnamed poles: Pearson r (top-10 overlap) per lens, steer 4x | ablate win")
    for pole in sorted({p for p, _, _ in named_r}):
        l, n, sign = pole
        cells = []
        for s in specs:
            a, b = named_r.get((pole, "steer 4x", s)), named_r.get((pole, "ablate win", s))
            cells.append(f"{s} {a[0]:.2f} ({a[1]:.1f})" + (f" | {b[0]:.2f} ({b[1]:.1f})" if b else " | —"))
        lines.append(f"  L{l} mlp{n} {'+' if sign > 0 else '−'} [{named[pole]}]  " + "   ".join(cells))
    text = "\n".join(lines)
    print(text)
    stem = f"causal_lens_{args.tag + '_' if args.tag else ''}{registry.stem(args.model)}"
    (SUMMARY / f"{stem}.log").write_text(text + "\n")
    table = {name: {s: {"layer": [], "pass_threshold": round(thr[name, s], 4)} for s in specs} for name in targets}
    for (l, name, s), st in stats.items():
        t = table[name][s]
        t["layer"].append(l)
        for k, v in st.items():
            t.setdefault(k, []).append(round(v, 4))
    ends = {s: lens_end(lenses[s]) for s in specs if lenses[s] is not None}  # the release card's mark for a whole-model R
    (SUMMARY / f"{stem}.json").write_text(json.dumps({"meta": saved["meta"], "lenses": specs, "ends": ends, "targets": table}))


def lens_end(jac: dict) -> int | None:
    """The layer whose output an R-lens ends at: its first layer from which every map is the identity (the last
    layer's for a lens through the whole model, the penultimate's for the lens of record; findings §30)."""
    eye = None
    end = None
    for layer in sorted(jac, reverse=True):
        m = jac[layer].float()
        eye = torch.eye(m.shape[0]) if eye is None else eye
        if m.shape != eye.shape or not torch.allclose(m, eye):
            break
        end = layer
    return end


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("measure", "score"))
    ap.add_argument("--per-layer", type=int, default=32)
    ap.add_argument("--contexts", type=int, default=16)
    ap.add_argument("--ctx-len", type=int, default=64)
    ap.add_argument("--top-contexts", type=int, default=8)
    ap.add_argument("--cond-batch", type=int, default=16)
    ap.add_argument("--ctx-batch", type=int, default=64)
    ap.add_argument("--save-minutes", type=float, default=10)
    ap.add_argument("--lenses", default="logit,J,record" if MODEL == registry.QWEN else "logit,record")
    ap.add_argument("--layers", default=None, help="measure only these layers (a,b,c)")
    ap.add_argument("--tag", default="", help="score: name the summary causal_lens_<tag>_<model>")
    ap.add_argument("--offload", type=int, default=None, help="measure: keep the first N layers on the device and stream the rest from CPU")
    ap.add_argument("--device", default=dev_util.default())
    args = ap.parse_args()
    args.model = MODEL
    measure(args) if args.what == "measure" else score(args)


if __name__ == "__main__":
    main()
