"""The catalog: parquet tables under ``data/catalog/<model>/``, laid out as the release.

- ``mlp_neurons/<table>/L<layer>.parquet``: a row per (MLP neuron, pole), neurons in order with pole ``+``
  first, then ``−``, with ``layer``, ``neuron`` and ``pole`` in front;
- ``ov_neurons/<table>/L<layer>.parquet``: the same for a gated mixer's OV neurons (``neuron_lens.ov_neurons``),
  with ``head`` and ``channel`` after the keys, in the layers whose mixer output is gated;
- ``qk_neurons/<table>/L<layer>.parquet``: the same for a Gated DeltaNet's QK neurons (``neuron_lens.qk_neurons``),
  with ``head`` and ``channel`` after the keys, each table's columns twice, ``k_*`` for the key side (where the slot is
  written) and ``q_*`` for the query side (where it is read);
- ``heads/<table>.parquet``: a row per query head, with ``layer``, ``head`` and ``kv_head`` in front;
- ``experts/<table>.parquet``: a sparse model's, a row per (layer, expert) of its sparse layers, ``layer`` and
  ``expert`` in front.

Tables, each from one pipeline stage: ``acts`` (``06_activations.py``), ``drivers``
(``07_drivers.py``), ``reads`` (``08_reads.py``), ``labels`` (``10_labels.py``), and for neurons of each kind
``firings`` (``17_firings.py``), ``edges`` (``16_edges.py``) and ``sources`` (the same stage). Token reads cover the kept tokens (``kept``) and
list ``TOP`` of them: ``*_ids`` (the model's token ids), ``*_val`` (their scores) and ``*_str`` (the top
8 decoded, `` | ``-joined). A list with fewer entries than ``TOP`` is padded with ``−1`` and NaN.

The model is Qwen3-8B unless ``NEURON_LENS_MODEL`` names another (``google/gemma-4-12B``): every
stage reads it from here.

    python -m neuron_lens.catalog show 21 1180 -          # layer, neuron, pole
    python -m neuron_lens.catalog head 20 17              # layer, head
    python -m neuron_lens.catalog expert 12 37            # layer, expert (a sparse model's)
    python -m neuron_lens.catalog search 'Bible|圣经' [--column write_R_str] [--layers 8-20]

``--site ov`` shows and searches OV neurons instead (``show 3 517 +`` is layer 3's OV neuron 517),
``--site qk`` QK neurons (``show 7 440 +``).
"""
import argparse
import functools
import itertools
import os
import re

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuron_lens.paths import DATA

MODEL = os.environ.get("NEURON_LENS_MODEL", "Qwen/Qwen3-8B")
TABLES = ("acts", "drivers", "reads", "labels", "edges", "firings", "sources", "lineage")
TOP = 64  # every ranked list the catalog stores keeps this many: tokens, top firings, edges, sources, media labels and documents (findings §8)
MIN_COUNT = 5  # tokens seen fewer times in the activation corpora are undertrained (findings §2)
CONTEXT_BEFORE, CONTEXT_AFTER = 12, 3
N_CONTEXTS = 5  # top contexts kept in the acts tables; the rest stay held out for scoring
HELD_OUT = 24  # label checks draw held-out firings from ranks past N_CONTEXTS up to this (findings §13)
TYPICAL = 24  # act_top, a unit's typical high activation, is the median over its top this many documents (the definition doses and rates rest on)


SILENT = 0.05  # act_top under this: near-silent (§2, §8, §13), at the scale a write meets the residual (silent_floor)


def silent_floor(act_top, layer: int, model: str = MODEL, site: str = "mlp") -> float:
    """The ``act_top`` under which a pole of ``layer`` is near-silent (§2). Where the sublayer's write adds to the residual
    as it is (pre-norm), that is ``SILENT``: Qwen3-8B's near-silent L1 MLP neurons (§2) are silent at the residual's scale.
    Where a norm takes the sublayer's output first (``anatomy``'s sandwich and outputs-only layouts: Gemma 4, OLMo,
    Olmicro), the sublayer writes at the norm's scale whatever its units' size, so a pole is measured against its layer's
    median pole: ``SILENT`` times that median, when it is under 1. Olmicro's DeltaNet OV neurons run 20-50 times
    smaller than Qwen3.5's (a layer's median ``act_top`` 0.01-0.08, its global attention layers' 0.3-0.5), and the fixed
    floor called 57-77% of them silent; in Gemma 4's and OLMo 3's catalogs the rule moves 0-22 poles of 352k-737k. A QK
    neuron's sides have scales of their own (a key's is a unit channel times ``β̄``, a read's ``q̂`` times its slot's
    size), so each side's floor is relative to its layer's median (``act_top`` the side's)."""
    import numpy as np

    from neuron_lens.models.anatomy import layer_parts
    p = layer_parts(model, layer)
    if site in ("mlp", "ov") and (p.post1 if site == "ov" else p.post2) is None:
        return SILENT
    return SILENT * min(1.0, float(np.nanmedian(np.asarray(act_top, dtype=float))))


def catalog_dir(model: str = MODEL):
    return DATA / "catalog" / model.split("/")[-1].lower()


def acts_path(model: str = MODEL):
    """``06_activations.py``'s collected state, with every document's tokens."""
    return DATA / "acts" / f"{model.split('/')[-1].lower()}.pt"


def doc_tokens(acts: dict) -> list[torch.Tensor]:
    """Each document's tokens from an activations file (stored flat, with each document's start)."""
    flat, start = acts["tokens"], acts["doc_start"].tolist()
    return [flat[a:b] for a, b in itertools.pairwise(start)]


def flat_tokens(model: str = MODEL) -> tuple[torch.Tensor, torch.Tensor]:
    """Every activation document's tokens, flat, and each document's start (the end last): from
    ``06_activations.py``'s file when present, else rebuilt from the corpus (``corpus_doc_tokens``), so the
    released catalog suffices."""
    if acts_path(model).exists():
        acts = torch.load(acts_path(model), weights_only=False, map_location="cpu", mmap=True)
        return acts["tokens"].long(), acts["doc_start"].long()
    docs = corpus_doc_tokens(model)
    return torch.tensor(list(itertools.chain(*docs))), torch.tensor([0, *itertools.accumulate(map(len, docs))])


def documents(model: str = MODEL) -> list[torch.Tensor]:
    """Each activation document's tokens (``flat_tokens``), as the ``acts`` tables' ``top_doc`` index them."""
    flat, start = flat_tokens(model)
    return [flat[a:b] for a, b in itertools.pairwise(start.tolist())]


def firing_tokens(flat: torch.Tensor, start: torch.Tensor, doc: torch.Tensor, pos: torch.Tensor,
                  offset: int = 0) -> torch.Tensor:
    """The token ``offset`` after each firing (``doc``, ``pos``) in ``flat_tokens``, −1 past its document's end."""
    p = pos + offset
    return torch.where(p < start[doc + 1] - start[doc], flat[(start[doc] + p).clamp_max(len(flat) - 1)], -1)


def corpus_doc_tokens(model: str = MODEL, seq_len: int | None = None) -> list[list[int]]:
    """Each document's tokens rebuilt from the activation slices, as ``06_activations.py`` cut them
    (``seq_len``), for where the activations file isn't at hand: ``docs.parquet`` gives each
    document's slice and line, and its token count, which every rebuilt row must match."""
    from neuron_lens.models import arch
    from neuron_lens.data.corpus import _rows, act_file, act_slices

    if seq_len is None:
        seq_len = min(256, getattr(arch.text_config(model), "max_position_embeddings", 256))
    tok = tokenizer(model)
    rows = {name: list(_rows(act_file(name, model), tok, seq_len)) for name in act_slices(model)}
    out = []
    for r in pq.read_table(catalog_dir(model) / "docs.parquet").to_pylist():
        ids = rows[r["slice"]][r["line"]]
        assert len(ids) == r["tokens"], f"document {r['doc']}: {len(ids)} tokens rebuilt, {r['tokens']} in the catalog"
        out.append(ids)
    return out


SITES = {"mlp": "mlp_neurons", "ov": "ov_neurons", "qk": "qk_neurons", "k": "k_neurons", "q": "q_neurons"}  # a unit site's directory
UNIT = {"mlp": "mlp", "ov": "ov", "qk": "qk", "k": "k", "q": "q"}  # a unit site's mark before its index, as the site's addresses (``L3 ov517``)


def neuron_table(table: str, layer: int, model: str = MODEL, site: str = "mlp"):
    return catalog_dir(model) / SITES[site] / table / f"L{layer:02d}.parquet"


def lobe_signs(layer: int, model: str = MODEL) -> torch.Tensor:
    """``[2f]``: +1 for the poles whose top firings ride SiLU's positive side, −1 for those on its
    negative lobe (``acts``' ``neg_lobe`` past a half), which read the up row alone (``mlp_neurons.read_rows``, findings §7)."""
    t = pq.read_table(neuron_table("acts", layer, model), columns=["neg_lobe"])
    return 1 - 2 * (torch.from_numpy(t.column(0).to_numpy().copy()) > 0.5).float()


def ov_signs(layer: int, model: str = MODEL) -> tuple[torch.Tensor, torch.Tensor]:
    """``(value_sign, gate_sign)``, each ``[2f]`` (+1 or −1) for layer ``layer``'s OV neuron poles.
    On gated-attention and synthetic OV layers, value takes the pole's sign and gate is positive (+1).
    On Gated DeltaNet layers, ``A`` is signed (head-level ``W_q → −W_q, W_out → −W_out`` symmetry and
    ``allow_neg_eigval``) and both ``v = SiLU(conv(W_v x))`` and ``silu(z)`` are one-sided: ``gate_sign``
    flips for poles riding ``silu(z)``'s negative lobe (``acts``' ``neg_lobe > 0.5``), and ``value_sign``
    takes each pole's empirical sign of ``v`` at its top firings (``sources``' ``v_pos_share >= 0.5``,
    falling back to ``pole_sign * gate_sign`` where ``v_pos_share`` is absent or NaN)."""
    from neuron_lens.models import arch
    from neuron_lens.units import ov as ov_neurons
    f = ov_neurons.width(model, layer)
    pole_sign = torch.cat([torch.ones(f), -torch.ones(f)])
    gate_sign = torch.ones(2 * f)
    if not arch.layout(model)[layer].deltanet:
        return pole_sign, gate_sign
    acts = neuron_table("acts", layer, model, site="ov")
    if acts.exists():
        nl = torch.from_numpy(pq.read_table(acts, columns=["neg_lobe"]).column(0).to_numpy().copy())
        gate_sign = 1 - 2 * (nl > 0.5).float()
    val_sign = pole_sign * gate_sign
    src = neuron_table("sources", layer, model, site="ov")
    if src.exists() and "v_pos_share" in pq.read_schema(src).names:
        vp = torch.from_numpy(pq.read_table(src, columns=["v_pos_share"]).column(0).to_numpy().copy())
        val_sign = torch.where(vp.isnan(), val_sign, torch.where(vp >= 0.5, 1.0, -1.0))
    else:
        print(f"WARNING: ov_signs({model} L{layer}) missing {src.name} v_pos_share; falling back to pole_sign * gate_sign",
              flush=True)
    return val_sign, gate_sign


def head_table(table: str, model: str = MODEL):
    return catalog_dir(model) / "heads" / f"{table}.parquet"


def expert_table(table: str, model: str = MODEL):
    """A sparse model's expert table, a row per (layer, expert) (``06_activations.py``, ``08_reads.py``)."""
    return catalog_dir(model) / "experts" / f"{table}.parquet"


def expert_keys(layers: list[int], n_experts: int) -> dict:
    """The key columns of an expert table, layer-major."""
    return {"layer": pa.array(torch.tensor(layers).repeat_interleave(n_experts).numpy(), pa.int16()),
            "expert": pa.array(torch.arange(n_experts).repeat(len(layers)).numpy(), pa.int16())}


def neuron_type(f: int) -> pa.DataType:
    """The type of a neuron index column (``neuron``, ``<name>_neuron``): int16, or int32 where a layer has 2¹⁵ units
    or more (a sparse layer's experts' MLP neurons side by side: Qwen3.5-35B-A3B's 131,584)."""
    return pa.int16() if f < 2**15 else pa.int32()


def neuron_dtype(f: int) -> torch.dtype:
    """``neuron_type`` as a tensor's dtype."""
    return torch.int16 if f < 2**15 else torch.int32


@functools.cache
def tokenizer(model: str = MODEL):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model)


@functools.cache
def vocab(model: str = MODEL) -> list[str]:
    """Every token decoded, newlines as ``⏎`` and carriage returns as ``␍``."""
    tok = tokenizer(model)
    return [s.replace("\n", "⏎").replace("\r", "␍") for s in tok.batch_decode([[i] for i in range(len(tok))])]


@functools.cache
def kept(model: str = MODEL) -> torch.Tensor:
    """The token ids every token read covers: seen ``MIN_COUNT``+ times in the activation corpora
    (``03_token_counts.py``), without byte-fallback pieces (tokens that decode to ``�``), which
    alone are out of distribution and top many early reads at once."""
    from neuron_lens.models.arch import counts_path
    counts = torch.load(counts_path(model), weights_only=False)["counts"]
    v = vocab(model)
    ids = (counts >= MIN_COUNT).nonzero().squeeze(1)
    return ids[torch.tensor(["�" not in v[i] for i in ids.tolist()])]


def kept_index(model: str = MODEL) -> torch.Tensor:
    """``[vocabulary]``: each token's row among ``kept``, −1 for the rest."""
    k = kept(model)
    idx = torch.full((len(tokenizer(model)),), -1)
    idx[k] = torch.arange(len(k))
    return idx


def fixed(t: torch.Tensor) -> pa.Array:
    """A ``[n, k]`` tensor as a fixed-size list column."""
    return pa.FixedSizeListArray.from_arrays(pa.array(t.flatten().numpy()), t.shape[1])


def column(table: pa.Table, name: str, k: int | None = None) -> torch.Tensor:
    """A fixed-size list column (``fixed``) as a ``[rows, k]`` tensor: its first ``k`` entries."""
    c = table.column(name).combine_chunks()
    return torch.from_numpy(c.flatten().to_numpy().reshape(len(c), -1)[:, :k].copy())


def joined(ids: torch.Tensor, k: int = 8, model: str = MODEL) -> pa.Array:
    v = vocab(model)
    return pa.array([" | ".join(v[i] for i in row if i >= 0) for row in ids[:, :k].tolist()])


def put(cols: dict, name: str, ids: torch.Tensor, val: torch.Tensor) -> None:
    """One token list's columns: ``<name>_ids`` (token ids), ``<name>_val``, ``<name>_str``."""
    cols[f"{name}_ids"] = fixed(ids.to(torch.int32))
    cols[f"{name}_val"] = fixed(val.float())
    cols[f"{name}_str"] = joined(ids)


def neuron_keys(layer: int, f: int, model: str = MODEL, site: str = "mlp") -> dict:
    """The key columns of a neuron table: ``+`` poles of neurons ``0..f-1``, then ``−`` poles (an ungated MLP's
    neurons have the ``+`` pole only: ``arch.n_poles``). A sparse layer's MLP neuron ``e · I + i`` is neuron ``i`` of
    expert ``e``, and its shared expert's come after its experts' (``neuron_lens.experts``). An OV neuron's table
    (``site`` ``ov``) adds its ``head`` and ``channel`` (``n = head · d_head + channel``), as a QK neuron's
    (``qk``: its key head and channel), a K neuron's (``k``: its key-value head) and a Q neuron's (``q``: its query
    head)."""
    s = site_signs(model, site)
    out = {"layer": pa.array([layer] * len(s) * f, pa.int16()), "neuron": pa.array(list(range(f)) * len(s), neuron_type(f)),
           "pole": pa.array([x for x in s for _ in range(f)], pa.int8())}
    if site in ("k", "q"):
        from neuron_lens.units import kq as kq_neurons
        h, c = kq_neurons.head_channel(model, layer, site)
        out |= {"head": pa.array(h.repeat(len(s)).numpy(), pa.int16()), "channel": pa.array(c.repeat(len(s)).numpy(), pa.int16())}
    elif site != "mlp":
        from neuron_lens.units import ov as ov_neurons, qk as qk_neurons
        h, c = (ov_neurons if site == "ov" else qk_neurons).head_channel(model, layer)
        out |= {"head": pa.array(h.repeat(len(s)).numpy(), pa.int16()), "channel": pa.array(c.repeat(len(s)).numpy(), pa.int16())}
    return out


def site_signs(model: str = MODEL, site: str = "mlp") -> tuple[int, ...]:
    """A site's poles: the MLP's (``arch.signs``), or both signs for OV, QK, K and Q neurons, whose activations are
    signed."""
    from neuron_lens.models.arch import signs
    return signs(model) if site == "mlp" else (1, -1)


def head_keys(model: str = MODEL) -> dict:
    """The key columns of a head table over the stages' grid of heads (``arch.max_heads`` a layer, layer-major):
    ``layer``, ``head``, and ``kv_head``, the key-value head it reads (a DeltaNet's: the key head whose query and key
    it reads). ``write_heads`` keeps the rows of the heads that exist."""
    from neuron_lens.models.arch import layout, max_heads
    lay, H = layout(model), max_heads(model)
    head = torch.arange(H).repeat(len(lay))
    group = torch.tensor([x.q_heads // x.kv_heads for x in lay]).repeat_interleave(H)
    return {"layer": pa.array(torch.arange(len(lay)).repeat_interleave(H).numpy(), pa.int16()),
            "head": pa.array(head.numpy(), pa.int16()), "kv_head": pa.array((head // group).numpy(), pa.int16())}


def write(cols: dict, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.parquet")
    pq.write_table(pa.table(cols), tmp)
    os.replace(tmp, path)


def write_heads(cols: dict, path, model: str = MODEL) -> None:
    """A head table from columns over the grid of heads (``head_keys``): the rows of the heads that exist (a layer with
    fewer heads than another leaves the rest of its grid row out)."""
    from neuron_lens.models.arch import head_grid
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.parquet")
    pq.write_table(pa.table(cols).filter(pa.array(head_grid(model).flatten().numpy())), tmp)
    os.replace(tmp, path)


def head_rows(model: str = MODEL) -> torch.Tensor:
    """Each head table row's place in the grid, ``layer · arch.max_heads + head``."""
    from neuron_lens.models.arch import head_grid
    return head_grid(model).flatten().nonzero().squeeze(1)


def gridded(x, model: str = MODEL, fill=float("nan")) -> torch.Tensor:
    """A head table column (a list or ``[rows, ...]``) on the grid, ``[layers, max_heads, ...]``, ``fill`` where no head is."""
    from neuron_lens.models.arch import head_grid
    x = torch.as_tensor(x)
    grid = head_grid(model)
    dtype = x.dtype if x.is_floating_point() or not isinstance(fill, float) else torch.float32
    out = torch.full((grid.numel(), *x.shape[1:]), fill, dtype=dtype)
    out[grid.flatten()] = x.to(dtype)
    return out.view(*grid.shape, *x.shape[1:])


def context(tok, ids, pos: int, src: int | None = None, after: int = CONTEXT_AFTER) -> str:
    """The text around ``pos`` with the token there in ``⟦ ⟧``, newlines as ``⏎``, ``after`` tokens
    after it. With ``src`` (a head's attended position), that token is in ``⟪ ⟫``; when it is more
    than ``CONTEXT_BEFORE`` tokens back, its own few tokens come first, then `` … ``. A ``src`` after ``pos`` (a K
    neuron's matching query) is marked the same way ahead of it, the text running on to it (`` … `` past
    ``CONTEXT_BEFORE`` tokens), ``after`` tokens after it."""
    dec = lambda a, b: tok.decode(ids[max(0, a):max(0, b)].tolist() if hasattr(ids, "tolist") else [int(i) for i in ids[max(0, a):max(0, b)]])
    start = max(0, pos - CONTEXT_BEFORE)
    tail = f"⟦{dec(pos, pos + 1)}⟧{dec(pos + 1, pos + 1 + after)}"
    if src is not None and src > pos:
        mid = dec(pos + 1, src) if src - pos <= CONTEXT_BEFORE else f"{dec(pos + 1, pos + 3)} … {dec(src - 8, src)}"
        text = f"{dec(start, pos)}⟦{dec(pos, pos + 1)}⟧{mid}⟪{dec(src, src + 1)}⟫{dec(src + 1, src + 1 + after)}"
        return text.replace("\n", "⏎")
    if src is None or src == pos:
        text = dec(start, pos) + tail
    elif src >= start:
        text = f"{dec(start, src)}⟪{dec(src, src + 1)}⟫{dec(src + 1, pos)}" + tail
    else:
        text = f"{dec(src - 4, src)}⟪{dec(src, src + 1)}⟫{dec(src + 1, src + 3)} … {dec(pos - 8, pos)}" + tail
    return text.replace("\n", "⏎")


def batch_contexts(tok, docs, entries: list[tuple[int, int, int | None]], after: int = CONTEXT_AFTER) -> list[str]:
    """``context`` for many ``(doc_idx, pos, src)`` entries at once, using one ``tok.batch_decode`` call over all
    multi-token spans instead of individual ``tok.decode`` calls per firing."""
    if not entries:
        return []
    dec1 = functools.cache(lambda i: tok.decode([i]))
    doc_cache: dict[int, list[int]] = {}
    spans: list[list[int]] = []
    plans: list[list] = []

    def add(ids: list[int], a: int, b: int):
        a, b = max(0, a), max(0, b)
        if b <= a:
            return ""
        if b - a == 1:
            return dec1(ids[a])
        idx = len(spans)
        spans.append(ids[a:b])
        return idx

    for d, pos, src in entries:
        ids = doc_cache.get(d)
        if ids is None:
            raw = docs[d]
            ids = raw.tolist() if hasattr(raw, "tolist") else [int(i) for i in raw]
            doc_cache[d] = ids
        start = max(0, pos - CONTEXT_BEFORE)
        p_tok = add(ids, pos, pos + 1)
        p_after = add(ids, pos + 1, pos + 1 + after)
        if src is not None and src > pos:
            if src - pos <= CONTEXT_BEFORE:
                mid = [add(ids, pos + 1, src)]
            else:
                mid = [add(ids, pos + 1, pos + 3), " … ", add(ids, src - 8, src)]
            plans.append([add(ids, start, pos), "⟦", p_tok, "⟧", *mid,
                          "⟪", add(ids, src, src + 1), "⟫", add(ids, src + 1, src + 1 + after)])
        elif src is None or src == pos:
            plans.append([add(ids, start, pos), "⟦", p_tok, "⟧", p_after])
        elif src >= start:
            plans.append([add(ids, start, src), "⟪", add(ids, src, src + 1), "⟫",
                          add(ids, src + 1, pos), "⟦", p_tok, "⟧", p_after])
        else:
            plans.append([add(ids, src - 4, src), "⟪", add(ids, src, src + 1), "⟫",
                          add(ids, src + 1, src + 3), " … ", add(ids, pos - 8, pos),
                          "⟦", p_tok, "⟧", p_after])
    dec = tok.batch_decode(spans) if spans else []
    return ["".join(dec[p] if isinstance(p, int) else p for p in plan).replace("\n", "⏎") for plan in plans]


def load_layer(layer: int, model: str = MODEL, site: str = "mlp") -> pa.Table:
    """A layer's neuron tables side by side (each holds the same rows in the same order)."""
    cols = {}
    for t in TABLES:
        path = neuron_table(t, layer, model, site)
        if path.exists():
            tab = pq.read_table(path)
            for name in tab.column_names:
                cols.setdefault(name, tab.column(name))
    return pa.table(cols)


def load_heads(model: str = MODEL) -> pa.Table:
    """The head tables side by side, one row per head."""
    cols = {}
    for t in TABLES:
        path = head_table(t, model)
        if path.exists():
            tab = pq.read_table(path)
            for name in tab.column_names:
                cols.setdefault(name, tab.column(name))
    return pa.table(cols)


def entry(layer: int, neuron: int, pole: int, model: str = MODEL, site: str = "mlp") -> dict:
    t = load_layer(layer, model, site)
    row = neuron if pole > 0 else len(t) // len(site_signs(model, site)) + neuron
    return {k: v[0] for k, v in t.slice(row, 1).to_pydict().items()}


def load_experts(model: str = MODEL) -> pa.Table:
    """A sparse model's expert tables side by side, one row per (layer, expert)."""
    cols = {}
    for t in TABLES:
        path = expert_table(t, model)
        if path.exists():
            tab = pq.read_table(path)
            for name in tab.column_names:
                cols.setdefault(name, tab.column(name))
    return pa.table(cols)


def expert_entry(layer: int, expert: int, model: str = MODEL) -> dict:
    t = load_experts(model)
    row = next(i for i, (l, e) in enumerate(zip(t.column("layer").to_pylist(), t.column("expert").to_pylist()))
               if (l, e) == (layer, expert))
    return {k: v[0] for k, v in t.slice(row, 1).to_pydict().items()}


def head_entry(layer: int, head: int, model: str = MODEL) -> dict:
    t = load_heads(model)
    row = next(i for i, (l, h) in enumerate(zip(t.column("layer").to_pylist(), t.column("head").to_pylist()))
               if (l, h) == (layer, head))
    return {k: v[0] for k, v in t.slice(row, 1).to_pydict().items()}


def edge_list(e: dict, name: str, k: int = 6, value: str = "push") -> str:
    """A unit's first ``k`` related poles in one list (``in_mlp``, ``out_ov``, ``driven_mlp``, ``with_mlp``: a relation and
    the listed poles' kind) as ``L12 mlp7934 − 1.23``."""
    rows = zip(*(e[f"{name}_{c}"] for c in ("layer", "neuron", "pole", value)))
    mark = UNIT[name.rsplit("_", 1)[1]]
    return " | ".join(f"L{l} {mark}{n} {'+' if p > 0 else '−' if p < 0 else '±'} {v:.2f}" for l, n, p, v in list(rows)[:k] if l >= 0)


def head_edge_list(e: dict, side: str, k: int = 6, value: str = "push", mark: str = "h") -> str:
    """A unit's first ``k`` related heads on one side (``in_head``, ``v_out_head``, ``driven_head``) as ``L12h3 1.23``;
    or experts (``in_expert``, ``o_out_expert``) with ``mark`` ``e``, as ``L12e37 1.23``."""
    rows = zip(e[f"{side}_layer"], e[side], e[f"{side}_{value}"])
    return " | ".join(f"L{l}{mark}{h} {v:.2f}" for l, h, v in list(rows)[:k] if l >= 0)


def show(e: dict) -> None:
    skip_prefix = ("top_", "src_pos", "src_share", "match_pos", "match_head", "match_share", "match_partner",
                   "pairs_", "feeds_", "in_", "out_", "driven_", "with_", "v_in_", "q_in_", "k_in_",
                   "v_out_", "q_out_", "k_out_", "o_in_", "r_in_", "o_out_", "r_out_", "o_driven_", "r_driven_", "mean_c")
    for k, v in e.items():
        if k.endswith(("_ids", "_val")) or k.startswith(skip_prefix):
            continue
        if k == "contexts" and ("src_contexts" in e or "match_contexts" in e):  # marked contexts supersede plain ones
            continue
        if k in ("contexts", "src_contexts", "match_contexts"):
            for c in str(v).split(" ‖ "):
                print(f"  {'context':14s} {c}")
        else:
            print(f"  {k:14s} {v:.4g}" if isinstance(v, float) else f"  {k:14s} {v}")
    for side, value, name in (("pairs", "val", "pairs"), ("feeds", "share", "feeds"),
                              ("in", "push", "in edges"), ("out", "push", "out edges"),
                              ("v_in", "push", "v in edges"), ("q_in", "push", "q in edges"), ("k_in", "push", "k in edges"),
                              ("o_in", "push", "o in edges"), ("r_in", "push", "r in edges"),
                              ("driven", "share", "driven by"), ("o_driven", "share", "o driven by"),
                              ("r_driven", "share", "r driven by"), ("with", "lift", "fires with")):
        for kind in UNIT:
            if f"{side}_{kind}_layer" in e:
                print(f"  {f'{name} ({kind})':14s} {edge_list(e, f'{side}_{kind}', value=value)}")
    for side, value, name in (("in_head", "push", "in head edges"), ("v_out_head", "push", "v out heads"),
                              ("q_out_head", "push", "q out heads"), ("k_out_head", "push", "k out heads"),
                              ("v_in_head", "push", "v in heads"), ("q_in_head", "push", "q in heads"),
                              ("k_in_head", "push", "k in heads"), ("o_in_head", "push", "o in heads"),
                              ("r_in_head", "push", "r in heads")):
        if f"{side}_layer" in e:
            print(f"  {name:14s} {head_edge_list(e, side, value=value)}")
    for side, name in (("in_expert", "in experts"), ("o_in_expert", "o in experts"), ("r_in_expert", "r in experts"),
                       ("v_in_expert", "v in experts"), ("q_in_expert", "q in experts"), ("k_in_expert", "k in experts"),
                       ("o_out_expert", "o out experts"), ("r_out_expert", "r out experts")):
        if f"{side}_layer" in e:
            print(f"  {name:14s} {head_edge_list(e, side, mark='e')}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("show", "head", "expert", "search"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--layers", default=None, help="a-b or a,b,c")
    ap.add_argument("--column", default="write_R_str")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--site", default="mlp", choices=tuple(SITES), help="mlp: MLP neurons; ov: a gated mixer's OV neurons; "
                    "qk: a DeltaNet's QK neurons; k, q: a softmax attention's K or Q neurons")
    args = ap.parse_args()
    unit = UNIT[args.site]
    from neuron_lens.models import arch

    if args.what == "show":
        layer, neuron = int(args.args[0]), int(args.args[1])
        for pole in site_signs(MODEL, args.site) if len(args.args) < 3 else [1 if args.args[2] == "+" else -1]:
            print(f"\nL{layer} {unit}{neuron} {'+' if pole > 0 else '−'}")
            show(entry(layer, neuron, pole, site=args.site))
    elif args.what == "head":
        layer, head = int(args.args[0]), int(args.args[1])
        print(f"\n{arch.head_id(MODEL, layer, head)}")
        show(head_entry(layer, head))
    elif args.what == "expert":
        layer, expert = int(args.args[0]), int(args.args[1])
        print(f"\n{arch.expert_id(layer, expert)}")
        show(expert_entry(layer, expert))
    else:
        pattern = re.compile(args.args[0])
        if args.layers is None:
            layers = sorted(int(p.stem[1:]) for p in (catalog_dir() / SITES[args.site] / "reads").glob("L*.parquet"))
        elif "-" in args.layers:
            a, b = args.layers.split("-")
            layers = range(int(a), int(b) + 1)
        else:
            layers = [int(x) for x in args.layers.split(",")]
        hits = 0
        for layer in layers:
            col = load_layer(layer, site=args.site).column(args.column).to_pylist()
            f = len(col) // len(site_signs(MODEL, args.site))
            for row, s in enumerate(col):
                if s and pattern.search(s):
                    print(f"L{layer} {unit}{row % f} {'+' if row < f else '−'}  {s}")
                    hits += 1
                    if hits >= args.limit:
                        return


if __name__ == "__main__":
    main()
