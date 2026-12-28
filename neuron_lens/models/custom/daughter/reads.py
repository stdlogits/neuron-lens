"""Daughter-specific readouts: copy-head R-lens (pre-scatter copy-gate + copy-lag + direct end-to-end log P),
pointer QK readouts (``copy_target`` and shifted ``copy_after``), and the 128-feature ``descriptors`` basis.

Standard ``neuron-lens`` tables stay untouched under ``data/catalog/daughter-eim1/``; this module adds:

- ``data/fits/copy-daughter-eim1-L2-daughter.pt``: exact RelP reverse-mode R-lens through Daughter's output head
  (joint vocab + pointer softmax and ``scatter_add``) in two halves for split-half checks:
  - ``copy_gate`` (``[L, d]`` for ``mid`` and ``out``): ``mean_{t0} Σ_{t>=t0} ∂logit(P_copy(t)) / ∂h_L(t0)``;
  - ``copy_lag`` (``[L, K, d]``): ``∂log α_{t, t-Δ} / ∂h_L(t0)`` for copy lags ``Δ = 0..K-1``;
  - ``vocab_pre`` (``[L, V, d]``): ``∂log p_t(c) / ∂h_L(t0)`` (pre-scatter vocab log-probs);
  - ``logp`` (``[L, V, d]``): ``∂log P_t(c) / ∂h_L(t0)`` (full post-scatter output log-probs);
- ``mlp_neurons/copy_reads/L<layer>.parquet`` and ``ov_neurons/copy_reads/L<layer>.parquet``: per pole, ``copy_gate``,
  ``copy_lag``, ``copy_target_*``, ``copy_after_*``, ``write_full_R_*``, and ``write_desc_*`` / ``read_desc_*``;
- ``heads/copy_reads.parquet``;
- ``descriptors/features.parquet``: all 128 frozen descriptor features with labels, positive characters, norms and top
  reading/writing MLP neurons.
"""
import time

import pyarrow as pa
import torch
import torch.nn.functional as F

from relp import layers
from relp.layers.compose import _run as _run_layers
from rslens.transport import SKIP_FIRST

from neuron_lens.estimator import lenses
from neuron_lens.models import registry
from neuron_lens.models.custom.daughter import modeling as daughter
from neuron_lens.units import mlp as mlp_neurons
from neuron_lens.data.catalog import TOP, catalog_dir, fixed, head_keys, kept, neuron_keys, put, round_tf32, site_signs, tokenizer, write, write_heads
from neuron_lens.data.corpus import lens_docs
from neuron_lens.paths import CORPUS_DIR, FITS

MAX_LAG = 32
TOP_DESC = 16

# Labels for the 128 frozen rows of ``descriptors`` (rows 0-95 semantic/grammar, 96-127 Mandarin phonology),
# read directly from the positive character sets in Sauers/daughter-eim1.
DESCRIPTOR_LABELS: list[str] = [
    # 0-9: punctuation, pronouns, people, kinship
    "punctuation & exclamations", "line & sentence breaks", "1st-person pronouns", "2nd-person pronouns",
    "3rd-person pronouns", "all pronouns", "people & family roles", "female & child roles",
    "youth & smallness", "kinship & home",
    # 10-21: emotion, memory, time, seasons
    "love & affection", "desire & fondness", "past & already", "future & still",
    "memory & longing", "years & eras", "four seasons", "time & calendar",
    "moments & duration", "morning & daytime", "night & moon", "slow, old & enduring",
    # 22-29: cognition, senses, speech, music, writing
    "knowing & learning", "hearing & sound", "speech & knowledge", "speaking & calling",
    "music, song & poetry", "singing & calling out", "writing, names & verse", "seeing & gazing",
    # 30-45: poetic imagery & nature
    "clothing & silk", "body & tears", "flowers & spring flora", "trees & foliage",
    "winter, frost & cold", "rivers, water & boats", "rain, drops & tears", "wind, clouds & smoke",
    "sky, stars & cosmos", "light, lamps & glow", "colors & jade", "earth, mountains & roads",
    "dreams & sleep", "home, doors & windows", "joy, wine & warmth", "parting, heartbreak & tears",
    # 46-62: objects, adjectives, verbs, quantities
    "poetic objects", "descriptive adjectives", "motif & imagery nouns", "giving & exchanging",
    "waiting, wishing & hoping", "togetherness & company", "meeting, returning & parting", "going, looking & seeking",
    "motion & arrival verbs", "staying & remaining", "becoming & beginning", "buying, selling & debt",
    "numbers & counts", "measure words", "small & faint", "full & abundant", "all & totality",
    # 63-78: grammar, particles, modifiers
    "suffixes & particles", "structural particles", "conjunctions", "plural & collective",
    "aspect & frequency adverbs", "repetition & return adverbs", "sentence-final particles", "modal verbs",
    "negation & emptiness", "intensifiers", "question words", "demonstratives",
    "resultative complements", "locatives & position", "similes & likeness", "prepositions & coverbs",
    # 79-95: coarse POS, register, themes
    "transitive & mental verbs", "intransitive & change verbs", "cognitive & speech verbs", "everyday verbs",
    "temporal & recurring words", "spatial & pronominal core", "classical literary register", "adverbial & modal core",
    "melancholy & coldness", "animate & kinship", "domestic & tangible nouns", "abstract & emotional nouns",
    "concrete poetic nouns", "nature & weather nouns", "sensory adjectives", "core lyrical motifs", "parting & leaving",
    # 96-127: Mandarin phonology (rhymes/finals, initials/glides, tones)
    "rhyme -a / -ang", "rhyme -e / -o / -uo", "rhyme -ie / -üe / -ian", "rhyme -i",
    "rhyme apical -i (z/c/s/zh/ch/sh)", "rhyme -ü / -i", "rhyme -u / -ü / -ou", "rhyme -ai",
    "rhyme -ei / -ui", "rhyme -an / -ian / -uan", "rhyme -ian / -an", "rhyme -en / -un / -in",
    "rhyme -in / -ing", "rhyme -ang", "rhyme -eng / -ing / -ong", "rhyme -ing / -eng",
    "rhyme -ong / -eng", "rhyme -ao", "rhyme -ou / -iu / -ao",
    "initial labial (b/p/m/f)", "initial alveolar/velar", "initial sibilant/dental", "initial retroflex (zh/ch/sh/r)",
    "initial nasal/liquid (m/n/l/r)", "initial aspirated", "glide -i- / -ü-", "glide -u-",
    "tone level (píng, 1st/2nd)", "tone 4th (qù)", "tone 1st/3rd", "tone neutral (qīngshēng)",
    "non-hanzi / punctuation",
]
assert len(DESCRIPTOR_LABELS) == 128


class CopyAccumulator:
    """Two-half accumulator for Daughter's output-head R-lenses (``copy_gate``, ``copy_lag``, ``vocab_pre``, ``logp``)
    at every layer's ``mid`` and ``out`` (including the last layer's ``out``, right before final norm)."""

    def __init__(self, n_layers: int, d: int, V: int, max_lag: int = MAX_LAG, device="cpu"):
        shapes = {
            "copy_gate": (1, d),
            "copy_lag": (max_lag, d),
            "vocab_pre": (V, d),
            "logp": (V, d),
        }
        self.sums = {
            (name, target, half): torch.zeros(n_layers, *shape, device=device)
            for name, shape in shapes.items()
            for target in ("mid", "out")
            for half in (0, 1)
        }
        self.n_docs = [0, 0]

    def mean(self, name: str, target: str, half: int | None = None) -> torch.Tensor:
        halves = (0, 1) if half is None else (half,)
        n = sum(self.n_docs[h] for h in halves)
        return sum(self.sums[(name, target, h)] for h in halves) / n

    def split_half(self, name: str, target: str) -> list[float]:
        a, b = self.sums[(name, target, 0)], self.sums[(name, target, 1)]
        n0, n1 = self.n_docs
        if not (n0 and n1):
            return [float("nan")] * a.shape[0]
        return [((a[l] / n0 - b[l] / n1).norm() / ((a[l] + b[l]) / (n0 + n1)).norm().clamp_min(1e-30)).item()
                for l in range(a.shape[0])]

    def state(self) -> dict:
        return {"sums": {k: v.cpu() for k, v in self.sums.items()}, "n_docs": list(self.n_docs)}

    @classmethod
    def from_state(cls, state: dict, device="cpu") -> "CopyAccumulator":
        acc = cls.__new__(cls)
        acc.sums = {k: v.to(device) for k, v in state["sums"].items()}
        acc.n_docs = list(state["n_docs"])
        return acc


def _output_head_cotangents(lm: daughter.DaughterForCausalLM, h: torch.Tensor, ids_in: torch.Tensor, S: int,
                            max_lag: int = MAX_LAG) -> tuple[torch.Tensor, list[tuple[str, int, int]]]:
    """Exact RelP cotangents ``gh`` ``[B_tot, N, d]`` at the last layer's output (before final norm) for the four
    output-head targets summed over valid target positions ``t ∈ [S, T_in)``:

    - ``copy_gate`` (1 row): ``Σ_t logit(P_copy(t))``;
    - ``copy_lag`` (``max_lag`` rows): ``Σ_{t >= Δ} (N / n_Δ) log α_{t, t-Δ}``;
    - ``vocab_pre`` (``V`` rows): ``Σ_t log p_t(c)``;
    - ``logp`` (``V`` rows): ``Σ_t log P_t(c)``.

    Under RelP, ``lm_head`` reads final ``rms_norm`` with the LN rule (rsqrt held) while ``pointer_q`` and ``pointer_k``
    read its true derivative (no q/k norms, matching ``layers._scores_norm``)."""
    T, d = h.shape
    N = T - S
    V = lm.config.vocab_size
    ks = lm.config.key_shift_dims
    dev = h.device
    gamma = lm.model.norm.weight.float()
    eps = lm.model.norm.variance_epsilon
    r = torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)  # [T, 1]
    x = h * r * gamma  # [T, d]

    Wu = lm.lm_head.weight.float()  # [V, d]
    Wq = lm.pointer_q.weight.float()  # [d, d]
    Wk = lm.pointer_k.weight.float()  # [d, d]
    v_logits = F.linear(x, Wu) + lm.output_bias[:T].float()  # [T, V]
    q = F.linear(x, Wq)  # [T, d]
    k = F.linear(x, Wk)  # [T, d]
    k_sh = torch.cat((F.pad(k[:-1, :ks], (0, 0, 1, 0)), k[:, ks:]), dim=-1) if ks else k  # [T, d]
    scale = d ** -0.5
    p_scores = (q @ k_sh.T) * scale + lm.pointer_pos_bias[:T, :T].float()
    causal = torch.ones(T, T, dtype=torch.bool, device=dev).tril()
    p_scores = p_scores.masked_fill(~causal, float("-inf"))

    # Joint softmax at valid rows [S..T-1]
    both = torch.cat((v_logits[S:], p_scores[S:]), dim=-1)  # [N, V + T]
    probs = both.softmax(-1)
    p_voc, alpha = probs[:, :V], probs[:, V:]  # [N, V], [N, T]
    p_copy = alpha.sum(-1, keepdim=True).clamp_min(1e-30)  # [N, 1]
    p_noncopy = p_voc.sum(-1, keepdim=True).clamp_min(1e-30)  # [N, 1]
    P = p_voc.clone().scatter_add_(1, ids_in[None, :].expand(N, T), alpha).clamp_min(1e-30)  # [N, V]

    # Build cotangent batches (gv [b, N, V], ga [b, N, T]) for each target:
    # 1) copy_gate: [1, N, V] and [1, N, T]
    gv_gate = -(p_voc / p_noncopy)[None]
    ga_gate = (alpha / p_copy)[None]

    # 2) copy_lag: for Δ = 0..max_lag-1, log α_{t, t-Δ} = z^copy_{t, t-Δ} - lse_t
    t_rows = torch.arange(S, T, device=dev)  # [N]
    gv_lag = torch.zeros(max_lag, N, V, device=dev)
    ga_lag = torch.zeros(max_lag, N, T, device=dev)
    for delta in range(max_lag):
        ok = t_rows >= delta
        n_ok = int(ok.sum())
        if n_ok == 0:
            continue
        w = N / n_ok  # keeps mean over valid rows equal to mean over rows where lag Δ exists
        idx = ok.nonzero().squeeze(1)
        src = t_rows[ok] - delta
        gv_lag[delta, idx] = -w * p_voc[idx]
        ga_lag[delta, idx] = -w * alpha[idx]
        ga_lag[delta, idx, src] += w

    # 3) vocab_pre: log p_t(c) = z^voc_{t, c} - lse_t  -> gv[c, t, v] = 1_{v==c} - p_voc[t, v], ga[c, t, s] = -alpha[t, s]
    eye_v = torch.eye(V, device=dev)[:, None, :]  # [V, 1, V]
    gv_pre = eye_v - p_voc[None]  # [V, N, V]
    ga_pre = -alpha[None].expand(V, N, T)  # [V, N, T]

    # 4) logp: log P_t(c) -> gv[c, t, v] = (p_voc[t,c]/P[t,c]) 1_{v==c} - p_voc[t, v],
    #                        ga[c, t, s] = (alpha[t,s]/P[t,c]) 1_{ids[s]==c} - alpha[t, s]
    gv_full = (p_voc / P).T[:, :, None] * eye_v - p_voc[None]  # [V, N, V]
    match = (ids_in[None, :] == torch.arange(V, device=dev)[:, None]).float()  # [V, T]
    # ga_full[c, n, s] = alpha[n, s] * match[c, s] / P[n, c] - alpha[n, s]
    ga_full = (alpha[None] * match[:, None, :]) / P.T[:, :, None] - alpha[None]  # [V, N, T]

    gv = torch.cat((gv_gate, gv_lag, gv_pre, gv_full), dim=0)  # [B_tot, N, V]
    ga = torch.cat((ga_gate, ga_lag, ga_pre, ga_full), dim=0)  # [B_tot, N, T]

    # Pull (gv, ga) through unembed and pointer back to x_voc and x_ptr at valid positions S..T-1
    gx_voc = gv @ Wu  # [B_tot, N, d]
    gq = (ga @ k_sh) * scale  # [B_tot, N, d]
    gk_sh = (ga[:, :, S:].mT @ q[S:]) * scale  # [B_tot, N, d]
    gk = torch.cat((F.pad(gk_sh[:, 1:, :ks], (0, 0, 0, 1)), gk_sh[:, :, ks:]), dim=-1) if ks else gk_sh
    gx_ptr = gq @ Wq + gk @ Wk  # [B_tot, N, d]

    # Pull through final rms_norm: LN rule on gx_voc, true derivative on gx_ptr
    hs, rs = h[S:], r[S:]  # [N, d], [N, 1]
    gh = (gx_voc + gx_ptr) * (gamma * rs) - (hs * (rs.pow(3) / d)) * (hs * (gx_ptr * gamma)).sum(-1, keepdim=True)
    slices = [
        ("copy_gate", 0, 1),
        ("copy_lag", 1, 1 + max_lag),
        ("vocab_pre", 1 + max_lag, 1 + max_lag + V),
        ("logp", 1 + max_lag + V, 1 + max_lag + 2 * V),
    ]
    return gh, slices


@torch.no_grad()
def copy_r_lens_doc(lm: daughter.DaughterForCausalLM, ids: torch.Tensor, acc: CopyAccumulator, half: int,
                    max_lag: int = MAX_LAG) -> None:
    """Add one document's output-head R-lens estimates into ``acc`` (``mid`` and ``out`` for every layer)."""
    was = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        maps, h = _run_layers(lm.model, ids, rules="relp")
    finally:
        torch.set_float32_matmul_precision(was)
    h = h[0]
    dev = h.device
    ids_in = ids[:-1].to(dev)
    gh, slices = _output_head_cotangents(lm, h, ids_in, SKIP_FIRST, max_lag=max_lag)
    L = len(maps)

    def record(target: str, layer: int, est: torch.Tensor) -> None:
        for name, a, b in slices:
            s = acc.sums[(name, target, half)]
            s[layer] += est[a:b].to(s.device)

    record("out", L - 1, gh.mean(1))
    g = gh
    for layer in range(L - 1, -1, -1):
        g, mid, est = layers.vjp(maps[layer], g)
        record("mid", layer, mid)
        if layer > 0:
            record("out", layer - 1, est)
    acc.n_docs[half] += 1


def fit_copy_lens(model_id: str = daughter.DAUGHTER_REPO, docs: int = 1000, max_lag: int = MAX_LAG,
                  device: str = "cpu") -> dict:
    """Fit Daughter's copy-head R-lens over ``data/corpus/daughter.jsonl`` and save to ``data/fits/``."""
    t0 = time.perf_counter()
    tok = daughter.load_tokenizer(model_id)
    lm = daughter.load_pretrained(model_id).to(device).eval()
    rows = lens_docs(CORPUS_DIR / "daughter.jsonl", tok, docs, lm.config.max_position_embeddings, SKIP_FIRST + 2)
    L, d, V = lm.config.num_hidden_layers, lm.config.hidden_size, lm.config.vocab_size
    acc = CopyAccumulator(L, d, V, max_lag=max_lag, device=device)
    for i, r in enumerate(rows):
        copy_r_lens_doc(lm, torch.tensor(r, dtype=torch.long), acc, i % 2, max_lag=max_lag)
    path = FITS / f"copy-{registry.stem(model_id)}-L{L}-daughter.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"meta": {"model": model_id, "layers": L, "docs": len(rows), "max_lag": max_lag}, "state": acc.state()}
    torch.save(payload, path)
    print(f"{path.name}: {len(rows)} docs in {time.perf_counter() - t0:.1f}s", flush=True)
    for name in ("copy_gate", "copy_lag", "vocab_pre", "logp"):
        for target in ("mid", "out"):
            sh = " ".join(f"{x:.3f}" for x in acc.split_half(name, target))
            print(f"  split-half {name:9s} {target:3s}: {sh}", flush=True)
    return payload


def _top_desc(scores: torch.Tensor, k: int = TOP_DESC,
              dead: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, pa.Array]:
    """Top-``k`` of the 128 descriptor features per row of ``scores`` ``[n, 128]``."""
    vals, idx = scores.topk(k, dim=1)
    if dead is not None and dead.any():
        idx = idx.masked_fill(dead[:, None], -1)
        vals = vals.masked_fill(dead[:, None], float("nan"))
    preview = pa.array([
        " | ".join(f"D{i}:{DESCRIPTOR_LABELS[i]}" for i in row[:5] if i >= 0)
        for row in idx.tolist()
    ])
    return idx, vals, preview


def build_daughter_tables(model_id: str = daughter.DAUGHTER_REPO, device: str = "cpu") -> None:
    """Write Daughter's copy-head and descriptor catalog tables under ``data/catalog/<model>/``."""
    tok = daughter.load_tokenizer(model_id)
    sd = daughter.state_dict(model_id)
    L = registry.text_config(model_id).num_hidden_layers
    d = registry.text_config(model_id).hidden_size
    keep = kept(model_id)
    V = len(keep)

    copy_path = FITS / f"copy-{registry.stem(model_id)}-L{L}-daughter.pt"
    if not copy_path.exists():
        fit_copy_lens(model_id, device=device)
    cacc = CopyAccumulator.from_state(torch.load(copy_path, weights_only=False, map_location="cpu")["state"])

    # Whole-model R-lens (L2) and S-lens (L2), canonical two-sided trace_floor conditioned
    r_fit, s_fit = lenses.fits(model_id)
    J_out = lenses.conditioned_lens(model_id, "R_out", r_fit)  # natural-handed write / pointer QK transport
    J_mid = lenses.conditioned_lens(model_id, "R_mid", r_fit)  # natural-handed head/OV write
    K_mid = lenses.conditioned_lens(model_id, "S_mid", s_fit)  # natural-handed read_S
    K_out = lenses.conditioned_lens(model_id, "S_out", s_fit)  # natural-handed final residual key footprints
    # Full transport from layer L output to final residual: J_out[0] for L0, I for L1
    J_final = [J_out[l].float() if l < len(J_out) else torch.eye(d) for l in range(L)]

    E_all = sd["model.embed_tokens.weight"].float()
    E = E_all[keep] - E_all[keep].mean(0)  # [V, d]
    K_final = K_out[L - 1].float()  # [d, d]: embeddings -> final residual
    # Key footprints of every kept token at the final residual (normalized like 08_reads QK)
    X_fin = E @ K_final.T  # [V, d]
    X_fin = X_fin / X_fin.norm(dim=1, keepdim=True).clamp_min(1e-12)
    Pq = sd["pointer_q.weight"].float()  # [d, d]
    Pk = sd["pointer_k.weight"].float()  # [d, d]
    ks = d // 2
    K_tok = X_fin @ Pk.T  # [V, d]: first 64 dims match s-1 (copy_after), last 64 dims match s (copy_target)

    # Descriptor projections: embed = (in_w + in_m @ D).T, unembed = (out_w + out_m @ D).T
    in_m = sd["input_meaning"].float()    # [d, 128]
    out_m = sd["output_meaning"].float()  # [d, 128]
    D_mat = sd["descriptors"].float()     # [128, 384]

    # Per-layer MLP copy_reads tables + collect descriptor affinities across all neurons
    all_desc_read = []
    all_desc_write = []
    for layer in range(L):
        wd = mlp_neurons.writes(model_id, layer).float()  # [d, f]
        f = wd.shape[1]
        wn = wd / wd.norm(dim=0, keepdim=True).clamp_min(1e-12)  # unit write directions [d, f]

        cols = neuron_keys(layer, f, model=model_id)
        # Option 2: copy-gate and copy-lag R-lens applied to unit write direction
        cg = cacc.mean("copy_gate", "out")[layer, 0]  # [d]
        cl = cacc.mean("copy_lag", "out")[layer]      # [K, d]
        gate_score = (wn.T @ cg).float()              # [f]
        lag_scores = (wn.T @ cl.T).float()            # [f, K]
        lag_val, lag_top = lag_scores.max(dim=1)
        cols["copy_gate"] = pa.array(gate_score.numpy())
        cols["copy_lag"] = fixed(lag_scores)
        cols["copy_lag_top"] = pa.array(lag_top.to(torch.int16).numpy())
        cols["copy_lag_val"] = pa.array(lag_val.numpy())

        # Option 1: direct end-to-end log P R-lens
        M_full = cacc.mean("logp", "out")[layer][keep]  # [V, d]
        lg_full = wn.T @ M_full.T  # [f, V]
        lg_full_z = (lg_full - lg_full.mean(0)) / lg_full.std(0).clamp_min(1e-8)
        top_v, top_i = lg_full.topk(TOP, dim=1)
        put(cols, "write_full_R", keep[top_i], top_v, model=model_id)
        zt_v, zt_i = lg_full_z.topk(TOP, dim=1)
        put(cols, "write_full_R_z", keep[zt_i], zt_v, model=model_id)

        # Option 3: pointer QK readout via standard R-lens + S-lens
        # Transport unit write to final residual, RMS-normalize like readout.py, project through pointer.q
        w_fin = J_final[layer] @ wn  # [d, f]
        w_fin = w_fin * torch.rsqrt(w_fin.pow(2).mean(0, keepdim=True) + 1e-6)
        q_w = (Pq @ w_fin).T  # [f, d]
        for name, sl in (("copy_after", slice(0, ks)), ("copy_target", slice(ks, d))):
            sc = q_w[:, sl] @ K_tok[:, sl].T / (ks ** 0.5)  # [f, V]
            tv, ti = sc.topk(TOP, dim=1)
            put(cols, name, keep[ti], tv, model=model_id)
            scz = (sc - sc.mean(0)) / sc.std(0).clamp_min(1e-8)
            zv, zi = scz.topk(TOP, dim=1)
            put(cols, f"{name}_z", keep[zi], zv, model=model_id)

        # Descriptor readouts (128 features):
        # Write side: how strongly w_fin activates each descriptor row of output_meaning
        w_desc = w_fin.T @ out_m  # [f, 128]
        all_desc_write.append(w_desc)
        di, dv, ds = _top_desc(w_desc)
        cols["write_desc_ids"] = fixed(di.to(torch.int16))
        cols["write_desc_val"] = fixed(round_tf32(dv.float()))
        cols["write_desc_str"] = ds

        # Read side: neuron's read covector pulled through S_mid to embedding space, projected onto input_meaning
        c_read = mlp_neurons.directions(model_id, layer)["gate"].float()  # [f, d]
        c_emb = c_read @ K_mid[layer].float()  # [f, d]
        c_emb = c_emb / c_emb.norm(dim=1, keepdim=True).clamp_min(1e-12)
        r_desc = c_emb @ in_m  # [f, 128]
        all_desc_read.append(r_desc)
        di, dv, ds = _top_desc(r_desc)
        cols["read_desc_ids"] = fixed(di.to(torch.int16))
        cols["read_desc_val"] = fixed(round_tf32(dv.float()))
        cols["read_desc_str"] = ds

        write(cols, catalog_dir(model_id) / "mlp_neurons" / "copy_reads" / f"L{layer:02d}.parquet")
        print(f"mlp_neurons/copy_reads/L{layer:02d}.parquet written ({f} poles)", flush=True)

    # Synthetic OV neurons copy_reads (when ov-basis.pt is fitted)
    from neuron_lens.units import ov as ov_neurons
    for layer in ov_neurons.layers(model_id):
        ov_d = ov_neurons.directions(model_id, layer)
        W = ov_d["write"].float()  # [d, n]
        n_ov = W.shape[1]
        P = len(site_signs(model_id, "ov"))
        dead_u = (~ov_neurons.basis(model_id, layer)["live"].bool().cpu()
                  if ov_neurons.fitted(model_id, layer)
                  else torch.zeros(n_ov, dtype=torch.bool))
        dead = torch.cat([dead_u] * P) if P > 1 else dead_u
        live_rows = ~dead
        wn = W / W.norm(dim=0, keepdim=True).clamp_min(1e-12)
        wn2 = torch.cat([wn, -wn], dim=1) if P > 1 else wn  # [d, P*n]: + poles then − poles
        cg = cacc.mean("copy_gate", "mid")[layer, 0]
        cl = cacc.mean("copy_lag", "mid")[layer]
        lp = cacc.mean("logp", "mid")[layer]
        cols = neuron_keys(layer, n_ov, model=model_id, site="ov")

        def _put_live(name: str, ids: torch.Tensor, val: torch.Tensor) -> None:
            put(cols, name, ids.masked_fill(dead[:, None], -1),
                val.masked_fill(dead[:, None], float("nan")), model=model_id)

        gate_sc = (wn2.T @ cg).float().masked_fill(dead, float("nan"))
        cols["copy_gate"] = pa.array(gate_sc.numpy(), pa.float32())
        lag_sc = (cl @ wn2).T.float()
        lv, lt = lag_sc.max(dim=1)
        cols["copy_lag"] = fixed(lag_sc.masked_fill(dead[:, None], float("nan")))
        cols["copy_lag_top"] = pa.array(lt.masked_fill(dead, -1).to(torch.int16).numpy(), pa.int16())
        cols["copy_lag_val"] = pa.array(lv.masked_fill(dead, float("nan")).numpy(), pa.float32())
        logp_sc = (lp @ wn2).T[:, keep]
        vals, idx = logp_sc.topk(TOP, dim=1)
        _put_live("write_full_R", keep[idx], vals)
        ref_lp = logp_sc[live_rows] if live_rows.sum() > 1 else logp_sc
        z = (logp_sc - ref_lp.mean(0)) / ref_lp.std(0).clamp_min(1e-8)
        zvals, zidx = z.topk(TOP, dim=1)
        _put_live("write_full_R_z", keep[zidx], zvals)
        w_fin = J_mid[layer].float() @ wn2
        w_fin = w_fin * torch.rsqrt(w_fin.pow(2).mean(0, keepdim=True) + 1e-6)
        q_w = (Pq @ w_fin).T
        for name, sl in (("copy_after", slice(0, ks)), ("copy_target", slice(ks, d))):
            sc = q_w[:, sl] @ K_tok[:, sl].T / (ks ** 0.5)
            tv, ti = sc.topk(TOP, dim=1)
            _put_live(name, keep[ti], tv)
            ref_sc = sc[live_rows] if live_rows.sum() > 1 else sc
            scz = (sc - ref_sc.mean(0)) / ref_sc.std(0).clamp_min(1e-8)
            zv, zi = scz.topk(TOP, dim=1)
            _put_live(f"{name}_z", keep[zi], zv)
        di, dv, ds = _top_desc(w_fin.T @ out_m, dead=dead)
        cols["write_desc_ids"] = fixed(di.to(torch.int16))
        cols["write_desc_val"] = fixed(round_tf32(dv.float()))
        cols["write_desc_str"] = ds
        c_val = ov_d["value"].float()
        c_val2 = torch.cat([c_val, -c_val], dim=0) if P > 1 else c_val
        c_emb = c_val2 @ K_out[layer - 1].float() if layer > 0 else c_val2
        c_emb = c_emb / c_emb.norm(dim=1, keepdim=True).clamp_min(1e-12)
        di, dv, ds = _top_desc(c_emb @ in_m, dead=dead)
        cols["read_desc_ids"] = fixed(di.to(torch.int16))
        cols["read_desc_val"] = fixed(round_tf32(dv.float()))
        cols["read_desc_str"] = ds
        write(cols, catalog_dir(model_id) / "ov_neurons" / "copy_reads" / f"L{layer:02d}.parquet")
        print(f"ov_neurons/copy_reads/L{layer:02d}.parquet written ({P * n_ov} poles)", flush=True)

    # Head copy_reads table (each head's mean output direction across its top firings)
    h_acts = torch.load(catalog_dir(model_id).parent.parent / "acts" / f"{registry.stem(model_id)}.pt",
                        weights_only=False, map_location="cpu")
    h_out = h_acts["state"]["top"]["h_out"].float()  # [L, H, K, d]
    H = h_out.shape[1]
    h_cols = head_keys(model_id)
    h_gate, h_lag, h_lag_top, h_lag_val = [], [], [], []
    h_wd_ids, h_wd_val, h_wd_str = [], [], []
    for layer in range(L):
        cg = cacc.mean("copy_gate", "mid")[layer, 0]  # heads write at mid
        cl = cacc.mean("copy_lag", "mid")[layer]
        for h in range(H):
            mean_o = h_out[layer, h, :24].mean(0)  # mean output over top 24 firings
            unit_o = mean_o / mean_o.norm().clamp_min(1e-12)
            h_gate.append(float(unit_o @ cg))
            ls = (cl @ unit_o).float()
            h_lag.append(ls)
            lv, lt = ls.max(0)
            h_lag_top.append(int(lt))
            h_lag_val.append(float(lv))
            wf = J_mid[layer].float() @ unit_o
            wf = wf * torch.rsqrt(wf.pow(2).mean() + 1e-6)
            wd_sc = (wf @ out_m)[None]
            di, dv, ds = _top_desc(wd_sc)
            h_wd_ids.append(di[0])
            h_wd_val.append(dv[0])
            h_wd_str.append(ds[0].as_py())
    h_cols["copy_gate"] = pa.array(h_gate, pa.float32())
    h_cols["copy_lag"] = fixed(torch.stack(h_lag))
    h_cols["copy_lag_top"] = pa.array(h_lag_top, pa.int16())
    h_cols["copy_lag_val"] = pa.array(h_lag_val, pa.float32())
    h_cols["write_desc_ids"] = fixed(torch.stack(h_wd_ids).to(torch.int16))
    h_cols["write_desc_val"] = fixed(round_tf32(torch.stack(h_wd_val).float()))
    h_cols["write_desc_str"] = pa.array(h_wd_str)
    write_heads(h_cols, catalog_dir(model_id) / "heads" / "copy_reads.parquet", model=model_id)
    print("heads/copy_reads.parquet written", flush=True)

    # Descriptors table: all 128 frozen features + top reading/writing MLP neurons
    # Flatten L0..L1 MLP neurons: row l*f + n
    f0 = all_desc_read[0].shape[0]
    R_all = torch.cat(all_desc_read, dim=0)   # [L*f, 128]
    W_all = torch.cat(all_desc_write, dim=0)  # [L*f, 128]
    d_cols = {
        "feature": pa.array(list(range(128)), pa.int16()),
        "kind": pa.array(["semantic" if i < 96 else "phonology" for i in range(128)]),
        "label": pa.array(DESCRIPTOR_LABELS),
        "n_chars": pa.array([(D_mat[i] > 0.05).sum().item() for i in range(128)], pa.int16()),
        "chars": pa.array([
            "".join(tok.decode([int(j)]) for j in (D_mat[i] > 0.05).nonzero().squeeze(1)[
                D_mat[i][(D_mat[i] > 0.05)].argsort(descending=True)].tolist())
            for i in range(128)
        ]),
        "norm": pa.array(D_mat.norm(dim=1).numpy()),
        "in_meaning_norm": pa.array(in_m.norm(dim=0).numpy()),
        "out_meaning_norm": pa.array(out_m.norm(dim=0).numpy()),
    }
    for side, M in (("read", R_all.T), ("write", W_all.T)):  # [128, L*f]
        vals, idx = M.topk(8, dim=1)
        d_cols[f"top_{side}_layer"] = fixed((idx // f0).to(torch.int16))
        d_cols[f"top_{side}_unit"] = fixed((idx % f0).to(torch.int32))
        d_cols[f"top_{side}_val"] = fixed(vals.float())
    write(d_cols, catalog_dir(model_id) / "descriptors" / "features.parquet")
    print("descriptors/features.parquet written (128 features)", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=daughter.DAUGHTER_REPO)
    ap.add_argument("--docs", type=int, default=1000)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    fit_copy_lens(args.model, docs=args.docs, device=args.device)
    build_daughter_tables(args.model, device=args.device)
