"""Hub model-card (rs-lenses-<family>) rendering."""
from neuron_lens.models import geometry, plans, registry
from scripts.release.facts import *  # noqa: F401,F403


def other_families(fam: str, dataset: bool) -> str:
    """The released families but this one, linked (a family is released once one of its models has a record)."""
    return listing(f"{TITLE[g]} ({repo_link(public(g)[dataset], dataset)})" for g in FAMILIES if g != fam and family_facts(g))


# ---------------------------------------------------------------- the lens card

def lens_models_table(f: dict) -> str:
    has_bar = any(
        "R_in" in x.get("lenses", {}).get("text", {}) or "R_attn" in x.get("lenses", {}).get("text", {})
        for x in f.values()
    )
    has_hess = any(
        any(k.startswith(("HR_", "HS_")) for k in x.get("lenses", {}).get("text", {}))
        for x in f.values()
    )
    r_keys = ("R", "R_mid", "R_in", "R_attn") if has_bar else ("R", "R_mid")
    hr_keys = ("HR_out", "HR_mid", "HR_in", "HR_attn") if has_bar else ("HR_out", "HR_mid")
    hs_keys = ("HS_mid", "HS_out")
    rows = []
    for m, x in f.items():
        t = x.get("lenses", {}).get("text", {})
        r = ", ".join(t[k] for k in r_keys if k in t) or "–"
        s = ", ".join(t[k] for k in ("S_mid", "S_out") if k in t) or t.get("S", "–")
        cells = [
            model_link(m),
            f"`{x['dir']}/`",
            f"{x['layers']}, {x['d_model']:,}",
            f"{r}{' †' if whole_r(t, x['layers'], m) else ''}",
            s,
        ]
        if has_hess:
            hr = ", ".join(t[k] for k in hr_keys if k in t) or "–"
            hs = ", ".join(t[k] for k in hs_keys if k in t) or "–"
            cells += [hr, hs]
        cells.append(x.get("scale", {}).get("split", "–"))
        rows.append("| " + " | ".join(cells) + " |")
    dagger = any(whole_r(x.get("lenses", {}).get("text", {}), x["layers"], m) for m, x in f.items())
    r_head = "R-lens (out, mid, in, attn)" if has_bar else "R-lens (from outputs, from MLP inputs)"
    s_head = "S-lens (to MLP inputs, to outputs)"
    head = ["model", "folder", "layers, d", r_head, s_head]
    if has_hess:
        head += [
            "R-Hessian (out, mid, in, attn)" if has_bar else "R-Hessian (out, mid)",
            "S-Hessian (mid, out)",
        ]
    head.append("cov")
    return ("| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join(rows) + "\n"
            + ("\n† A split-half recorded for the R-lens through the whole model; this release's R-lens ends at the "
               "penultimate layer (§30), and its record replaces this one.\n" if dagger else ""))


def lens_files_table(fam: str, f: dict) -> str:
    rows = ["| file | lens | maps |", "|---|---|---|",
            "| `<folder>/r-lens/lens.pt` | R, `J[L]` | layer `L`'s output → the penultimate layer's output (the residual "
            "entering the last block), `[d, d]`; `J[n − 2]` and `J[n − 1]` are the identity |",
            "| `<folder>/r-lens/mid.pt` | R, `J[L]` | layer `L`'s MLP input → the penultimate layer's output; `J[n − 1]` is the "
            "identity (the last block's MLP input, which the logit lens reads) |",
            "| `<folder>/r-lens/hess.pt` | R-lens streaming U-statistic Hessians (`out`, `in`) | per-target, per-layer "
            "within-document U-statistic Hessians `(Σ_out, Σ_in)` (`[d, d]`, symmetrized) fitted alongside the R-lens for "
            "the zero-tuning canonical readout law (two-sided `trace_floor` conditioning on natural-handed `R-out` / "
            "`R-residual` reads, and `Σ_in` trace noise floor inside `read_metric` on cross-handed `R-in` reads) |",
            "| `<folder>/s-lens/mid.pt` | S, `K[L]` | token embeddings → layer `L`'s MLP input |",
            "| `<folder>/s-lens/out.pt` | S, `K[L]` | token embeddings → layer `L`'s output |",
            "| `<folder>/s-lens/hess.pt` | S-lens streaming U-statistic Hessians (`out`, `in`) | per-target, per-layer "
            "within-document U-statistic Hessians `(Σ_out, Σ_in)` (`[d, d]`, symmetrized) fitted alongside the S-lens for "
            "the zero-tuning canonical readout law (two-sided `trace_floor` conditioning on natural-handed `S-in` reads, "
            "and `Σ_out` trace noise floor inside embedding-Gram `polar` on cross-handed `S-out` / `S-residual` reads) |",
            "| `<folder>/cov.pt` | the residual's full covariance, `in`, `mid` | `Cov(x / rms)` at every norm's "
            "input: `in[L]` layer `L`'s input (`in[n]` the final norm's), `mid[L]` its MLP input, `[d, d]` each |"]
    if fam == "sprout-1.1":
        rows[2] = ("| `<folder>/r-lens/lens.pt` | R, `J[L]` | layer `L`'s cell accumulator after the MLP → the "
                   "readout router's output, `[d, d]` (all `n` layers) |")
        rows[3] = "| `<folder>/r-lens/mid.pt` | R, `J[L]` | layer `L`'s MLP input (post-`mlp_router`) → the readout router's output |"
        rows.insert(4, "| `<folder>/r-lens/in.pt` | R, `J[L]` | layer `L`'s mixer input (post-`attn_router`) → the readout router's output |")
        rows.insert(5, "| `<folder>/r-lens/attn.pt` | R, `J[L]` | layer `L`'s cell accumulator after the mixer → the readout router's output |")
        rows[7] = "| `<folder>/s-lens/mid.pt` | S, `K[L]` | token embeddings → layer `L`'s MLP input (post-`mlp_router`) |"
        rows[8] = ("| `<folder>/s-lens/out.pt` | S, `K[L]` | token embeddings → layer `L + 1`'s mixer input "
                   "(post-`attn_router`) for `L < n − 1`, and the `readout_router`'s output at `L = n − 1` |")
    elif fam == "daughter":
        rows[2] = ("| `<folder>/r-lens/lens.pt` | R, `J[L]` | layer `L`'s output → the final layer's output "
                   "(`n − 1`), `[d, d]` (all `n` layers; `J[n − 1]` is the identity) |")
        rows[3] = ("| `<folder>/r-lens/mid.pt` | R, `J[L]` | layer `L`'s MLP input → the final layer's output "
                   "(`n − 1`), `[d, d]` (all `n` layers) |")
        rows.insert(5, "| `<folder>/copy-lens/lens.pt` | copy-head R-lens | per-layer `mid`/`out` Jacobians into "
                       "Daughter's output copy head (`copy_gate`, `copy_lag`, `vocab_pre`, `logp`), with `split_half` |")
    from neuron_lens.units import kq as kq_neurons
    if any(kq_neurons.fitted_layers(m) and ((FITS / f"kq_basis_{registry.stem(m)}.pt").exists() or config_rows(x, "k-neurons-reads"))
           for m, x in f.items()):
        rows.append("| `<folder>/kq-basis.pt` | synthetic K and Q ICA bases | per-head whitening and `logcosh` FastICA "
                    "bases (`k`, `q`) fitted on key and query activations (block-split across rotary RoPE and non-rotary "
                    "NoPE subspaces, or across shifted/unshifted halves where keys are shifted), with split-half "
                    "stability, kurtosis and skew |")
    if any((FITS / f"ov_basis_{registry.stem(m)}.pt").exists()
           or (config_rows(x, "ov-neurons-reads") or 0) > sum(
               2 * g.q_heads * g.head_dim for g in geometry.layout(m) if g.gated or g.deltanet)
           for m, x in f.items()):
        rows.append("| `<folder>/ov-basis.pt` | synthetic OV ICA basis | per-head `logcosh` FastICA basis fitted on "
                    "pre-`o_proj` attention outputs `o` for ungated heads, with split-half stability, kurtosis and skew |")
    if fam == "gemma-4":
        for media, (what, unit) in MEDIA_WHAT.items():
            basis = sorted({x["lenses"][media]["basis"] for x in f.values() if "basis" in x.get("lenses", {}).get(media, {})})
            if basis:
                d = media_folder(f)
                folders = (f"`{d}/{media}/r-lens/`, " if media_r(f) else "") + f"`{d}/{media}/s-lens/`"
                rows.append(f"| {folders} | the same, fitted on {what} | read "
                            f"and seeded at the {unit}s' 64 slots; `K[L]` is `[d, k]` with `basis` (`k` = "
                            f"{' or '.join(map(str, basis))}) |")
    return "\n".join(rows)


def reads_table(fam: str) -> str:
    rows = ["| to read | at | R-lens | S-lens |", "|---|---|---|---|",
            "| an MLP neuron's write | layer `L`'s output | `r-lens/lens.pt` | `s-lens/out.pt` |",
            "| an MLP neuron's read direction (gate and up rows) | layer `L`'s MLP input | `r-lens/mid.pt` | `s-lens/mid.pt` |",
            "| what an attention head reads: keys and values | layer `L − 1`'s output | | `s-lens/out.pt` |",
            "| what an attention head reads: a late query (what the position is about to say) | layer `L − 1`'s output | "
            "`r-lens/lens.pt` | |",
            "| what an attention head writes | layer `L`'s MLP input | `r-lens/mid.pt` | `s-lens/mid.pt` |"]
    if fam == "sprout-1.1":
        return "\n".join([
            "| to read | at | R-lens | S-lens |", "|---|---|---|---|",
            "| an MLP neuron's write | layer `L`'s cell accumulator after the MLP | `r-lens/lens.pt` | `s-lens/out.pt` |",
            "| an MLP neuron's read direction (gate and up rows) | layer `L`'s MLP input (`mlp_router` output) | `r-lens/mid.pt` | `s-lens/mid.pt` |",
            "| what a head, OV neuron, K/Q or QK neuron reads | layer `L`'s mixer input (`attn_router` output) | `r-lens/in.pt` | `s-lens/out.pt` (`L − 1`) |",
            "| what a head or OV neuron writes | layer `L`'s cell accumulator after the mixer | `r-lens/attn.pt` | `s-lens/mid.pt` |",
        ])
    if fam in DELTANET:
        rows += ["| an OV neuron's value and gate rows (what its channel carries, when it opens) | layer `L − 1`'s "
                 "output | `r-lens/lens.pt` | `s-lens/out.pt` |",
                 "| an OV neuron's write | layer `L`'s MLP input | `r-lens/mid.pt` | `s-lens/mid.pt` |"]
    if fam == "pythia":
        rows[-1] = "| what an attention head writes | layer `L`'s output (beside the MLP's write) | `r-lens/lens.pt` | `s-lens/out.pt` |"
        rows[3] = ("| an MLP neuron's read direction (its input row) | layer `L`'s input, which is layer `L − 1`'s output | "
                   "`r-lens/mid.pt` | `s-lens/mid.pt` |")
    if fam == "daughter":
        rows[3] = ("| an MLP neuron's read direction (its input row, ungated ReLU) | layer `L`'s MLP input | "
                   "`r-lens/mid.pt` | `s-lens/mid.pt` |")
    return "\n".join(rows)


def rules_text(fam: str) -> str:
    act = ACTIVATION[fam]
    if fam in ("pythia", "daughter"):
        mlp = (f"the MLP's activation `act(g)` is linearized as `(act(g)/g)·dg` ({act}; its MLP is ungated, so the half "
               "rule has no product to act on)")
    else:
        mlp = (f"the MLP's activation `act(g)` is linearized as `(act(g)/g)·dg` ({act}); and `act(g)·up` passes half of "
               f"each factor's change (β = {HALF_RULE_BETA})")
    norms = "LayerNorms hold their `rsqrt` constant and keep their centring" if fam == "pythia" else "decoder-layer RMSNorms hold their `rsqrt` constant"
    extra = {"gemma-4": " Attention, the q/k/v norms and RoPE keep their true derivative.",
             "qwen3": (" Attention, the q/k norms and RoPE keep their true derivative; in sparse layers the router's "
                       "weights over its chosen experts keep their true derivative and read the MLP input norm's true "
                       "derivative."),
             "qwen3.5": (" Softmax attention, its q/k norms and RoPE keep their true derivative, and so do Gated DeltaNet's "
                         "mixing matrix `A` (through q, k, β and the decay), its L2 norms, its per-head output norm, "
                         "gated attention's `o · σ(gate)`, a router's weights over its chosen experts and the shared "
                         "expert's gate. Un-normed mixing and routing controls (gated attention's gate, DeltaNet's `a`/`b` "
                         "and the MoE router and shared gate) read their input norm's true derivative; the SiLU after "
                         "DeltaNet's convolution takes the activation rule, and DeltaNet's `norm(o) · silu(z)` takes "
                         "β_o = 0.5 on `norm(o)` and β_z = 1.0 on `silu(z)`."),
             "olmo-hybrid": (" Softmax attention (which has no RoPE) and its q/k norms keep their true derivative, and so do "
                             "Gated DeltaNet's mixing matrix `A` (through q, k, β and the decay), its L2 norms and its "
                             "per-head output norm, with `a`/`b` reading the input norm's true derivative. The SiLU after "
                             "its convolution takes the activation rule, and `norm(o) · silu(z)` takes β_o = 0.5 on "
                             "`norm(o)` and β_z = 1.0 on `silu(z)`."),
             "olmicro": (" Softmax attention (which has no RoPE), its per-head q/k norms and its output gate `o · σ(gate)` "
                         "keep their true derivative, and so do Gated DeltaNet's mixing matrix `A` (through q, k, β and "
                         "the decay), its L2 norms and its per-head output norm; un-normed controls (gated attention's "
                         "gate and DeltaNet's `a`/`b`) read the input norm's true derivative. The SiLU after DeltaNet's "
                         "convolution takes the activation rule, and DeltaNet's `norm(o) · silu(z)` takes β_o = 0.5 on "
                         "`norm(o)` and β_z = 1.0 on `silu(z)`."),
             "pythia": " Attention and RoPE keep their true derivative, with queries and keys reading the input norm's true derivative.",
             "daughter": " Attention (with shifted half-keys, fixed causal positional biases, no RoPE and no q/k norms) keeps its true derivative, with queries and keys reading the input norm's true derivative.",
             "sprout-1.1": (" Block Attention Residual (BAR) routers keep their true derivative (key RMSNorm and softmax). "
                            "NoPE Token-Gated Attention (`SiLU` on Q and K, per-head `q_norm`, weightless `k_norm`, sigmoid output gate, "
                            "and per-head bilinear `B_h` in bTGA) applies the activation rule to Q/K SiLU and keeps the true derivative "
                            "on norms, `B_h`, attention and `o · σ(gate)`. Gated DeltaNet (sigmoid output gate, and per-head bilinear `B_h` "
                            "in bGDN) applies the activation rule to post-conv SiLU and keeps the true derivative on L2 norms, `B_h`, "
                            "the delta recurrence, `o_norm` and `o_norm(o) · σ(g)`. Un-normed controls (`attn_gate`, `a`, `b`, `g_proj`) "
                            "read their input norm's true derivative.")}.get(fam, " Attention, the q/k norms and RoPE keep their true derivative.")
    return (f"- **The rules:** {norms}; {mlp}.{extra} Under the rules each layer is a fixed linear map per document, and the "
            "R-lens's backward map is exactly the transpose of the S-lens's forward one.")


def read_r_text(fam: str) -> str:
    final = {"pythia": "the final LayerNorm and its weight", "olmo-3": "the final RMSNorm and its weight"}.get(fam, "the final RMSNorm and its weight")
    cap = " (for Gemma 4, the logits then pass its softcap, `30 · tanh(x / 30)`)" if fam == "gemma-4" else ""
    if fam == "sprout-1.1":
        return (f"- **R-lens read** of a vector `h` at layer `L`: `softmax(W_U · norm(J_L h))`, with `norm` {final}: "
                "the model's own readout applied at the `readout_router`'s output (which reads every BAR cell, including "
                "the last layer's).")
    if fam == "daughter":
        return (f"- **R-lens read** of a vector `h` at layer `L`: `softmax(W_U · norm(J_L h))`, with `norm` {final}: "
                "the model's own readout, applied at the final layer's output (`n − 1`), where Daughter's R-lens ends "
                "(all `n` layers; `J_{n − 1}` is the identity).")
    return (f"- **R-lens read** of a vector `h` at layer `L`: `softmax(W_U · norm(J_L h))`, with `norm` {final}{cap}: the "
            "model's own readout, applied at the penultimate layer's output, where the R-lens ends; from there on the read "
            "is the logit lens. Through the whole model the lens would be this one followed by the last block's averaged map, "
            "which leans reads toward Chinese tokens and noise (§30). This is the "
            "[R-lens](https://www.lesswrong.com/posts/nv8oedrnLXKRzNEL9/r-lens-making-j-lens-more-faithful-on-early-layers) "
            "with the penultimate layer's output as its target.")


def read_s_text(fam: str) -> str:
    emb = " (for Gemma 4, `W_E` times √d, as embeddings enter its residual)" if fam == "gemma-4" else ""
    media = (" For images and sound, `c · K_L` is a covector on the embedder's output, which the embedder maps back to "
             "pixels (48 × 48 × 3 per patch) or samples (640 per 40 ms frame).") if fam == "gemma-4" else ""
    return (f"- **S-lens read** of a direction `c` at layer `L`: token `v` scores `c · K_L (W_E[v] − mean(W_E))`{emb}. "
            "Taking the Jacobian back to the input embeddings is Theia Vogel's K-lens "
            "([@voooooogel](https://x.com/voooooogel/status/2084858861551526002), unpublished); the S-lens is it under RelP's "
            f"rules.{media}")


def particulars_lens(fam: str, f: dict) -> str:
    """The lens card's section on what is particular to the family."""
    if fam == "qwen3":
        tied = [name(m) for m in f if registry.text_config(m).tie_word_embeddings]
        sparse = [m for m in f if "experts" in f[m]]
        out = ["## Sizes and lineages", "",
               "Qwen3-4B and Qwen3-0.6B are width-pruned from Qwen3-8B and Qwen3-1.7B (§20): three lineages rather than "
               "five sizes, the pruned model's heads its parent's one for one."]
        if tied:
            out.append(f"{listing(tied)} {'ties its' if len(tied) == 1 else 'tie their'} embeddings: `W_U` and `W_E` are one matrix.")
        for m in sparse:
            x = f[m]
            out.append(f"{name(m)} routes each token through experts: {x['experts']} a layer of {x['expert_width']:,} neurons "
                       "each, under the router's weights, which the rules leave their true derivative.")
        return "\n".join(out) + "\n"
    if fam == "qwen3.5":
        return """## Gated DeltaNet and gated attention

Qwen3.5 interleaves three Gated DeltaNet layers with one gated softmax-attention layer. A DeltaNet layer is read as
attention: per value head its output is `o = A v`, with `A` the delta rule's mixing matrix (through the queries, keys,
the write strength β and the decay), a matrix that does not depend on `v`, so the lens maps push tangents through it as
through softmax attention's pattern. Its value heads are the catalog's heads. Its text lenses are fitted on the same
text documents as every family's: a DeltaNet model's lenses move less with the documents' length than a softmax
model's do (§33).

Both mixers gate their output elementwise (gated attention by `σ(gate)`, DeltaNet by its output norm and `silu(z)`), and
a gate makes each output channel a unit with an MLP neuron's symmetry (§31): the catalog's OV neurons. Their value
and gate rows read at the attention's input, their writes at the MLP input (Files, below). Qwen3.5-0.8B is pruned
from Qwen3.5-2B, and Qwen3.5-4B from Qwen3.5-9B (§20).
"""
    if fam == "gemma-4":
        return """## Gemma 4's particulars

- **The softcap.** Its logits pass `30 · tanh(x / 30)`, which the R-lens's probabilities include.
- **The embeddings** enter the residual times √d; the S-lens reads `W_E` at that scale.
- **The first token.** Every document starts with `<bos>`, an attention sink; the lenses are seeded from position
  """ + str(SKIP_FIRST) + """ on, so they never see it.
- **Its layers:** sliding-window layers with 8 key-value heads of 256 and, every sixth layer, a global one with a key-value
  head of 512 whose keys are also its values. An MLP neuron's write passes a post-feedforward norm and the layer's scalar.
- **Images and sound.** Gemma 4 has no vision or audio encoder network: an image is 64 slots of 48 × 48-pixel patches,
  a sound 64 slots of 40 ms at 16 kHz, each entering the residual through a few norms and one linear map. So its """ + (
            "lenses\n  are" if media_r(f) else "S-lens\n  is") + """ also fitted on images and sounds (the `image/` and `audio/` files), seeded at those slots.""" + (
            media_whose(f, "lenses") + "\n")
    if fam == "pythia":
        return """## Pythia's block

- **Attention and the MLP side by side** on the layer's input, `h + attn(ln₁(h)) + mlp(ln₂(h))`: its MLP input is the
  layer's input, so `mid[L]` reads the point `out[L − 1]` reads (the R-lens's `mid[0]` reads the embeddings), and a
  head's write, which lands on the layer's output beside the MLP's, is read with `r-lens/lens.pt` and `s-lens/out.pt`.
- **LayerNorm.** The rules hold its rsqrt as for an RMSNorm, keeping the centring: centre a read row or a write
  (subtract its mean) before reading it, and centre `J_L h` before the final norm.
- **An ungated MLP,** `W_out GELU(W_in x + b_in) + b_out`: one pole a neuron, read through its input row.
- Fitted in fp16, the dtype it was trained in.
"""
    if fam == "olmo-3":
        return """## OLMo 3's norms and post-training ladder

- **Post-norm.** OLMo 3 norms only its sublayers' outputs, `h + norm(attn(h))`, so its MLP and heads read the residual
  itself: with no input norm's weight, a read row becomes a vector in the residual's metric with `γ` = 1.
- **The ladder.** The base model and the checkpoints of its two post-training lines, Instruct (SFT, DPO, the released
  model) and Think (SFT, DPO, the released model), each with lenses of its own, so a read can be followed through
  post-training.
"""
    if fam == "olmo-hybrid":
        return """## Gated DeltaNet and softmax attention

Olmo Hybrid 7B interleaves three Gated DeltaNet layers with one softmax-attention layer (24 and 8 of its 32 layers). A
DeltaNet layer is read as attention: per value head its output is `o = A v`, with `A` the delta rule's mixing matrix
(through the queries, keys, the write strength β, up to 2 here, and the decay), a matrix that does not depend on `v`, so
the lens maps push tangents through it as through softmax attention's pattern. Its keys are 96 wide and its values 192;
its value heads are the catalog's heads.

- **Two layouts.** Its DeltaNet layers norm their sublayers' inputs, as Qwen3.5's do; its attention layers norm their
  outputs, as OLMo 3's do, so there the MLP and the heads read the residual itself.
- **No positional encoding** in its attention layers: order reaches them through the DeltaNet layers.
- **OV neurons.** DeltaNet gates its output elementwise (`norm(o) · silu(z)`), which makes each output channel a
  unit with an MLP neuron's symmetry (§31): the catalog's OV neurons, read at the attention's input and written at the
  MLP input (Files, below). Its attention layers are ungated and receive synthetic per-head ICA OV bases (`ov-basis.pt`).
- **The checkpoints.** The base model and three post-trained checkpoints (Instruct SFT and DPO, Think SFT), each with
  lenses of its own.
"""
    if fam == "olmicro":
        return """## Olmicro's block

Olmicro (275M to 2.7B parameters) interleaves four Gated DeltaNet layers, Olmo Hybrid's, with one softmax-attention
layer. A DeltaNet layer is read as attention: per value head its output is `o = A v`, with `A` the delta rule's mixing
matrix (through the queries, keys, the write strength β and the decay), a matrix that does not depend on `v`, so the
lens maps push tangents through it as through softmax attention's pattern. Its value heads are the catalog's heads.

- **Peri-norm:** each sublayer is normed on its input and on its output.
- **An embedding norm:** the residual starts at `embed_norm(E · embed_scale)`, so both lenses start at the norm's output
  and the S-lens reads the embeddings through it.
- **Gated attention with no positional encoding:** the attention's output gate `σ(W_g x)` has its own projection, and
  its q/k norms run per head.
- **OV neurons** in both mixers (DeltaNet's `norm(o) · silu(z)`, attention's `o · σ(gate)`; §31), the DeltaNet
  layers' twice as many as the attention layers'.
- **Base models only,** with no BOS token; AI2's training checkpoints are not fitted here.
"""
    if fam == "sprout-1.1":
        return """## Built for interpretability: BAR, bTGA and bGDN

Sprout 1.1 is an **interpretable-by-design** suite of 16-layer Block Attention Residual (BAR) hybrids (cell size 4,
12 Gated DeltaNet layers interleaved 3:1 with 4 NoPE Token-Gated Attention layers, trained with `QK-SiLU` and sigmoid
output gates) across the `pico` (`d = 768`, 266M), `nano` (`d = 1152`, 538M), and `micro` (`d = 1536`, 903M) widths.
Unlike standard transformers whose attention channels are rotationally arbitrary (requiring synthetic ICA bases),
Sprout 1.1's output gates, `QK-SiLU`, and bilinear QK give **every mixer channel a natural privileged neuron basis**:

- **`sprout-1.1-btga-bgdn-{pico,nano,micro}`:** per-head bilinear QK (`qᵀ B_h k`) on every layer (both bTGA and bGDN)
  splits the fused QK channels into independent natural **K** and **Q** neurons (`k_neurons`, `q_neurons`) alongside
  natural **OV** neurons (`ov_neurons`) across all 16 layers — every sublayer decomposes natively into neurons.
- **`sprout-1.1-tga-micro` (898M):** natural **OV** neurons and natural fused **QK** neurons (`qk_neurons`) across all
  16 layers (12 Gated DeltaNet + 4 plain Token-Gated Attention, where `QK-SiLU` pairs Q and K channels 1-to-1; the
  purpose of `btga-bgdn`'s bilinear `B_h` is to split them).
- **BAR routing:** each sublayer reads a learned softmax mixture over prior cell summaries and writes into its cell's
  accumulator via learned `attn_gain` / `mlp_gain`; a final `readout_router` produces the residual entering the final
  norm. Accordingly, the R-lens ends at the readout router's output (`n − 1 = 15`, covering all 16 layers) and records
  four sites per layer: `out` (MLP write), `mid` (MLP input), `attn` (mixer write) and `in` (mixer input).
"""
    return ""


def which_lens_text(fam: str, f: dict) -> str:
    out = []
    m, j = pick(fam, "causal_lens", f)
    if j is not None:
        early = "Before the motor band" if plans.plan(m) is not None else "Early in the model"
        out.append(f"- **The R-lens predicts what steering an MLP neuron does** (§3). {steer_text(m, j)} {early} it reads a "
                   "neuron's average push, which is what steering shows, not what one firing does in context (§4).")
    if fam == "qwen3":
        out.append("\n![Lens reads against steering](figures/07_steering.png)\n")
    if fam == "gemma-4":
        out.append("\n![Gemma 4: lens reads against steering](figures/18_gemma_steering.png)\n")
    out.append("- **The S-lens reads the early layers' input side;** past them its raw reads are swamped by hub tokens, and "
               "z-scored across the layer they name concepts. **From the middle, read input directions with "
               "`r-lens/mid.pt`,** as vectors in the residual's metric (above). Which read names a unit's drivers at which "
               "depth is measured on the catalog (its card, \"Which read to use where\"; §7, §8).")
    planned = [m for m in dict.fromkeys(LEAD[fam] + tuple(f)) if m in f and plans.plan(m) is not None]
    if planned:
        out.append(f"  {name(planned[0])}'s reading plan: {plan_text(planned[0])}.")
    if fam == "qwen3":
        out.append("\n![Which reads name the exact drivers](figures/11_drivers.png)\n")
    where = "" if fam in ("qwen3", "gemma-4") else " (measured on Qwen3-8B and Gemma 4 12B)"
    q_lens = "`r-lens/in.pt` at `L`" if fam == "sprout-1.1" else "`r-lens/lens.pt` at `L − 1`"
    out.append(f"- **Attention heads{where}:** read a head's keys and values with the S-lens (at real firings it beats the "
               "R-lens input in every band, for both circuits), and its output with the S-lens early and the R-lens later. "
               f"Late, a head's query reads what its position is about to say: with {q_lens} as the query "
               "against S-lens keys, QK's diagonal finds the heads that look up earlier copies of the coming token, copy "
               "suppressors among them (§10, §15).")
    if fam == "qwen3":
        out.append("\n![Which lens on each side of a head](figures/13_head_lens_sides.png)\n")
    if fam in DELTANET:
        where = "" if fam == "qwen3.5" else " (measured on Qwen3.5-2B)"
        out.append(f"- **OV neurons{where}:** a channel's value row names what drives it from the positions its head attends "
                   "to, through the S-lens most often; the gate's own part names the token early only; the write promotes "
                   "what follows from about two thirds of the depth (§31).")
    if fam == "gemma-4":
        out.append("- **Images and sound:** an MLP neuron's read direction through the image S-lens is what the direction looks "
                   "like in pixels, a projection: on held-out images it moves the neuron's read projection most through L23, "
                   "but raises its activation only at L0-L5. The audio S-lens read is at chance. Optimised from the read by "
                   "gradient ascent through the model, a patch or a frame raises its neuron through L23 (§16).\n\n"
                   "![What the image and sound reads are good for](figures/20_media_reads.png)\n")
    return "\n".join(out)


def fit_dtype_text(fam: str, f: dict) -> str:
    """Human-readable fitting dtype description from the family's recorded ``fit_dtype`` values."""
    norm = {"bf16": "bfloat16", "fp16": "float16", "fp32": "float32"}
    with_text = [x for x in f.values() if x.get("lenses", {}).get("text") or x.get("fit_dtype")]
    recorded = [
        norm.get(dt, dt)
        for x in with_text
        if (dt := x.get("lenses", {}).get("text", {}).get("fit_dtype") or x.get("fit_dtype"))
    ]
    dtypes = set(recorded)
    if not dtypes:
        if fam == "pythia":
            return "fp16 on one H100 with fp32 sums"
        if fam == "daughter":
            return "fp32"
        return "bf16 on one H100 with fp32 sums"
    if len(recorded) < len(with_text):
        dtypes.add({"pythia": "float16", "daughter": "float32"}.get(fam, "bfloat16"))
    if dtypes == {"fp8"}:
        return "stochastic-rounded fp8 (bf16 weights, fp32 primal and sums) on one H100"
    if dtypes == {"float16"}:
        return "fp16 on one H100 with fp32 sums"
    if dtypes == {"float32"}:
        return "fp32"
    if dtypes == {"bfloat16"}:
        return "bf16 on one H100 with fp32 sums"
    if dtypes == {"bfloat16", "fp8"}:
        return "bf16 or stochastic-rounded fp8 (bf16 weights, fp32 sums) on one H100"
    labels = {"bfloat16": "bf16", "float16": "fp16", "float32": "fp32",
              "fp8": "stochastic-rounded fp8 (bf16 weights, fp32 primal)"}
    parts = [labels.get(dt, dt) for dt in ("bfloat16", "float16", "float32", "fp8") if dt in dtypes]
    parts += sorted(dt for dt in dtypes if dt not in labels)
    return f"{' or '.join(parts)} on one H100 with fp32 sums"


def lens_card(fam: str, f: dict, date: str) -> str:
    lrepo, dset = public(fam)
    f = {m: x for m, x in f.items() if x.get("lenses") or x.get("scale")} or f  # the models with lenses so far
    text = [x["lenses"]["text"] for x in f.values() if "corpus" in x.get("lenses", {}).get("text", {})]
    t0 = text[0] if text else {}
    docs = sorted({t[k] for t in text for k in ("R_docs", "S_docs") if k in t})
    t_max = sorted({t["t_max"] for t in text if "t_max" in t})
    seq_lens = sorted({tuple(t["seq_lens"]) for t in text if t.get("seq_lens")})
    t_with_len = [t for t in text if "t_max" in t]
    if seq_lens and all(t.get("seq_lens") for t in t_with_len):
        len_desc = f"stratified {' or '.join('/'.join(map(str, s)) for s in seq_lens)} tokens"
        doc_wt = "Documents weigh by their valid positions."
    elif seq_lens:
        fixed_t = sorted({t["t_max"] for t in t_with_len if not t.get("seq_lens")})
        len_desc = (f"stratified {' or '.join('/'.join(map(str, s)) for s in seq_lens)} tokens "
                    f"(or the first {' or '.join(map(str, fixed_t))} tokens of each)")
        doc_wt = "Stratified fits weigh documents by their valid positions; fixed-length fits weigh documents equally."
    else:
        len_desc = f"the first {' or '.join(map(str, t_max))} tokens of each" if t_max else "stratified 128/256/384-token windows"
        doc_wt = "Documents weigh equally." if t_max else "Documents weigh by their valid positions."
    lead = next((m for m in LEAD[fam] if m in f), next(iter(f)))
    x = f[lead]
    mid = x["layers"] // 2
    size = x["d_model"] ** 2 * 4 * x["layers"] / 1e9
    gemma = fam == "gemma-4"
    media_intro = ("\n\nGemma 4 takes images and sound through linear embedders, so its lenses are also fitted on images "
                   "and on sounds, where the S-lens reads back to pixels or audio samples." if media_r(f) else
                   "\n\nGemma 4 takes images and sound through linear embedders, so its S-lens is also fitted on images and "
                   "on sounds, reading back to pixels or audio samples.") + media_whose(f, "lenses") if gemma else ""
    from neuron_lens.units import kq as kq_neurons
    has_syn_ov = any(
        (FITS / f"ov_basis_{registry.stem(m)}.pt").exists()
        or (config_rows(x, "ov-neurons-reads") or config_rows(x, "ov-neurons-acts") or 0) > sum(
            2 * g.q_heads * g.head_dim for g in geometry.layout(m) if g.gated or g.deltanet)
        for m, x in f.items()
    )
    has_qk = any(qk_neurons.layers(m) for m in f)
    has_nat_kq = any(any(kq_neurons.natural(m, l) for l in kq_neurons.layers(m)) for m in f)
    has_syn_kq = any(
        kq_neurons.fitted_layers(m) and (
            (FITS / f"kq_basis_{registry.stem(m)}.pt").exists()
            or config_rows(x, "k-neurons-reads") or config_rows(x, "k-neurons-acts")
        )
        for m, x in f.items()
    )
    unit_parts = ["MLP neuron"]
    if fam in DELTANET:
        unit_parts.append("OV neuron (gated and synthetic ICA)" if has_syn_ov else "OV neuron")
    elif has_syn_ov:
        unit_parts.append("synthetic OV neuron")
    if has_qk:
        unit_parts.append("QK neuron")
    if has_nat_kq and has_syn_kq:
        unit_parts.append("K/Q neuron (natural and synthetic)")
    elif has_nat_kq:
        unit_parts.append("K and Q neuron")
    elif has_syn_kq:
        unit_parts.append("synthetic K and Q neuron")
    unit_parts.append("attention head")
    units = listing(unit_parts)
    media_fit = ""
    if gemma:
        gi = next((x["lenses"]["image"] for x in f.values() if "image" in x.get("lenses", {})), None)
        ga = next((x["lenses"]["audio"] for x in f.values() if "audio" in x.get("lenses", {})), None)
        if gi and ga:
            ri = f", {gi['R_docs']:,} for the R-lens" if "R_docs" in gi else ""
            ra = f", {ga['R_docs']:,} for the R-lens" if "R_docs" in ga else ""
            media_fit = (f"\n- **Images:** COCO 2014 validation images (the first {gi['S_docs']:,} for the S-lens{ri}), "
                         f"384 × 384, 64 slots of 48 × 48 patches, in a short text prompt. **Sounds:** ESC-50 clips, the "
                         f"middle 2.56 s at 16 kHz, 64 slots of 40 ms ({ga['S_docs']:,} clips for the S-lens{ra}; clips "
                         f"with a digitally silent frame are skipped).")
    chat = ("\n\nAn R-lens for Qwen3-8B fitted on 500 chat conversations shares the top token of a neuron's write read with "
            "this one's for a minority of neurons in the early-middle layers, but reads the same concepts and predicts "
            "steering about as well (§1).\n\n![A chat-fitted lens against the halves of this one](figures/05_chat_lens.png)"
            if fam == "qwen3" else "")
    bar_load = (
        f'\nr_in = torch.load(hf_hub_download("{lrepo}", "{x["dir"]}/r-lens/in.pt"), weights_only=True)\n'
        f'J_in = r_in["J"][{mid}]     # [{x["d_model"]}, {x["d_model"]}]: layer {mid}\'s mixer input (attn_router) -> readout_router\n'
        f'r_attn = torch.load(hf_hub_download("{lrepo}", "{x["dir"]}/r-lens/attn.pt"), weights_only=True)\n'
        f'J_attn = r_attn["J"][{mid}] # [{x["d_model"]}, {x["d_model"]}]: layer {mid}\'s mixer write -> readout_router'
    ) if fam == "sprout-1.1" else ""
    media_load = (f'\nimg = torch.load(hf_hub_download("{lrepo}", "{media_folder(f).replace("<folder>", x["dir"])}/image/s-lens/mid.pt"), weights_only=True)\n'
                  f'K_img = img["K"][8] @ img["basis"]   # image embeddings -> layer 8\'s MLP input') if gemma else ""
    media_lic = (", and the media lenses on [COCO 2014](https://cocodataset.org) images (CC BY 4.0, Flickr terms for the "
                 "images) and [ESC-50](https://github.com/karolpiczak/ESC-50) (CC BY-NC 3.0)") if gemma else ""
    corpus = t0.get("corpus", "HuggingFaceFW/dclm_100BT-shuffled")
    lic_fit = (
        "fitted on poems generated by [`Sauers/daughter-eim1`](https://huggingface.co/Sauers/daughter-eim1)"
        if fam == "daughter" else
        f"fitted on [`{corpus}`](https://huggingface.co/datasets/{corpus}) (CC BY 4.0){media_lic}"
    )
    base_models = "\n".join(f"- {m}" for m in dict.fromkeys("stdlogits/sprout-1.1" if registry.is_sprout(m) else m for m in f))
    return f"""---
license: mit
base_model:
{base_models}
tags:
- interpretability
- jacobian-lens
- logit-lens
- relp
- r-lens
- s-lens
---

# R-lens and S-lens for {TITLE[fam]}

Linear lenses that turn a vector inside a model into a ranking over tokens, for {ABOUT[fam]}: {listing(map(model_link, f))},
fitted with one estimator on the same {(' or '.join(f'{n:,}' for n in docs) + ' ') if docs else ''}{'generated Chinese poems' if fam == 'daughter' else 'web documents'}:

- the **R-lens** reads what a residual-stream vector at layer `L` makes the model say, after the later layers have
  acted on it (read with the model's final norm and unembedding `W_U`);
- the **S-lens** reads which inputs put a vector at layer `L` (read with the embeddings `W_E`).{media_intro}

Every {units} of these models read through these lenses is the dataset
{repo_link(dset, True)}. Code, methods and findings (cited here as §N) are on
[GitHub](https://github.com/stdlogits/neuron-lens). The other families' lenses: {other_families(fam, False)}.

![The logit lens, the J-lens and R-lens, and the K-lens and S-lens](figures/02_lenses.png)

## Models

Each model's folder holds the files below. Split-half differences by layer (the reliability, below):

{lens_models_table(f)}
{particulars_lens(fam, f)}
## Files

{lens_files_table(fam, f)}

Each file is a dict of fp32 matrices by layer, `[d, d]` for a model of width `d` and `n` layers ({x['d_model'] ** 2 * 4 / 1e6:,.0f} MB
a layer for {name(lead)}, {size:.1f} GB a file). {'The "MLP input" is the `mlp_router` output entering the MLP.' if fam == 'sprout-1.1' else 'The "MLP input" is the residual after the layer\'s attention, where the MLP reads.'} `lens.pt` follows [`camilablank/workspace-lenses`](https://huggingface.co/camilablank/workspace-lenses)' layout
(`J`, `n_prompts`, `source_layers`, `d_model`, `provenance`); the S-lens files hold `K` and `layers` in its place.
`provenance` records the corpus, the rules and the split-half difference by layer.

**Which file reads what** (the lens rule): {'`r-lens/{lens,mid,in,attn}.pt` read MLP writes, MLP inputs (`mlp_router`), mixer inputs (`attn_router`), and mixer writes respectively; `s-lens/mid.pt` reads MLP inputs (`mlp_router`) and `s-lens/out.pt` reads `L + 1`\'s mixer inputs (`attn_router`) and the final `readout_router`.' if fam == 'sprout-1.1' else '`out` reads MLP outputs and attention inputs, `mid` reads MLP inputs and attention outputs.'}

{reads_table(fam)}

**Vectors, covectors, and canonical Hessian readout.** The R-lens transports a vector (a write), the S-lens pulls back
a covector (a read row, what a unit applies to the residual). Raw Jacobians and streaming within-document U-statistic
Hessians `(Σ_out, Σ_in)` (`r-lens/hess.pt`, `s-lens/hess.pt`) power a zero-tuning canonical readout law:
- **Natural-handed reads** (`R-out`, `R-residual`, `S-in`): two-sided `trace_floor` conditioning (`sides="both"`,
  `power=0.5`) using `(Σ_out, Σ_in)`.
- **Cross-handed reads** (`R-in`, `S-out`, `S-residual`): the raw basis carries a unit per coordinate (Gemma 4's
  coordinate scales span 80-1,600×, Qwen3-8B's 3-6×), so a covector fed to the R-lens as it is lands on the few
  coordinates where the residual barely moves (§29). A read row `c` through the raw R-lens `J` uses `read_metric`
  `v = L (Lᵀ Q L + ν̄_R I)^−½ Lᵀ c`, with `S = L Lᵀ = D_|γ|⁻¹ (D_|γ| Σ D_|γ|)^½ D_|γ|⁻¹` from `cov.pt` (`Σ` the
  residual's full covariance where the norm with weight `γ` reads it), `Q = Jᵀ W̄ᵀ W̄ J` the lens's readout Gram (`W̄`
  the kept tokens' centred unembedding rows times the final norm's weight), and Hessian trace noise floor `ν̄_R` from
  `Σ_in` in `r-lens/hess.pt`. A vector set against the raw S-lens's token footprints uses the embedding-Gram polar
  whitener `(K Γ_E Kᵀ + ν̄_S I)^−½` with `Γ_E = Ēᵀ Ē` and Hessian trace noise floor `ν̄_S` from `Σ_out` in
  `s-lens/hess.pt` (§29). Cosines between a write and a read row, and the catalog's edges, use `S` alone (`v = S c`).

## Definition

Both average a Jacobian of the residual stream over the corpus, summed over positions as in the
[J-lens](https://transformer-circuits.pub/2026/workspace/), but under
[RelP](https://arxiv.org/abs/2508.21258)'s propagation rules instead of the true gradient:

```
{'J_L = mean_t Σ_{t\' ≥ t} ∂h_readout(t\') / ∂h_L(t)     R-lens, reverse mode, to the readout router\'s output' if fam == 'sprout-1.1' else 'J_L = mean_t Σ_{t\' ≥ t} ∂h_{n−1}(t\') / ∂h_L(t)     R-lens, reverse mode, to the final layer\'s output' if fam == 'daughter' else 'J_L = mean_t Σ_{t\' ≥ t} ∂h_{n−2}(t\') / ∂h_L(t)     R-lens, reverse mode, to the penultimate layer\'s output'}
K_L = mean_t Σ_{{s ≤ t}}  ∂h_L(t) / ∂e(s)              S-lens, forward mode
```

{read_r_text(fam)}
{read_s_text(fam)}
- **Layer-contrastive reads** z-score each token's score across many vectors of one layer (all its neurons, say), which
  removes the hub tokens that top most raw reads.
{rules_text(fam)}

## Fitting

- **Text:** {'1,000 128-character Chinese poems generated by [`Sauers/daughter-eim1`](https://huggingface.co/Sauers/daughter-eim1) (`data/corpus/daughter.jsonl`, reproducible seeds)' if fam == 'daughter' else f"the first {' or '.join(f'{n:,}' for n in docs) or '512'} rows of [`{corpus}`](https://huggingface.co/datasets/{corpus}) (revision `{t0.get('revision', '–')}`), {len_desc}."}{media_fit}
- Seeds at every position from {SKIP_FIRST} to `T − 2`{' (for media, at the slots)' if gemma else ''}: the attention-sink positions and the
  last are left out. {doc_wt}
- {fit_dtype_text(fam, f)}, by hand-written layer maps tested
  against autograd Jacobians under the same rules.

## Reliability

The documents alternate between two halves; the models table gives `‖mean_even − mean_odd‖ / ‖mean‖` by layer. This
is stability within the corpus, not independence from it.{chat}

## Which lens to use where

Measured on the models' neurons and heads ({SECTIONS.get(fam, '§3, §7, §8, §10, §29')}):

{which_lens_text(fam, f)}

## Loading

```python
import torch
from huggingface_hub import hf_hub_download

r = torch.load(hf_hub_download("{lrepo}", "{x['dir']}/r-lens/lens.pt"), weights_only=True)
J = r["J"][{mid}]           # [{x['d_model']}, {x['d_model']}]: layer {mid}'s output -> {'the readout router\'s output' if fam == 'sprout-1.1' else 'the final layer\'s output' if fam == 'daughter' else 'the penultimate layer\'s output'}{bar_load}
hr = torch.load(hf_hub_download("{lrepo}", "{x['dir']}/r-lens/hess.pt"), weights_only=True)
Sigma_r_out, Sigma_r_in = hr["out"]["out"][{mid}], hr["out"]["in"][{mid}]
s = torch.load(hf_hub_download("{lrepo}", "{x['dir']}/s-lens/mid.pt"), weights_only=True)
K = s["K"][{mid}]           # token embeddings -> layer {mid}'s MLP input
hs = torch.load(hf_hub_download("{lrepo}", "{x['dir']}/s-lens/hess.pt"), weights_only=True)
Sigma_s_out, Sigma_s_in = hs["mid"]["out"][{mid}], hs["mid"]["in"][{mid}]
cov = torch.load(hf_hub_download("{lrepo}", "{x['dir']}/cov.pt"), weights_only=True)
Sigma = cov["mid"][{mid}]  # [d, d]: the residual's covariance at layer {mid}'s MLP input{media_load}
```

## Notes

- A read describes a direction, not an effect. The R-lens read is scale-free (the final norm); S-lens scores scale
  with the direction, so normalize it first. Lens probabilities aren't comparable across layers.
- Positions before {SKIP_FIRST} are never seeded, so reads of the first positions, where the attention sink forms,
  extrapolate.
- Undertrained tokens can dominate early reads. The catalog leaves out tokens seen fewer than 5 times in its corpora,
  and byte-fallback pieces.{chr(10) + '- A media read is one slot pattern summed over the 64 slots, not a map of where in an image it sits.' if gemma else ''}

## License

[MIT](https://opensource.org/licenses/MIT). The lenses are derived from the models above {model_license_note(fam)}
and {lic_fit}. {CREDIT}, {date}.
"""


# ---------------------------------------------------------------- the catalog card

