"""The chain and loom lenses on Qwen3.5: an R-lens read rolled forward by the model's own MTP head, decoded contrastively
(Vogel & Douglas, "The Chain Lens [interim]", LessWrong 2026; lesswrong.com/posts/Nr6fksEqqxNpdz6rk).

Every Qwen3.5 checkpoint ships one multi-token-prediction layer (``mtp.*``, which transformers doesn't load): the next
token's embedding and a final-layer state after the final norm, each normed, concatenated (embedding first), projected
(``fc``), through one full-attention decoder layer and a norm, read by the model's unembedding as the token after next.
Fed its own token and the same state again, it rolls a read forward into phrases.

- ``attach``: where the head attaches. The MTP is trained on the last layer's output; the R-lens of record ends at the
  penultimate layer (findings §30), a whole-model R-lens (``--whole``, default ``R``) at the last. On held-out DCLM and chat
  documents, the head's accuracy on the token after next fed each state: the real final state, the real penultimate
  state, and each layer's state transported by either lens (and by none, the logit lens); beside it, the main
  unembedding's next-token accuracy from the same state. Then chains read from prompts' states, by eye.
- ``read``: chains and looms of sampled poles. A pole's push ``act_top · w`` goes through the lens to its target and
  is added to a base state there; each token is picked by how much more likely the pushed state makes it than the base
  (contrastive decoding), over the kept tokens (``catalog.kept``). Two bases: one mean state (Vogel's), or many real
  states from the activation corpus, the contrast averaged over them; and two scales, the pole's real push or the push
  scaled to the mean state's norm (Vogel's). Each lens × base × scale is an arm. On Qwen3.5-2B the real-state base is
  the one to use (at Vogel's scale one mean state turns two thirds of the continuation tokens Chinese, against 0.38,
  and its phrases rise less under steering; at the real push the two tie); the mean base stays to reproduce that.
- ``steer``: does steering a pole raise its phrases? Each phrase teacher-forced after a neutral context, the pole's
  push added at layer ``L`` wherever a phrase token is read, against the same phrase unsteered; a pole's own phrases
  against other poles' of its layer, read by the same arm.
- ``score``: novelty, repetition, generic tokens, firing prediction and steering, per arm and band.

    NEURON_LENS_MODEL=Qwen/Qwen3.5-2B python scripts/checks/loom.py attach
    NEURON_LENS_MODEL=Qwen/Qwen3.5-2B python scripts/checks/loom.py read
    NEURON_LENS_MODEL=Qwen/Qwen3.5-2B python scripts/checks/loom.py steer
    NEURON_LENS_MODEL=Qwen/Qwen3.5-2B python scripts/checks/loom.py score
"""
import argparse
import copy
import json
import random
import time

import pyarrow.parquet as pq
import torch
from torch import nn

from neuron_lens.models import registry
from neuron_lens.data.catalog import MODEL, documents, kept, neuron_table, tokenizer, vocab
from neuron_lens.data.corpus import act_file, lens_docs
from neuron_lens.estimator.lenses import load_lens
from neuron_lens.paths import DATA, SUMMARY
from neuron_lens.models.weights import _weight_map, tensors

STEM = registry.stem(MODEL)
OUT = DATA / "exploration" / "loom"
LENSES = {"pen": "home", "whole": "R"}  # the penultimate R-lens of record; a whole-model R-lens (Drowse or fit:<stem>)
FIRST = 16  # the lenses' first valid position (transport.SKIP_FIRST)


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


class MTP(nn.Module):
    """Qwen3.5's MTP layer in fp32: ``[norm_e(embed(token)), norm_h(state)] → fc → decoder layer → norm``, returning
    the normed output (read by the model's unembedding). ``state`` is after the model's final norm. Its attention is
    causal over the positions it is given (chain-only attention: a chain sees only itself)."""

    def __init__(self, lm, model_id: str):
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm
        super().__init__()
        cfg = copy.deepcopy(lm.config.get_text_config())
        cfg._attn_implementation = "sdpa"
        L, d = cfg.num_hidden_layers, cfg.hidden_size
        if cfg.layer_types[L - 1] != "full_attention" or getattr(cfg, "mtp_num_hidden_layers", 1) != 1:
            raise ValueError(f"{model_id}: expected one full-attention MTP layer")
        self.layer = Qwen3_5DecoderLayer(cfg, L - 1)
        self.pre_fc_norm_embedding = Qwen3_5RMSNorm(d, cfg.rms_norm_eps)
        self.pre_fc_norm_hidden = Qwen3_5RMSNorm(d, cfg.rms_norm_eps)
        self.norm = Qwen3_5RMSNorm(d, cfg.rms_norm_eps)
        self.fc = nn.Linear(2 * d, d, bias=False)
        names = [n for n in _weight_map(model_id, None) if n.startswith("mtp.")]
        sd = {n.removeprefix("mtp.").replace("layers.0.", "layer."): t.float() for n, t in tensors(model_id, names).items()}
        missing, unexpected = self.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValueError(f"MTP weights: missing {missing}, unexpected {unexpected}")
        # the model's own embedding, unembedding and RoPE, kept outside the module (``.float()`` would cast them)
        self.__dict__["embed"] = lm.get_input_embeddings()
        self.__dict__["rotary"] = arch_stack(lm).rotary_emb

    def forward(self, tokens: torch.Tensor, states: torch.Tensor) -> torch.Tensor:
        """``tokens`` ``[B, T]``, ``states`` ``[B, T, d]`` (after the final norm) → ``[B, T, d]``."""
        e = self.pre_fc_norm_embedding(self.embed(tokens).float())
        h = self.pre_fc_norm_hidden(states.float())
        x = self.fc(torch.cat([e, h], -1))
        B, T = tokens.shape
        pos = torch.arange(T, device=x.device)[None].expand(B, T)
        x = self.layer(x, position_embeddings=self.rotary(x, pos), attention_mask=None)
        return self.norm(x)


def arch_stack(lm):
    from relp.adapters import decoder_stack
    return decoder_stack(lm)


class Reader:
    """The model, its MTP head, final norm and unembedding (fp32), and the kept tokens."""

    def __init__(self, dev: str):
        self.dev = dev
        self.lm, self.stack = registry.load_model(MODEL, dev, eager=False)
        self.mtp = MTP(self.lm, MODEL).to(dev).eval().requires_grad_(False)
        self.norm = copy.deepcopy(self.stack.norm).float().to(dev)
        self.W_U = self.lm.get_output_embeddings().weight.float().to(dev)  # [V, d]
        self.L = len(self.stack.layers)
        self.kept = kept(MODEL).to(dev)
        self.mask = torch.full((self.W_U.shape[0],), float("-inf"), device=dev)
        self.mask[self.kept] = 0
        self.tok = tokenizer(MODEL)
        self.vocab = vocab(MODEL)

    @torch.no_grad()
    def residuals(self, ids: torch.Tensor) -> torch.Tensor:
        """``[L, B, T, d]``: each layer's output (the residual after it, before the final norm), fp32 on the CPU."""
        outs = []
        hooks = [blk.register_forward_hook(lambda m, a, o: outs.append((o[0] if isinstance(o, tuple) else o).float().cpu()))
                 for blk in self.stack.layers]
        try:
            self.lm(input_ids=ids.to(self.dev))
        finally:
            for h in hooks:
                h.remove()
        return torch.stack(outs)

    def logprobs(self, normed: torch.Tensor) -> torch.Tensor:
        """Log-softmax of the unembedding over the whole vocabulary, ``[..., V]``."""
        return torch.log_softmax(normed.float() @ self.W_U.T, -1)

    def tokens(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids)


def lens_maps(names=("pen", "whole"), whole: str | None = None) -> dict:
    """``{name: {layer: J}}``: each R-lens from a layer's output to its target, fp32 on the CPU."""
    specs = {**LENSES, **({"whole": whole} if whole else {})}
    return {k: {l: J.float() for l, J in load_lens(specs[k], MODEL).items()} for k in names}


def held_out_docs(tok, n: int, seq_len: int = 128) -> dict:
    """``{slice: [n, seq_len]}``: full-length documents of the activation corpus's DCLM and chat slices, from line
    2000 on (past what any catalog sample or steering check takes)."""
    out = {}
    for name in ("dclm", "chat"):
        rows = lens_docs(act_file(name, MODEL), tok, 2000 + 4 * n, seq_len, seq_len, full=True)[2000:2000 + n]
        out[name] = torch.tensor(rows)
    return out


# ---------------------------------------------------------------- attach

@torch.no_grad()
def attach(args) -> None:
    dev = device()
    r = Reader(dev)
    maps = lens_maps(whole=args.whole)
    L = r.L
    layers = sorted(set(args.layers) | {L - 2})
    docs = held_out_docs(r.tok, args.docs)
    res = {}
    t0 = time.time()
    for name, ids in docs.items():
        acc = {}
        for b in range(0, len(ids), args.batch):
            x = ids[b:b + args.batch]
            H = r.residuals(x)  # [L, B, T, d]
            mean = H[L - 1][:, FIRST:].mean((0, 1)).to(dev)  # the token-only baseline: the true next token, a mean state
            states = {"final": r.norm(H[L - 1].to(dev)), "final_raw": H[L - 1].to(dev),
                      "mean": r.norm(mean.expand_as(H[L - 1]).to(dev))}
            for l in layers:
                h = H[l].to(dev)
                states[f"logit@{l}"] = r.norm(h)
                for k, m in maps.items():
                    if l in m:
                        states[f"{k}@{l}"] = r.norm(h @ m[l].to(dev).T)
            xd = x.to(dev)
            T = xd.shape[1]
            t_idx = torch.arange(FIRST, T - 2, device=dev)
            for key, S in states.items():
                lp = r.logprobs(S[:, t_idx])  # next token from the state itself
                nxt = xd[:, t_idx + 1]
                main_top1 = (lp.argmax(-1) == nxt).float()
                main_nll = -lp.gather(-1, nxt[..., None])[..., 0]
                del lp
                # MTP, causal over the document (as trained): position t gets token t+1 and state t
                out = r.mtp(xd[:, 1:T], S[:, :T - 1])  # predicts token t+2 at position t
                lp2 = r.logprobs(out[:, t_idx])
                nn2 = xd[:, t_idx + 2]
                c_top1 = (lp2.argmax(-1) == nn2).float()
                c_nll = -lp2.gather(-1, nn2[..., None])[..., 0]
                del lp2
                # MTP attending only to its own position (a chain's first step)
                B = xd.shape[0]
                o1 = r.mtp(xd[:, t_idx + 1].reshape(-1, 1), S[:, t_idx].reshape(-1, 1, S.shape[-1]))
                lp1 = r.logprobs(o1[:, 0]).reshape(B, len(t_idx), -1)
                s_top1 = (lp1.argmax(-1) == nn2).float()
                s_nll = -lp1.gather(-1, nn2[..., None])[..., 0]
                del lp1
                a = acc.setdefault(key, {k: [] for k in ("main_top1", "main_nll", "mtp_top1", "mtp_nll",
                                                          "self_top1", "self_nll")})
                for k, v in zip(a, (main_top1, main_nll, c_top1, c_nll, s_top1, s_nll)):
                    a[k].append(v.flatten().cpu())
            print(f"{name}: {b + len(x)}/{len(ids)} documents, {time.time() - t0:.0f}s", flush=True)
        res[name] = {k: {m: torch.cat(v).mean().item() for m, v in a.items()} for k, a in acc.items()}
    keys = ["final", "final_raw", "mean"] + [f"{k}@{l}" for l in layers for k in ("logit", "pen", "whole")]
    lines = [f"MTP attachment, {MODEL}: held-out documents ({args.docs} DCLM, {args.docs} chat; 128 tokens, positions "
             f"{FIRST}..125). main: the unembedding's next token from the state; mtp: the head's token after next "
             f"(given the true next token), causal over the document; self: attending only to its own position.",
             f"{'state':<14}" + "".join(f"{s + ' ' + m:>14}" for s in docs for m in ("main", "mtp", "self", "mtp nll"))]
    for k in keys:
        if k in res["dclm"]:
            lines.append(f"{k:<14}" + "".join(
                f"{res[s][k]['main_top1']:>14.3f}{res[s][k]['mtp_top1']:>14.3f}{res[s][k]['self_top1']:>14.3f}"
                f"{res[s][k]['mtp_nll']:>14.2f}" for s in docs))
    print("\n".join(lines))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"attach_{STEM}.log").write_text("\n".join(lines) + "\n")
    (OUT / f"attach_{STEM}.json").write_text(json.dumps({"model": MODEL, "docs": args.docs, "layers": layers,
                                                         "results": res}, indent=1))


# ---------------------------------------------------------------- chains and looms

@torch.no_grad()
def seed_contrast(r: Reader, X: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """``[V]``: over the states ``X``, ``B`` ``[N, d]`` (before the final norm, at the lens's target), the mean of
    ``log p(token | X_i) − log p(token | B_i)`` from the unembedding; −inf off the kept tokens."""
    return (r.logprobs(r.norm(X)) - r.logprobs(r.norm(B))).mean(0) + r.mask


@torch.no_grad()
def mtp_contrast(r: Reader, prefixes: torch.Tensor, X: torch.Tensor, B: torch.Tensor, chunk: int = 8) -> torch.Tensor:
    """``[P, V]``: the same contrast for the token after each prefix ``[P, T]``, the MTP fed the prefix's tokens with
    the state again at every position (reinjection), attending only to the prefix."""
    S = torch.cat([r.norm(X), r.norm(B)])  # [2N, d]
    N2, d = S.shape
    P, T = prefixes.shape
    out = []
    for s in range(0, P, chunk):
        p = prefixes[s:s + chunk]
        q = len(p)
        toks = p[:, None].expand(q, N2, T).reshape(-1, T)
        st = S[None, :, None].expand(q, N2, T, d).reshape(-1, T, d)
        lp = r.logprobs(r.mtp(toks, st)[:, -1]).view(q, 2, N2 // 2, -1)
        out.append((lp[:, 0] - lp[:, 1]).mean(1))
    return torch.cat(out) + r.mask


@torch.no_grad()
def chain_read(r: Reader, X, B, k: int = 8, steps: int = 5) -> tuple[list, list]:
    """``k`` chains: the top tokens of ``seed_contrast``, each extended ``steps`` times by ``mtp_contrast``'s best."""
    sv, seeds = seed_contrast(r, X, B).topk(k)
    pref, vals = seeds[:, None], [sv]
    for _ in range(steps):
        v, nxt = mtp_contrast(r, pref, X, B).max(-1)
        pref, vals = torch.cat([pref, nxt[:, None]], 1), vals + [v]
    return pref.tolist(), torch.stack(vals, 1).tolist()


@torch.no_grad()
def loom_read(r: Reader, X, B, k: int = 6, depth: int = 3, width: int = 3, margin: float = 1.0,
              cap: int = 48) -> list:
    """A tree per seed (``k`` seeds as ``chain_read``'s): each node's children are its best ``width`` tokens by
    contrast within ``margin`` nats of its best child, ``depth`` levels below the seed, at most ``cap`` nodes a level
    (the best by summed contrast). Nodes are ``[token, contrast, children]``."""
    sv, seeds = seed_contrast(r, X, B).topk(k)
    roots = [[t, v, []] for t, v in zip(seeds.tolist(), sv.tolist())]
    level = [([t], v, node) for (t, v, _), node in zip(roots, roots)]
    for _ in range(depth):
        c = mtp_contrast(r, torch.tensor([p for p, _, _ in level], device=r.dev), X, B)
        tv, ti = c.topk(width, -1)
        nxt = []
        for (path, score, node), vs, ts in zip(level, tv.tolist(), ti.tolist()):
            for v, t in zip(vs, ts):
                if v >= vs[0] - margin:
                    child = [t, v, []]
                    node[2].append(child)
                    nxt.append((path + [t], score + v, child))
        level = sorted(nxt, key=lambda x: -x[1])[:cap]
        keep = {id(n) for _, _, n in level}
        for _, _, n in nxt:  # prune children dropped by the cap from their parents
            if id(n) not in keep:
                n.append("cut")
        if not level:
            break
    def clean(node):
        return [node[0], round(node[1], 3), [clean(c) for c in node[2] if len(c) == 3]]
    return [clean(n) for n in roots]


# ---------------------------------------------------------------- corpus states

@torch.no_grad()
def corpus_states(r: Reader, n_docs: int, n_real: int, seq: int = 96, seed: int = 0) -> dict:
    """From ``n_docs`` random activation documents (cut to ``seq`` tokens), each layer's mean residual over positions
    ``FIRST..seq`` (``mean`` ``[L, d]``) and ``n_real`` real residuals, one position from each of ``n_real`` documents
    (``real`` ``[L, n_real, d]``), with where they came from."""
    docs = documents(MODEL)
    rng = random.Random(seed)
    pick = rng.sample([i for i, d in enumerate(docs) if len(d) >= seq], n_docs)
    total, n, real, where = 0, 0, [], []
    for b in range(0, n_docs, 8):
        ids = torch.stack([docs[i][:seq] for i in pick[b:b + 8]]).long()
        H = r.residuals(ids)[:, :, FIRST:]  # [L, b, T', d]
        total, n = total + H.sum((1, 2)), n + H.shape[1] * H.shape[2]
        for j in range(H.shape[1]):
            if len(real) < n_real:
                p = rng.randrange(H.shape[2])
                real.append(H[:, j, p])
                where.append((pick[b + j], FIRST + p))
    return {"mean": total / n, "real": torch.stack(real, 1), "where": where, "n_positions": n}


def bases(cs: dict, target: int, dev: str) -> dict:
    """The two bases at a lens's target layer: one mean state ``[1, d]``, or the real states ``[N, d]``."""
    return {"mean": cs["mean"][target][None].to(dev), "real": cs["real"][target].to(dev)}


# ---------------------------------------------------------------- states

PROMPTS = [
    "(271 - 322) * 14 =",
    "Pride and Prejudice was first published in the year",
    "The Eiffel Tower is in the capital city of",
    "The first person to walk on the Moon was",
    "Roses are red, violets are blue, sugar is sweet, and",
    "The chemical symbol for gold is",
    "To be or not to be, that is the",
    "def fibonacci(n):\n    if n <",
]


@torch.no_grad()
def states(args) -> None:
    """Chains read from prompts' last states, by eye: each layer's state through each lens, and the real final state,
    against the mean state there or against real states."""
    dev = device()
    r = Reader(dev)
    maps = lens_maps(whole=args.whole)
    cs = corpus_states(r, args.docs, args.real)
    L = r.L
    out, lines = [], []
    for prompt in PROMPTS:
        ids = torch.tensor([r.tok(prompt)["input_ids"]])
        H = r.residuals(ids)[:, 0, -1]  # [L, d]
        lines.append(f"\n=== {prompt!r}")
        reads = [("final", L - 1, None)] + [(k, l, maps[k][l]) for l in args.layers for k in ("pen", "whole")]
        for name, l, J in reads:
            t = (lambda x: x) if J is None else (lambda x, J=J: x @ J.T)
            X = t(H[l][None]).to(dev)
            for base in args.bases:
                B = t(cs["mean"][l][None] if base == "mean" else cs["real"][l]).to(dev)
                chains, vals = chain_read(r, X.expand(len(B), -1), B, k=args.k, steps=args.steps)
                out.append({"prompt": prompt, "read": name, "layer": l, "base": base, "chains": chains, "vals": vals})
                lines.append(f"{name}@{l} vs {base}: " + " | ".join(r.tokens(c) for c in chains))
            print(lines[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"states_{STEM}.txt").write_text("\n".join(lines) + "\n")
    (OUT / f"states_{STEM}.json").write_text(json.dumps(out))


# ---------------------------------------------------------------- poles

def sample_poles(layers: list[int], per_layer: int, seed: int = 0) -> list[tuple[int, int, int]]:
    """``per_layer`` random poles a layer among those that fire (``rate`` > 0): ``(layer, neuron, pole)``."""
    rng = random.Random(seed)
    out = []
    for l in layers:
        t = pq.read_table(neuron_table("acts", l, MODEL), columns=["unit", "pole", "act_top", "rate"]).to_pylist()
        live = [(l, x["unit"], x["pole"]) for x in t if x["rate"] > 0 and x["act_top"] > 0]
        out += sorted(rng.sample(live, per_layer))
    return out


def acts_rows(poles) -> dict:
    """The ``acts`` rows of ``poles``, keyed by pole."""
    out = {}
    for l in sorted({p[0] for p in poles}):
        t = pq.read_table(neuron_table("acts", l, MODEL)).to_pylist()
        idx = {(x["layer"], x["unit"], x["pole"]): x for x in t}
        out |= {p: idx[p] for p in poles if p[0] == l}
    return out


@torch.no_grad()
def read(args) -> None:
    from neuron_lens.units.mlp import directions
    dev = device()
    r = Reader(dev)
    maps = lens_maps(whole=args.whole)
    L = r.L
    cs = corpus_states(r, args.docs, args.real)
    poles = sample_poles(args.layers, args.per_layer)
    rng = random.Random(1)
    page = set(p for l in args.layers for p in rng.sample([q for q in poles if q[0] == l], args.page_per_layer))
    acts = acts_rows(poles)
    targets = {"pen": L - 2, "whole": L - 1}
    arms = [(k, b, sc) for k in ("pen", "whole") for b in ("mean", "real") for sc in ("push", "norm")]
    base = {k: bases(cs, targets[k], dev) for k in targets}
    mean_norm = {k: cs["mean"][targets[k]].norm().item() for k in targets}
    res = {"model": MODEL, "poles": [list(p) for p in poles], "page": sorted(list(p) for p in page),
           "where": cs["where"], "n_positions": cs["n_positions"], "mean_norm": mean_norm,
           "arms": {"-".join(a): {} for a in arms}, "push_norm": {}, "settings": vars(args)}
    t0 = time.time()
    writes = {}
    for i, p in enumerate(poles):
        l, n, s = p
        if l not in writes:
            writes = {l: directions(MODEL, l)["write"]}
        u = (acts[p]["act_top"] * s * writes[l][:, n]).float()
        for k, b, sc in arms:
            v = (maps[k][l] @ u).to(dev)
            res["push_norm"].setdefault(k, {})[f"{l}/{n}/{s}"] = v.norm().item()
            if sc == "norm":  # Vogel's scale: the write at the mean state's norm
                v = v * (mean_norm[k] / v.norm())
            B = base[k][b]
            X = B + v
            chains, vals = chain_read(r, X, B, k=args.k, steps=args.steps)
            rec = {"chains": chains, "vals": vals}
            if p in page:
                rec["loom"] = loom_read(r, X, B)
            res["arms"][f"{k}-{b}-{sc}"][f"{l}/{n}/{s}"] = rec
        if i % 8 == 7:
            print(f"{i + 1}/{len(poles)} poles, {time.time() - t0:.0f}s", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"reads_{STEM}.json").write_text(json.dumps(res))
    print(f"saved {OUT / f'reads_{STEM}.json'}")


# ---------------------------------------------------------------- steering

@torch.no_grad()
def steer(args) -> None:
    """Phrases teacher-forced after neutral contexts (the first ``FIRST`` tokens of the first DCLM activation documents),
    each pole's push (``act_top · w`` times each dose) added to layer ``L``'s output from the context's last position on,
    so every phrase token is read from a pushed position; the change in each phrase token's log-prob against the same
    sequence unsteered, averaged over the contexts. Scored phrases: the
    pole's own chains in every arm, and the chains of ``--others`` other sampled poles of its layer."""
    from neuron_lens.units.mlp import directions
    dev = device()
    lm, stack = registry.load_model(MODEL, dev, eager=False)
    tok = tokenizer(MODEL)
    res = json.loads((OUT / f"reads_{STEM}.json").read_text())
    poles = [tuple(p) for p in res["poles"]]
    if args.page_only:
        poles = [tuple(p) for p in res["page"]]
    acts = acts_rows(poles)
    ctx = torch.tensor(lens_docs(act_file("dclm", MODEL), tok, args.contexts, FIRST, FIRST, full=True))
    rng = random.Random(2)
    by_layer = {}
    for p in [tuple(q) for q in res["poles"]]:
        by_layer.setdefault(p[0], []).append(p)
    key = lambda p: f"{p[0]}/{p[1]}/{p[2]}"
    phrases_of = {key(p): sorted({tuple(c) for arm in res["arms"].values() for c in arm[key(p)]["chains"]})
                  for p in map(tuple, res["poles"])}
    clean_cache, out = {}, {}

    def phrase_logprobs(seqs: list[tuple]) -> torch.Tensor:
        """``[len(seqs), contexts, phrase length]``: each phrase token's log-prob after each context."""
        rows = []
        for s in range(0, len(seqs), args.batch):
            ph = torch.tensor(seqs[s:s + args.batch])  # [b, T]
            b, T = ph.shape
            ids = torch.cat([ctx[None].expand(b, -1, -1), ph[:, None].expand(b, len(ctx), T)], -1).reshape(b * len(ctx), -1)
            ids = ids.to(dev)
            lp = torch.log_softmax(lm(input_ids=ids).logits[:, FIRST - 1:-1].float(), -1)
            rows.append(lp.gather(-1, ids[:, FIRST:, None])[..., 0].view(b, len(ctx), T).cpu())
        return torch.cat(rows)

    t0 = time.time()
    writes = {}
    for i, p in enumerate(poles):
        l, n, s = p
        if l not in writes:
            writes = {l: directions(MODEL, l)["write"].to(dev)}
        others = rng.sample([q for q in by_layer[l] if q != p], args.others)
        seqs = sorted(set(phrases_of[key(p)]) | {c for q in others for c in phrases_of[key(q)]})
        todo = [c for c in seqs if c not in clean_cache]
        if todo:
            for c, v in zip(todo, phrase_logprobs(todo)):
                clean_cache[c] = v
        clean = torch.stack([clean_cache[c] for c in seqs])
        rec = {"others": [key(q) for q in others], "phrases": [list(c) for c in seqs], "delta": {}}
        for dose in args.doses:
            push = (dose * acts[p]["act_top"] * s * writes[l][:, n]).to(lm.dtype)
            def add(m, a, o):
                h = o[0] if isinstance(o, tuple) else o
                h = h.clone()
                h[:, FIRST - 1:] += push  # every phrase token is read from a pushed position
                return (h, *o[1:]) if isinstance(o, tuple) else h
            hook = stack.layers[l].register_forward_hook(add)
            try:
                steered = phrase_logprobs(seqs)
            finally:
                hook.remove()
            rec["delta"][str(dose)] = (steered - clean).mean(1).tolist()  # [phrases, T]: mean over contexts
        out[key(p)] = rec
        if i % 4 == 3:
            print(f"{i + 1}/{len(poles)} poles, {len(clean_cache)} phrases, {time.time() - t0:.0f}s", flush=True)
    (OUT / f"steer_{STEM}.json").write_text(json.dumps({"model": MODEL, "settings": vars(args), "poles": out}))
    print(f"saved {OUT / f'steer_{STEM}.json'}")


# ---------------------------------------------------------------- scores

def bands() -> list[tuple[str, int, int]]:
    d = json.loads((SUMMARY / "depth.json").read_text())[STEM]["bands"]
    return [(b["role"], b["first"], b["last"]) for b in d]


def band_of(l: int) -> str:
    return next(r for r, a, b in bands() if a <= l <= b)


def score(args) -> None:
    import statistics as st
    res = json.loads((OUT / f"reads_{STEM}.json").read_text())
    sp = OUT / f"steer_{STEM}.json"
    steer_res = json.loads(sp.read_text())["poles"] if sp.exists() else {}
    v = vocab(MODEL)
    norm = lambda t: v[t].strip().lower()
    han = lambda t: any("一" <= ch <= "鿿" for ch in v[t])
    poles = [tuple(p) for p in res["poles"]]
    key = lambda p: f"{p[0]}/{p[1]}/{p[2]}"
    reads = {}
    for l in sorted({p[0] for p in poles}):
        t = pq.read_table(neuron_table("reads", l, MODEL), columns=["layer", "unit", "pole", "write_R_ids",
                                                                     "write_R_z_ids"]).to_pylist()
        reads |= {(x["layer"], x["unit"], x["pole"]): x for x in t}
    acts = acts_rows(poles)
    docs = documents(MODEL)
    nxt = {}
    for p in poles:  # the three tokens after each of the pole's first 32 top firings
        a = acts[p]
        nxt[p] = [[docs[d][q + o].item() if q + o < len(docs[d]) else -1 for o in (1, 2, 3)]
                  for d, q in list(zip(a["top_doc"], a["top_pos"]))[:32]]
    rng = random.Random(3)
    by_layer = {}
    for p in poles:
        by_layer.setdefault(p[0], []).append(p)
    ctrl = {p: rng.sample([q for q in by_layer[p[0]] if q != p], 3) for p in poles}

    def fire_hits(chains, p) -> tuple[float, float]:
        """Share of firings whose next token is a seed, and whose second or third token is among the chain tokens past
        the seed (normalized)."""
        seeds = {norm(c[0]) for c in chains}
        rest = {norm(t) for c in chains for t in c[1:]}
        f = [x for x in nxt[p] if x[0] >= 0]
        h1 = sum(norm(x[0]) in seeds for x in f) / max(len(f), 1)
        h23 = sum(any(t >= 0 and norm(t) in rest for t in x[1:]) for x in f) / max(len(f), 1)
        return h1, h23

    lines = [f"Chain-lens arms on {MODEL}: {len(poles)} poles ({len(by_layer)} layers), {res['settings']['k']} chains of "
             f"{res['settings']['steps']} steps after the seed. Arms: lens (pen: penultimate; whole: whole-model) "
             f"× base (mean: one mean state; real: {res['settings']['real']} real states) × scale (push: act_top·w "
             f"through the lens; norm: scaled to the mean state's norm, Vogel's).",
             "rep: chain tokens past the seed repeating an earlier one; distinct: distinct tokens / all; novel: tokens past "
             "the seed outside the pole's write_R and write_R_z top 16; generic: tokens in >5% of the arm's poles' chains; "
             "han: tokens with Han characters; fire1/fire23: firings whose next token is a seed / whose 2nd or 3rd token "
             "is a chain token past the seed, own minus 3 other poles' of the layer (own in brackets); steer: mean change "
             "in log-prob of chain tokens past the seed under the pole's push at 4× (1×), own minus others'; steerN: the "
             "same over tokens outside the pole's write_R and write_R_z top 16."]
    summary = {}
    for arm, recs in res["arms"].items():
        counts = {}
        for p in poles:
            for t in {norm(t) for c in recs[key(p)]["chains"] for t in c[1:]}:
                counts[t] = counts.get(t, 0) + 1
        generic = {t for t, c in counts.items() if c > 0.05 * len(poles)}
        rows = {}
        for p in poles:
            ch = recs[key(p)]["chains"]
            rest = [t for c in ch for t in c[1:]]
            rep = sum(norm(c[j]) in {norm(x) for x in c[:j]} for c in ch for j in range(1, len(c))) / len(rest)
            bag = {norm(t) for t in reads[p]["write_R_ids"][:16] + reads[p]["write_R_z_ids"][:16]}
            own1, own23 = fire_hits(ch, p)
            oth = [fire_hits(recs[key(q)]["chains"], p) for q in ctrl[p]]
            row = {"rep": rep, "distinct": len({norm(t) for c in ch for t in c}) / sum(map(len, ch)),
                   "novel": sum(norm(t) not in bag for t in rest) / len(rest),
                   "generic": sum(norm(t) in generic for t in rest) / len(rest),
                   "han": sum(han(t) for t in rest) / len(rest),
                   "fire1": own1 - st.mean(o[0] for o in oth), "fire1_own": own1,
                   "fire23": own23 - st.mean(o[1] for o in oth), "fire23_own": own23}
            if key(p) in steer_res:
                s = steer_res[key(p)]
                ph = [tuple(c) for c in s["phrases"]]
                mine = {tuple(c) for c in recs[key(p)]["chains"]}
                theirs = {tuple(c) for q in s["others"] for c in recs[q]["chains"]}
                for dose, d in s["delta"].items():
                    gain = dict(zip(ph, d))  # per phrase, each token's change
                    past = lambda cs, keep: [x for c in cs if c in gain for t, x in zip(c[1:], gain[c][1:]) if keep(t)]
                    own, oth = past(mine, lambda t: True), past(theirs, lambda t: True)
                    if own and oth:
                        row[f"steer{dose}"] = st.mean(own) - st.mean(oth)
                    # the same over tokens outside the pole's catalog reads: what the chain adds to the bag
                    own, oth = past(mine, lambda t: norm(t) not in bag), past(theirs, lambda t: norm(t) not in bag)
                    if own and oth:
                        row[f"steerN{dose}"] = st.mean(own) - st.mean(oth)
            rows[p] = row
        summary[arm] = {}
        for band in ["all"] + [b for b, _, _ in bands()]:
            sel = [rows[p] for p in poles if band == "all" or band_of(p[0]) == band]
            if sel:
                summary[arm][band] = {m: st.mean(r[m] for r in sel if m in r) for m in {m for r in sel for m in r}}
                summary[arm][band]["n"] = len(sel)
    cols = ["rep", "distinct", "novel", "generic", "han", "fire1", "fire23", "steer4.0", "steer1.0", "steerN4.0"]
    for band in ["all"] + [b for b, _, _ in bands()]:
        if band not in summary[next(iter(summary))]:
            continue
        lines.append(f"\n{band} (n = {summary[next(iter(summary))][band]['n']})")
        lines.append(f"{'arm':<18}" + "".join(f"{c:>13}" for c in cols))
        for arm, sm in summary.items():
            s = sm[band]
            cell = lambda c: (f"{s[c]:+.3f} ({s[c + '_own']:.2f})" if c in ("fire1", "fire23")
                              else f"{s[c]:+.3f}" if c.startswith("steer") else f"{s[c]:.3f}") if c in s else "-"
            lines.append(f"{arm:<18}" + "".join(f"{cell(c):>13}" for c in cols))
    print("\n".join(lines))
    (OUT / f"score_{STEM}.log").write_text("\n".join(lines) + "\n")
    (OUT / f"score_{STEM}.json").write_text(json.dumps(summary, indent=1))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("attach")
    a.add_argument("--docs", type=int, default=48)
    a.add_argument("--batch", type=int, default=8)
    a.add_argument("--layers", type=int, nargs="+", default=[2, 5, 8, 11, 14, 17, 20])
    a.add_argument("--whole", default=LENSES["whole"], help="whole-model R-lens spec (e.g. R, R:<fit>, fit:<stem>)")
    s = sub.add_parser("states")
    s.add_argument("--docs", type=int, default=64)
    s.add_argument("--real", type=int, default=32)
    s.add_argument("--layers", type=int, nargs="+", default=[14, 18, 22])
    s.add_argument("--bases", nargs="+", default=["mean", "real"])
    s.add_argument("--k", type=int, default=6)
    s.add_argument("--steps", type=int, default=5)
    s.add_argument("--whole", default=LENSES["whole"], help="whole-model R-lens spec (e.g. R, R:<fit>, fit:<stem>)")
    rd = sub.add_parser("read")
    rd.add_argument("--docs", type=int, default=128)
    rd.add_argument("--real", type=int, default=32)
    rd.add_argument("--layers", type=int, nargs="+", default=[3, 6, 9, 12, 15, 18, 20, 22])
    rd.add_argument("--per-layer", type=int, default=24)
    rd.add_argument("--page-per-layer", type=int, default=6)
    rd.add_argument("--k", type=int, default=8)
    rd.add_argument("--steps", type=int, default=5)
    rd.add_argument("--whole", default=LENSES["whole"], help="whole-model R-lens spec (e.g. R, R:<fit>, fit:<stem>)")
    sr = sub.add_parser("steer")
    sr.add_argument("--contexts", type=int, default=2)
    sr.add_argument("--others", type=int, default=3)
    sr.add_argument("--doses", type=float, nargs="+", default=[1.0, 4.0])
    sr.add_argument("--batch", type=int, default=32)
    sr.add_argument("--page-only", action="store_true")
    sub.add_parser("score")
    args = p.parse_args()
    {"attach": attach, "states": states, "read": read, "steer": steer, "score": score}[args.cmd](args)


if __name__ == "__main__":
    main()
