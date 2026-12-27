"""Are the attention output's channels privileged (findings §31)? Per layer, the excess kurtosis of each coordinate of the
output projection's input (the heads' outputs side by side, a gate applied) in the channel basis, against the same
after a random rotation within each head. An ungated head's value space has no preferred basis (``W_V → A W_V``,
``W_O → W_O A⁻¹`` leaves it unchanged), so its channels should sit at the rotation's level; an elementwise gate
leaves only permutations and per-channel scales, which is what makes a gated attention's channels units
(``neuron_lens.ov_neurons``).

- ``out``: the output projection's input (gated attention: after the gate; a Gated DeltaNet: after its output norm and
  ``silu(z)``);
- ``pre``: gated attention's output before the gate, ``out / σ(g)``: the gate can't put kurtosis there, so a ratio
  above 1 says the values themselves align with the channels;
- the gate (gated attention): mean ``σ(g)``, the share of gates under 0.1, the share of ``σ(g)``'s variance that is the
  head's mean over its channels (1: the head opens as one) and the participation ratio of the gate logits'
  covariance within a head (of ``d_head`` dimensions).

Each a median over the layer's coordinates (or heads), on the first ``--docs`` DCLM activation documents of 512 tokens,
past the first 4 positions. Fp32. Into ``data/summary/attn_privilege_<model>.{json,log}``.

    NEURON_LENS_MODEL=Qwen/Qwen3.5-2B python scripts/checks/attn_privilege.py [--docs 128] [--device cuda]
    NEURON_LENS_MODEL=Qwen/Qwen3-1.7B python scripts/checks/attn_privilege.py  # the ungated control
"""
import argparse
import json
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuron_lens import device as dev_util
from neuron_lens.models import anatomy, geometry, registry
from neuron_lens.units import ov as ov_neurons
from neuron_lens.data.catalog import MODEL
from neuron_lens.data.corpus import lens_docs
from neuron_lens.paths import CORPUS_DIR, SUMMARY
from relp.adapters import decoder_stack

SEQ, SKIP = 512, 4


class Moments:
    """Power sums (fp64) of each coordinate, in the channel basis and after a random rotation within each head."""

    def __init__(self, h: int, d: int, g: torch.Generator):
        q, r = torch.linalg.qr(torch.randn(h, d, d, generator=g))
        self.R = q * torch.sign(torch.diagonal(r, dim1=-2, dim2=-1))[:, None, :]
        self.h, self.d, self.n = h, d, 0
        self.p = {k: [torch.zeros(h * d, dtype=torch.float64) for _ in range(4)] for k in ("basis", "rot")}

    def add(self, x: torch.Tensor) -> None:  # [n, h·d]
        x = x.double().cpu()
        xr = torch.einsum("nhd,hde->nhe", x.view(-1, self.h, self.d), self.R.double()).reshape(x.shape)
        for k, v in (("basis", x), ("rot", xr)):
            for i in range(4):
                self.p[k][i] += (v ** (i + 1)).sum(0)
        self.n += len(x)

    def summary(self) -> dict:
        out = {}
        for k in ("basis", "rot"):
            e1, e2, e3, e4 = (s / self.n for s in self.p[k])
            var = e2 - e1 ** 2
            kurt = (e4 - 4 * e1 * e3 + 6 * e1 ** 2 * e2 - 3 * e1 ** 4) / var.clamp_min(1e-30) ** 2 - 3
            out[k] = {"median": kurt.median().item(), "q90": kurt.quantile(0.9).item()}
        out["ratio"] = out["basis"]["median"] / max(out["rot"]["median"], 1e-6)
        return out


class Gate:
    """A gated attention's gate: its mean, how often it is nearly shut, how much of it the head shares, and the
    logits' dimension within a head."""

    def __init__(self, h: int, d: int):
        self.h, self.d, self.n, self.shut = h, d, 0, 0
        z = lambda *s: torch.zeros(*s, dtype=torch.float64)  # noqa: E731
        self.s1, self.s2, self.m1, self.m2 = z(h, d), z(h, d), z(h), z(h)
        self.g1, self.cov = z(h, d), z(h, d, d)

    def add(self, g: torch.Tensor) -> None:  # [n, h·d] logits
        g = g.double().cpu().view(-1, self.h, self.d)
        s = torch.sigmoid(g)
        m = s.mean(-1)
        self.s1 += s.sum(0)
        self.s2 += (s ** 2).sum(0)
        self.m1 += m.sum(0)
        self.m2 += (m ** 2).sum(0)
        self.shut += int((s < 0.1).sum())
        self.g1 += g.sum(0)
        self.cov += torch.einsum("nhd,nhe->hde", g, g)
        self.n += len(g)

    def summary(self) -> dict:
        n = self.n
        mu = self.s1.sum(1) / (n * self.d)
        var = self.s2.sum(1) / (n * self.d) - mu ** 2  # σ(g) over positions and channels, per head
        shared = (self.m2 / n - (self.m1 / n) ** 2) / var  # the head's mean over channels
        c = self.cov / n - torch.einsum("hd,he->hde", self.g1 / n, self.g1 / n)
        ev = torch.linalg.eigvalsh(c).clamp_min(0)
        pr = ev.sum(-1) ** 2 / (ev ** 2).sum(-1)
        return {"mean": (self.s1.sum() / (n * self.h * self.d)).item(), "shut": self.shut / (n * self.h * self.d),
                "head_shared": shared.median().item(), "logit_pr": pr.median().item()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", type=int, default=128)
    ap.add_argument("--device", default=dev_util.default())
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained(MODEL)
    docs = lens_docs(CORPUS_DIR / "act-dclm.jsonl", tok, args.docs, SEQ, 128)
    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(args.device).eval().requires_grad_(False)
    gen = torch.Generator().manual_seed(0)
    geo, stats, gates, pending, hooks = geometry.layout(MODEL), {}, {}, {}, []
    for l, layer in enumerate(decoder_stack(lm).layers):
        lay, p = geo[l], anatomy.parts(layer)
        stats[l, "out"] = Moments(lay.q_heads, lay.head_dim, gen)
        attention_gate = lay.gated and not lay.deltanet
        if attention_gate:
            stats[l, "pre"] = Moments(lay.q_heads, lay.head_dim, gen)
            gates[l] = Gate(lay.q_heads, lay.head_dim)
            hooks.append(ov_neurons.gate_module(layer, lay).register_forward_hook(
                lambda m, a, out, l=l, lay=lay: pending.__setitem__(l, ov_neurons.gate_of(out, lay)[0, SKIP:].float())))

        def pre_out(m, a, l=l, gated=attention_gate):
            z = a[0][0, SKIP:].float()
            stats[l, "out"].add(z)
            if gated:
                g = pending.pop(l)
                stats[l, "pre"].add(z / torch.sigmoid(g))
                gates[l].add(g)
        hooks.append(anatomy.module(layer, p.out).register_forward_pre_hook(pre_out))
    t0 = time.perf_counter()
    with torch.no_grad():
        for i, ids in enumerate(docs):
            lm(input_ids=torch.tensor([ids], device=args.device), use_cache=False)
            if i % 32 == 0:
                print(f"{time.strftime('%H:%M:%S')} doc {i}/{len(docs)}", flush=True)
    rows = []
    for l, lay in enumerate(geo):
        kind = "deltanet" if lay.deltanet else "attention, gated" if lay.gated else "attention"
        row = {"layer": l, "kind": kind, **{k: stats[l, k].summary() for k in ("out", "pre") if (l, k) in stats}}
        if l in gates:
            row["gate"] = gates[l].summary()
        rows.append(row)
    lines = [f"{MODEL}: attention output channels against a random rotation within each head, median excess kurtosis "
             f"(channel / rotated = ratio), {len(docs)} DCLM documents ({sum(len(d) - SKIP for d in docs):,} positions), "
             f"in {time.perf_counter() - t0:.0f}s. out: the output projection's input; pre: before the gate; gate: mean "
             "σ(g), share under 0.1, the head's shared share of its variance, the logits' participation ratio "
             f"(of a gated head's {max(l.head_dim for l in geo)} dimensions)"]
    for r in rows:
        s = f"L{r['layer']:<2d} {r['kind']:16s} out {r['out']['ratio']:5.2f} ({r['out']['basis']['median']:.2f} / " \
            f"{r['out']['rot']['median']:.2f})"
        if "pre" in r:
            g = r["gate"]
            s += f"  pre {r['pre']['ratio']:5.2f}  gate {g['mean']:.2f}, shut {g['shut']:.2f}, shared " \
                 f"{g['head_shared']:.2f}, PR {g['logit_pr']:.1f}"
        lines.append(s)
    print("\n".join(lines))
    stem = registry.stem(MODEL)
    (SUMMARY / f"attn_privilege_{stem}.json").write_text(json.dumps({"model": MODEL, "docs": len(docs), "layers": rows}))
    (SUMMARY / f"attn_privilege_{stem}.log").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
