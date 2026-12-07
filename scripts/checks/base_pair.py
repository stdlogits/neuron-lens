"""A model against the sibling whose labels it would take, unit by unit (findings §32): a base against its post-trained
sibling, or one of OLMo 3's checkpoints against its Instruct. Whether training keeps what each neuron is decides whether
the model can take its sibling's labels (``10_labels.py inherit``). Training keeps the indices, so the pair is neuron n
against neuron n; BASE is the model that would inherit, POST the labelled one.

- ``acts``: the Pearson r of MLP activations (``down_proj``'s input, from position 1) between the two models, neuron n
  against neuron n, over the first full 256-token rows of the dclm, zh and code activation slices (a third each); and
  for 256 random base neurons a layer, their r against every post-trained neuron of the layer: whether the same index is
  the best match, and the runner-up's r. One streaming pass of sums.
- ``weights``: per layer, for each matrix (the MLP's gate, up and down, attention's q and o where the layer has them)
  the cosine of each unit's vector between the models (a neuron's read rows and write column, a channel's query row
  and output column), the relative change ``|ΔW| / |W_base|`` and the norm ratio ``|W_post| / |W_base|`` (Frobenius);
  and a layer's scalar parameters (Gemma 4's ``layer_scalar``) side by side. Weights only.

    python scripts/checks/base_pair.py BASE POST [--parts acts,weights] [--docs 96] [--device cpu] [--threads 16]

Writes ``data/summary/base_pair_<base>.{json,log}``; each part replaces its own key and log section.
"""
import argparse
import json
import time

import torch

from neuron_lens import anatomy, arch, weights
from neuron_lens.catalog import tokenizer
from neuron_lens.corpus import _rows, act_file
from neuron_lens.paths import SUMMARY

SEQ, SAMPLE = 256, 256
MATRICES = (("down", "mlp.down_proj", 0), ("gate", "mlp.gate_proj", 1), ("up", "mlp.up_proj", 1),
            ("q", "self_attn.q_proj", 1), ("o", "self_attn.o_proj", 0))  # (name, path, the axis a unit's vector runs along)


def acts(base: str, post: str, docs: int, dev: str, batch: int) -> tuple[dict, list[str]]:
    from transformers import AutoModelForCausalLM
    from neuron_lens.transport import decoder_stack
    tok = tokenizer(post)
    ids = []
    for name in ("dclm", "zh", "code"):
        full = (r for r in _rows(act_file(name), tok, SEQ) if len(r) == SEQ)
        ids += [r for r, _ in zip(full, range(docs // 3))]
    ids = torch.tensor(ids)
    L, n = arch.text_config(post).num_hidden_layers, arch.text_config(post).intermediate_size
    g = torch.Generator().manual_seed(0)
    pick = {layer: torch.randperm(n, generator=g)[:SAMPLE] for layer in range(L)}
    S = {k: torch.zeros(L, n, dtype=torch.float64) for k in ("x", "xx", "y", "yy", "xy")}
    cross = torch.zeros(L, SAMPLE, n, dtype=torch.float64)
    models = {}
    for m in (base, post):
        lm = AutoModelForCausalLM.from_pretrained(m, dtype=torch.float32 if dev == "cpu" else torch.bfloat16)
        models[m] = decoder_stack(lm.to(dev).eval())
    print(f"{time.strftime('%H:%M:%S')} loaded {base} and {post}; {len(ids)} documents", flush=True)
    T, t0 = 0, time.perf_counter()
    with torch.inference_mode():
        for b in range(0, len(ids), batch):
            x, got = ids[b:b + batch].to(dev), {}
            for m, stack in models.items():
                buf = {}

                def keep(layer):
                    def hook(_, a):
                        buf[layer] = a[0][:, 1:].reshape(-1, n).double().cpu()
                    return hook
                hooks = [stack.layers[layer].mlp.down_proj.register_forward_pre_hook(keep(layer)) for layer in range(L)]
                stack(input_ids=x)
                for h in hooks:
                    h.remove()
                got[m] = buf
            for layer in range(L):
                a, p = got[base][layer], got[post][layer]
                S["x"][layer] += a.sum(0); S["xx"][layer] += (a * a).sum(0)
                S["y"][layer] += p.sum(0); S["yy"][layer] += (p * p).sum(0)
                S["xy"][layer] += (a * p).sum(0)
                cross[layer] += a[:, pick[layer]].T @ p
            T += x.shape[0] * (SEQ - 1)
            print(f"{time.strftime('%H:%M:%S')} {b + len(x)}/{len(ids)} documents ({time.perf_counter() - t0:.0f}s)",
                  flush=True)
    mx, my = S["x"] / T, S["y"] / T
    sx, sy = (S["xx"] / T - mx ** 2).clamp_min(1e-30).sqrt(), (S["yy"] / T - my ** 2).clamp_min(1e-30).sqrt()
    same = (S["xy"] / T - mx * my) / (sx * sy)
    rows, lines = [], []
    for layer in range(L):
        i = pick[layer]
        C = (cross[layer] / T - mx[layer, i, None] * my[layer, None, :]) / (sx[layer, i, None] * sy[layer, None, :])
        top = C.topk(2, dim=1)
        r = same[layer][(sx[layer] > 1e-6) & (sy[layer] > 1e-6)]
        rows.append({"layer": layer, "same_median": float(r.median()), "same_q25": float(r.quantile(0.25)),
                     "same_q75": float(r.quantile(0.75)), "same_over_0.8": float((r > 0.8).double().mean()),
                     "sample_best": float(top.values[:, 0].median()), "sample_second": float(top.values[:, 1].median()),
                     "same_is_best": float((top.indices[:, 0] == i).double().mean())})
        w = rows[-1]
        lines.append(f"L{layer:2d} same-index r median {w['same_median']:.2f} (IQR {w['same_q25']:.2f}-{w['same_q75']:.2f}; "
                     f">0.8 {w['same_over_0.8']:.2f}); sample best {w['sample_best']:.2f}, 2nd {w['sample_second']:.2f}, "
                     f"same index best {w['same_is_best']:.2f}")
        print(lines[-1], flush=True)
    return {"documents": len(ids), "positions": T, "layers": rows}, lines


def weights_part(base: str, post: str) -> tuple[dict, list[str]]:
    L = arch.text_config(post).num_hidden_layers
    rows, lines = [], []
    for layer in range(L):
        names = {}
        for key, path, axis in MATRICES:
            try:
                names[key] = (anatomy.weight_name(post, layer, path), axis)
            except KeyError:  # a layer without this matrix (a DeltaNet layer has no self_attn)
                pass
        scalars = [k for k in ("layer_scalar",) if f"{anatomy.stack_prefix(post)}layers.{layer}.{k}" in anatomy.checkpoint_keys(post)]
        want = [nm for nm, _ in names.values()] + [anatomy.weight_name(post, layer, k, "") for k in scalars]
        b, p = weights.tensors(base, want), weights.tensors(post, want)
        row = {"layer": layer}
        for key, (nm, axis) in names.items():
            x, y = b[nm].float(), p[nm].float()
            cos = torch.nn.functional.cosine_similarity(x, y, dim=axis)
            row[key] = {"cos_median": float(cos.median()), "cos_p10": float(cos.quantile(0.1)),
                        "rel_change": float((x - y).norm() / x.norm()), "norm_ratio": float(y.norm() / x.norm())}
        for k in scalars:
            nm = anatomy.weight_name(post, layer, k, "")
            row[k] = {"base": b[nm].float().flatten().tolist(), "post": p[nm].float().flatten().tolist()}
        rows.append(row)
        lines.append(f"L{layer:2d} " + "  ".join(
            f"{k} cos {row[k]['cos_median']:.3f} (p10 {row[k]['cos_p10']:.3f}) Δ {row[k]['rel_change']:.2f} ×{row[k]['norm_ratio']:.2f}"
            for k in names) + "".join(f"  {k} {row[k]['base']} → {row[k]['post']}" for k in scalars))
        print(lines[-1], flush=True)
    return {"layers": rows}, lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("post")
    ap.add_argument("--parts", default="acts,weights")
    ap.add_argument("--docs", type=int, default=96)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    out = SUMMARY / f"base_pair_{arch.stem(args.base)}.json"
    res = json.loads(out.read_text()) if out.exists() else {}
    res |= {"base": args.base, "post": args.post}
    logs = res.pop("_log", {})
    for part in args.parts.split(","):
        res[part], logs[part] = (acts(args.base, args.post, args.docs, args.device, args.batch) if part == "acts"
                                 else weights_part(args.base, args.post))
    out.write_text(json.dumps(res | {"_log": logs}, indent=1))
    head = f"base_pair: {args.base} against {args.post}, neuron n against neuron n (findings §32)\n"
    out.with_suffix(".log").write_text(head + "".join(f"\n{part}\n" + "\n".join(logs[part]) + "\n" for part in logs))


if __name__ == "__main__":
    main()
