"""Each lens's polar factor, in the residual's metric or not, for write_S and read_R (findings §29): the metric that turns
a read row into a vector for the R-lens (the catalog's ``S # Q⁻¹``, ``metric.read_metric``) against σ ⊙ w, the R-lens's
own polar factor, the S-lens's, and the balanced metric M = P⁻¹ # Q (the geometric mean of the S-lens's inverse Gram and
the R-lens's Gram).

At a point (a layer's output for writes, its MLP input for read rows):
    P = K Kᵀ             the S-lens's Gram (reachability from the embeddings, isotropic in them, as metric.polar)
    P_E = K Σ_E Kᵀ       the same with the kept tokens' embedding covariance
    Q = Jᵀ W̄ᵀ W̄ J        the R-lens's readout Gram (observability; W̄ the centred kept unembedding times γ_f)
    M = P⁻¹ # Q          the unique SPD M with M P M = Q; the balanced realization's metric
write_S at out[L]:  token v scores ē_v · Kᵀ M w   (polar: M = P^-½ = P⁻¹ # I)
read_R at mid[L]:   v = M⁻¹ c = (P # Q⁻¹) c       (catalog: v = s² ⊙ c)
read_R's polar corners, of which the balanced metric is the geometric mean:
    v = P½ c     = (P # I) c     write_S's polar factor inverted, the S side alone
    v = Q^-½ c   = (I # Q⁻¹) c   the R-lens's own polar factor, whitening the read under the lens it is read through
The residual's metric S = diag(s²), s² = σ / |γ| (metric.s2; v = S c is read_R's catalog metric), gives each corner a
units-covariant form, the lens's polar factor taken in S rather than the raw basis:
    write_S:  M = S^-½ polar(S^-½ K) S^-½ = S⁻¹ # P⁻¹      (the catalog's polar is S = I; the mirror of σ⊙w, M = S⁻¹)
    read_R:   v = S^½ (S^½ Q S^½)^-½ S^½ c = (S # Q⁻¹) c    (Q⁻½ is S = I; σ⊙w is Q → S⁻¹)
Whatever is inverted is floored at FLOOR of its mean eigenvalue, as metric.polar floors K Kᵀ; Q's floor takes its mean
without its loudest eigenvalue (the massive-activation offset, findings §21). ``--floors`` adds ``S # Q⁻¹`` arms at other
floors (f × that mean; as f grows the metric goes to S, i.e. σ⊙w), and ``ramp`` one that ramps with depth, f = FLOOR ·
10^(l/(L−1)) (§29's floor sweep). Scored as ``checks/read_metric.py``: net of chance on the exact drivers, and each read's
hub share. Writes ``data/summary/polar_metrics_{read,write}_<model>.{log,json}``.

    python scripts/checks/polar_metrics.py write --layers 0,2,4,6,8,22
    NEURON_LENS_MODEL=Qwen/Qwen3-1.7B python scripts/checks/polar_metrics.py read --layers 2,5,8,11,14,17,20,23,26 \
        --r-fits pen=r-qwen3-1.7b-L27-dclm
    NEURON_LENS_MODEL=google/gemma-4-12B python scripts/checks/polar_metrics.py read --layers 6,12,18,24,30,36,42,46 \
        --r-fits record=hub
    NEURON_LENS_MODEL=Qwen/Qwen3-4B python scripts/checks/polar_metrics.py read --layers 5,8,29,31 \
        --r-fits pen=home --floors 0.3,1,3,10,ramp
"""
import argparse
import functools
import json
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import torch

sys.path.insert(0, str(Path(__file__).parent))

import read_metric as rm  # noqa: E402

from neuron_lens import arch, metric  # noqa: E402
from neuron_lens.catalog import (MODEL, TOP, column, firing_tokens, flat_tokens, kept, kept_index,  # noqa: E402
                                 lobe_signs, neuron_table)
from neuron_lens.mlp_neurons import directions, read_rows  # noqa: E402
from neuron_lens.paths import SUMMARY  # noqa: E402
from neuron_lens.readout import layer_reads, rms_norm_columns, transport  # noqa: E402
from neuron_lens.weights import tensors  # noqa: E402

STEM = arch.stem(MODEL)
DEV, F = rm.DEV, rm.F
FLOOR = metric.FLOOR
N_SHOW = 48  # poles per layer kept for reading by eye


def free() -> None:
    (torch.mps if DEV.type == "mps" else torch.cuda).empty_cache()


def log(path: Path, line: str) -> None:
    print(line, flush=True)
    with path.open("a") as f:
        f.write(line + "\n")


def eig(G: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    G = G.cpu().double()
    kap, U = torch.linalg.eigh((G + G.T) / 2)
    return kap.clamp_min(0), U


def fn(kap: torch.Tensor, U: torch.Tensor, p: float) -> torch.Tensor:
    return (U * kap.pow(p)) @ U.T


def floor_of(kap: torch.Tensor, skip_top: int = 0, share: float = FLOOR) -> float:
    return share * kap[:len(kap) - skip_top].mean().item()


def gmean(A_eig, B: torch.Tensor, pa: float) -> torch.Tensor:
    """``A^pa # B`` for ``pa = ±1`` from ``A``'s (floored) eigendecomposition: ``A^{pa/2} (A^{-pa/2} B A^{-pa/2})^½ A^{pa/2}``."""
    kap, U = A_eig
    h, mh = fn(kap, U, pa / 2), fn(kap, U, -pa / 2)
    kc, Uc = eig(mh @ B.cpu().double() @ mh)
    return h @ fn(kc, Uc, 0.5) @ h, kc


def unit_diag(M: torch.Tensor) -> torch.Tensor:
    return (M / M.diagonal().mean()).float()


@functools.cache
def vocab_gram() -> torch.Tensor:
    """``W̄ᵀ W̄`` (fp64, CPU): the centred kept unembedding times the final norm's weight."""
    nm = arch.names(MODEL)
    head = tensors(MODEL, sorted({nm["unembed"], nm["norm"]}))
    U = head[nm["unembed"]][kept()].float().to(DEV)
    U = (U - U.mean(0)) * head[nm["norm"]].float().to(DEV)
    return (U.T @ U).cpu().double()


@functools.cache
def embeddings() -> torch.Tensor:
    nm = arch.names(MODEL)
    emb = arch.embed_rows(MODEL, tensors(MODEL, [nm["embed"]])[nm["embed"]][kept()])
    return emb - emb.mean(0)


@functools.cache
def embed_gram() -> torch.Tensor:
    """``Σ_E`` (fp64, CPU) at unit mean eigenvalue."""
    E = embeddings().to(DEV)
    S = (E.T @ E).cpu().double()
    return S / (S.trace() / len(S))


def readout_gram(J: torch.Tensor) -> torch.Tensor:
    J = J.cpu().double()
    return J.T @ vocab_gram() @ J


def hankel_line(kc: torch.Tensor) -> str:
    s = kc.clamp_min(0).sqrt().flip(0)
    pr = (s.sum() ** 2 / s.pow(2).sum()).item()
    c = s.cumsum(0) / s.sum()
    n90 = int((c < 0.9).sum()) + 1
    return f"Hankel σ: participation {pr:.0f}, {n90} directions for 90% of Σσ, top/median {(s[0] / s.median()).item():.0f}"


def spectrum_line(name: str, kap: torch.Tensor) -> str:
    k = kap.flip(0)
    m = k.mean()
    return f"{name} eig/mean: top {k[0] / m:.0f}, 2nd {k[1] / m:.1f}, 10th {k[9] / m:.2f}, median {k.median() / m:.3f}"


def write(layers: list[int], r_fits: dict) -> None:
    out = SUMMARY / f"polar_metrics_write_{STEM}.log"
    out.write_text("")
    log(out, f"write_S at layer L's output, {MODEL}: net on the peak tokens (as read_metric.write_arms); R-lenses {r_fits}")
    keep, kidx = kept(), kept_index()
    emb = embeddings().to(DEV, torch.float16)
    K_out = arch.lens(MODEL, "S_out", arch.fits(MODEL)[1])
    J_outs = {tag: arch.lens(MODEL, "R_out", fit) for tag, fit in r_fits.items()}
    flat, start = flat_tokens()
    res, show = {}, {}
    for layer in layers:
        t0 = time.time()
        K = K_out[layer].float()
        P = K.double() @ K.double().T
        eP = eig(P)
        eP_f = (eP[0] + floor_of(eP[0]), eP[1])
        s2_out = metric.s2(MODEL, "out", layer)
        if s2_out.dim() == 1:
            rs = s2_out.double().rsqrt()  # S^-½
            Ms = {"polar (catalog)": metric.polar(K).cpu(),
                  "w ⊘ s² (σ⊙w mirror)": torch.diag(rs.pow(2)).float(),
                  "polar in s² (S⁻¹ # P⁻¹)": unit_diag(rs[:, None] * metric.polar((rs[:, None] * K.double()).float()).cpu().double()
                                                      * rs[None, :])}
        else:
            _, L_inv = metric._unpack(s2_out)
            Li = L_inv.double()
            Ms = {"polar (catalog)": metric.polar(K).cpu(),
                  "S⁻¹": (Li.T @ Li).float(),
                  "polar in S (S⁻¹ # P⁻¹)": unit_diag(Li.T @ metric.polar((Li @ K.double()).float()).cpu().double() @ Li)}
        for tag, J_out in J_outs.items():
            Q = readout_gram(J_out[layer])
            kq, Uq = eig(Q)
            Q_off = Q - kq[-1] * Uq[:, -1:] @ Uq[:, -1:].T  # the loudest direction (the fixed offset) left out
            log(out, f" L{layer} {tag}: " + spectrum_line("P", eP[0]) + "; " + spectrum_line("Q", kq))
            M_bal, kc = gmean(eP_f, Q, -1)
            log(out, f"  L{layer} {tag} " + hankel_line(kc))
            Ms[f"balanced · {tag}"] = unit_diag(M_bal)
            Ms[f"balanced, offset out · {tag}"] = unit_diag(gmean(eP_f, Q_off, -1)[0])
        wd = directions(MODEL, layer, DEV)["write"]
        t = pq.read_table(neuron_table("acts", layer), columns=["act_top", "top_doc", "top_pos", "top_val"])
        doc, pos = column(t, "top_doc").long().clamp_min(0), column(t, "top_pos").long().clamp_min(0)
        cur = firing_tokens(flat, start, doc, pos).long()
        k_cur = torch.where((cur >= 0) & (column(t, "top_val") > 0), kidx[cur.clamp_min(0)], -1)
        live = torch.from_numpy(t["act_top"].to_numpy().copy()) >= rm.SILENT
        perm = rm.pair(torch.Generator().manual_seed(1))
        pick = torch.nonzero(live).flatten()
        pick = pick[torch.randperm(len(pick), generator=torch.Generator().manual_seed(2))[:N_SHOW]]
        res[layer], show[layer] = {}, {"poles": pick.tolist(), "peak": [keep[k_cur[p][k_cur[p] >= 0][:8]].tolist()
                                                                       for p in pick.tolist()]}
        Kd = K.to(DEV)
        for name, M in Ms.items():
            sw = wd.T @ M.to(DEV) @ Kd
            sw = sw / sw.norm(dim=1, keepdim=True)
            sw = torch.cat([sw, -sw])
            m, n = rm.mean_z(sw.half(), emb, k_cur, perm)
            hub_ids = (sw[pick].half() @ emb.T).float().topk(10, dim=1).indices.cpu()
            allt = torch.cat([(sw[s:s + 2048].half() @ emb.T).float().topk(10, dim=1).indices.cpu()
                              for s in range(0, len(sw), 2048)])
            res[layer][name] = {"net": rm.net(m, n, live), "hub": rm.hub(allt)}
            show[layer][name] = keep[hub_ids].tolist()
            log(out, f"  L{layer} {name:32s} net {res[layer][name]['net']:+.3f}  hub {res[layer][name]['hub']:.2f}")
            del sw, allt
            free()
        log(out, f"  L{layer} done in {time.time() - t0:.0f}s")
        (SUMMARY / f"polar_metrics_write_{STEM}.json").write_text(json.dumps({"r_fits": r_fits, "scores": res, "show": show}))


def read(layers: list[int], r_fits: dict, floors: tuple[str, ...] = ()) -> None:
    out = SUMMARY / f"polar_metrics_read_{STEM}.log"
    out.write_text("")
    log(out, f"read_R at layer L's MLP input, {MODEL}: net (exact drivers) / hub; R-lenses {r_fits}")
    keep, kidx = kept(), kept_index()
    nm = arch.names(MODEL)
    head = tensors(MODEL, sorted({nm["unembed"], nm["norm"]}))
    unembed, gamma = head[nm["unembed"]][keep].to(DEV, torch.float16), head[nm["norm"]].to(DEV, torch.float32)
    K_mid = arch.lens(MODEL, "S_mid", arch.fits(MODEL)[1])
    J_mids = {tag: arch.lens(MODEL, "R_mid", fit) for tag, fit in r_fits.items()}
    n_layers = arch.text_config(MODEL).num_hidden_layers
    g = torch.Generator().manual_seed(0)
    res, show = {}, {}
    for layer in layers:
        t0 = time.time()
        K = K_mid[layer].double()
        P = K @ K.T
        eP = eig(P)
        P_half = unit_diag(fn(eP[0] + floor_of(eP[0]), eP[1], 0.5))  # the inverse of metric.polar's (P + floor)^-½
        s2 = metric.s2(MODEL, "mid", layer, DEV)
        if s2.dim() == 1:
            sh = s2.cpu().double().sqrt()  # S^½
            to_qs = lambda Q_: sh[:, None] * Q_ * sh[None, :]
            from_qs = lambda M_: sh[:, None] * M_ * sh[None, :]
        else:
            Lm = metric._unpack(s2)[0].cpu().double()
            to_qs = lambda Q_: Lm.T @ Q_ @ Lm
            from_qs = lambda M_: Lm @ M_ @ Lm.T
        maps = {}
        for tag, J_mid in J_mids.items():
            Q = readout_gram(J_mid[layer])
            kq, Uq = eig(Q)
            eQ_f = (kq + floor_of(kq, skip_top=1), Uq)
            log(out, f" L{layer} {tag}: " + spectrum_line("P", eP[0]) + "; " + spectrum_line("Q", kq))
            Ginv, kc = gmean(eQ_f, P, -1)  # Q⁻¹ # P = P # Q⁻¹ = M⁻¹
            log(out, f"  L{layer} {tag} " + hankel_line(kc))
            J = J_mid[layer].to(DEV).float()
            maps[f"σ⊙w (catalog) · {tag}"] = (s2, J)
            maps[f"balanced · {tag}"] = (unit_diag(Ginv).to(DEV), J)
            maps[f"P½ (write_S polar) · {tag}"] = (P_half.to(DEV), J)
            maps[f"Q⁻½ (R polar) · {tag}"] = (unit_diag(fn(*eQ_f, -0.5)).to(DEV), J)
            Qs = to_qs(Q)  # Q in the residual's metric
            kqs, Uqs = eig(Qs)
            maps[f"R polar in s² (S # Q⁻¹) · {tag}"] = (
                unit_diag(from_qs(fn(kqs + floor_of(kqs, skip_top=1), Uqs, -0.5))).to(DEV), J)
            for f in floors:
                share = FLOOR * 10 ** (layer / (n_layers - 1)) if f == "ramp" else float(f)
                maps[f"S # Q⁻¹ f={f} · {tag}"] = (
                    unit_diag(from_qs(fn(kqs + floor_of(kqs, 1, share), Uqs, -0.5))).to(DEV), J)
        w = directions(MODEL, layer, DEV)
        ca, cb = w["gate"], w["up"]
        lobe = lobe_signs(layer)
        acts = torch.from_numpy(pq.read_table(neuron_table("acts", layer), columns=["act_top"]).column(0).to_numpy().copy())
        drv = column(pq.read_table(neuron_table("drivers", layer), columns=["drivers_ids"]), "drivers_ids").long()
        k_drv = torch.where(drv >= 0, kidx[drv.clamp_min(0)], -1)
        live, perm = acts >= rm.SILENT, rm.pair(g)
        pick = torch.nonzero(live).flatten()
        pick = pick[torch.randperm(len(pick), generator=torch.Generator().manual_seed(2))[:N_SHOW]]
        res[layer], show[layer] = {}, {"poles": pick.tolist(), "drivers": drv[pick, :8].tolist()}
        for name, (G, J) in maps.items():
            if G.dim() == 1:
                cn, vec = (lambda x: metric.cov_norm(x, G)), (lambda c: metric.vector(c, G))
            else:
                cn, vec = (lambda x: ((x @ G) * x).sum(1, keepdim=True).clamp_min(1e-30).sqrt()), (lambda c: c @ G)
            a, b = ca / cn(ca), cb / cn(cb)
            v = vec(read_rows(a, b, lobe))
            v = v / v.norm(dim=1, keepdim=True)
            rd = [layer_reads(v[i * F:(i + 1) * F].T, unembed, gamma, J, signs=(1,), k=TOP, kz=TOP, softcap=rm.CAP)
                  for i in (0, 1)]
            ids, zids = (keep[torch.cat([r[k][1] for r in rd])].long() for k in ("ids", "zids"))
            del rd
            t = rms_norm_columns(transport(v.T, J), gamma).T
            m, n = rm.mean_z(t.half(), unembed, k_drv, perm)
            del t
            e = {"net": rm.net(m, n, live), "hub": rm.hub(ids[:, :10]), "hub_z": rm.hub(zids[:, :10])}
            res[layer][name] = e
            show[layer][name] = {"ids": ids[pick, :10].tolist(), "zids": zids[pick, :10].tolist()}
            log(out, f"  L{layer} {name:32s} net {e['net']:+.3f}  hub {e['hub']:.2f}  hub z {e['hub_z']:.2f}")
            free()
        log(out, f"  L{layer} done in {time.time() - t0:.0f}s")
        (SUMMARY / f"polar_metrics_read_{STEM}.json").write_text(json.dumps({"r_fits": r_fits, "scores": res, "show": show}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("write", "read"))
    ap.add_argument("--layers", required=True)
    ap.add_argument("--r-fits", default=None, help="tag=fit,...: the R-lenses whose readout Gram Q the balanced metric "
                                                   "uses and, for read_R, that transport (default the record's)")
    ap.add_argument("--floors", default="", help="read: S # Q⁻¹ arms at these floors (shares of the mean eigenvalue, "
                                                 "or 'ramp'), beside the catalog's")
    a = ap.parse_args()
    r_fits = dict(x.split("=") for x in a.r_fits.split(",")) if a.r_fits else {"record": arch.fits(MODEL)[0]}
    layers = [int(x) for x in a.layers.split(",")]
    if a.stage == "write":
        write(layers, r_fits)
    else:
        read(layers, r_fits, tuple(x for x in a.floors.split(",") if x))
