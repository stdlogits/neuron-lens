"""Dense and sparse (MoE) MLP RelP linear maps, tiled contractions, JVP, and VJP."""
import torch
import torch.nn.functional as F

from neuron_lens.estimator.layers.norms import (
    HALF_RULE_BETA, DenseMLP, Layer, MLPChunk, MoE, Norm, _f32, _nj, _nt, _pure_scale,
    act_factor, is_centred, kernels, mlp_act, norm_weight,
)


def _gmm(x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    """Rows of ``x`` (``[S, in]``, grouped by expert) times their expert's ``w`` (``[E, out, in]``,
    as HF stores expert weights); ``offs`` (``[E]``, int32) ends each expert's rows."""
    return F.grouped_mm(x, w.transpose(1, 2), offs=offs)


def _moe(mlp, x, S: int):
    """The sparse MLP over a document; its output ``[T, d]`` and map."""
    T, d, dt = *x.shape, x.dtype
    ex, router = mlp.experts, mlp.gate
    logits, w_slot, idx = router(x)  # [T, k]: the chosen experts' weights (renormalised, or not: OLMoE), experts
    I, k, E = ex.intermediate_dim, idx.shape[-1], ex.num_experts
    flat = idx.flatten()
    order = torch.argsort(flat, stable=True)  # pairs (position·k + slot) in expert order
    pos_all = order // k
    offs = torch.bincount(flat, minlength=E).cumsum(0).to(torch.int32)
    gu = _gmm(x[pos_all], ex.gate_up_proj, offs)
    gate, up = gu[:, :I], gu[:, I:]
    eo = _gmm(ex.act_fn(gate) * up, ex.down_proj, offs)
    w_all = w_slot.flatten()[order]
    out = torch.zeros(T, d, device=x.device, dtype=torch.float32)
    out.index_add_(0, pos_all, eo.float() * w_all[:, None].float())
    sh, ws, sg1, dsg, so1 = None, None, None, None, None
    shared = getattr(mlp, "shared_expert", None)
    if shared is not None:
        so, sm = _dense(shared, x, S, False)
        gate_s = getattr(mlp, "shared_expert_gate", None)
        sg = torch.ones(T, 1, device=x.device) if gate_s is None else \
            torch.sigmoid(F.linear(x, gate_s.weight).float())  # [T, 1]
        out = out + sg * so.float()
        sh = (sm.wg, sm.wu, sm.wd, sm.cg, sm.cu)
        ws, sg1, so1 = None if gate_s is None else gate_s.weight, sg[S:], so[S:].float()
        dsg = sg1 * (1 - sg1)
    # The valid rows' pairs, still in expert order.
    keep = pos_all >= S
    g, u = gate[keep].float(), up[keep].float()
    eo_slot = torch.empty(T * k, d, device=x.device, dtype=torch.float32)
    eo_slot[order] = eo.float()
    inv = torch.empty(len(order) - S * k, dtype=torch.long, device=x.device)
    inv[order[keep] - S * k] = torch.arange(len(inv), device=x.device)
    m = MoE(w_gu=ex.gate_up_proj, w_dn=ex.down_proj, w_r=router.weight,
            pos=pos_all[keep] - S, inv=inv.view(-1, k),
            offs=torch.bincount(flat[order[keep]], minlength=E).cumsum(0).to(torch.int32),
            slot_w=w_slot[S:].float(), idx=idx[S:],
            cg=(HALF_RULE_BETA * act_factor(ex.act_fn, g) * u).to(dt), cu=(HALF_RULE_BETA * ex.act_fn(g)).to(dt),
            eo=eo_slot.view(T, k, d)[S:], sh=sh, ws=ws, sg=sg1, dsg=dsg, so=so1,
            p_all=None if getattr(router, "norm_topk_prob", True) else torch.softmax(logits[S:].float(), -1))
    return out.to(dt), m


def _moe_scores_norm(m: MoE, norm, h: torch.Tensor, r: torch.Tensor, S: int) -> MoE:
    """The scores' input norm for a sparse MLP's un-normed router and shared-expert gate: as ``_scores_norm``,
    their tangents lose ``W u (x · dx / d)`` with ``u = a x r²``."""
    w = norm_weight(norm)
    x = h[S:].float()
    if is_centred(norm):
        x = x - x.mean(-1, keepdim=True)
    rr = r[S:].float()
    u = (1 if w is None else w.float()) * x * rr
    su = None if m.ws is None else F.linear(u, m.ws.float())
    return m._replace(rx=x * rr.square(), ru=F.linear(u, m.w_r.float()), su=su)


def _dense(mlp, x, S: int, exact: bool):
    """A dense MLP's output ``[T, d]`` (in fp32) and map, its factors at rows ``S:``. Gated: the identity and
    half rules' (``β·φ(g)·up``, ``β·act(g)``), or the true derivative's (``act'(g)·up``, ``act(g)``);
    ungated (GPT-NeoX's ``dense_h_to_4h``, ``dense_4h_to_h``): ``φ(g)``, or ``act'(g)``."""
    act = mlp_act(mlp)
    gated = hasattr(mlp, "gate_proj")
    wg, wu, wd = (mlp.gate_proj, mlp.up_proj, mlp.down_proj) if gated else (mlp.dense_h_to_4h, None, mlp.dense_4h_to_h)
    dt = wd.weight.dtype
    gate = _f32(x, wg)
    up = None if wu is None else _f32(x, wu)
    out = _f32(act(gate) if up is None else act(gate) * up, wd)
    g = gate[S:].float()
    u = None if up is None else up[S:].float()
    if exact:
        g = g.requires_grad_(True)
        with torch.enable_grad():
            dact = torch.autograd.grad(act(g).sum(), g)[0]
        cg, cu = (dact, None) if u is None else (dact * u, act(g.detach()))
    elif u is None:
        cg, cu = act_factor(act, g), None
    else:
        cg, cu = HALF_RULE_BETA * act_factor(act, g) * u, HALF_RULE_BETA * act(g)
    return out, DenseMLP(wg.weight, None if wu is None else wu.weight, wd.weight, cg.detach().to(dt),
                         None if cu is None else cu.detach().to(dt))


def _slice_norm(n: Norm | None, s: int, e: int) -> Norm | None:
    if n is None:
        return None
    return Norm(n.a[s:e], None if n.x is None else n.x[s:e], None if n.r is None else n.r[s:e], n.c)


def slice_mlp(m: Layer, s: int, e: int) -> MLPChunk:
    """Views of a dense MLP's per-row constants and surrounding norms for rows ``s:e``."""
    g = m.mlp
    sub = DenseMLP(g.wg, g.wu, g.wd, g.cg[s:e], None if g.cu is None else g.cu[s:e])
    return MLPChunk(sub, _slice_norm(m.n2, s, e), _slice_norm(m.post2, s, e), m.s, m.fp8)


def _contract_rows(g: DenseMLP, n2_a: torch.Tensor | None = None) -> torch.Tensor:
    """Multiply out a dense MLP's map for its ``n`` rows: ``[n, d_out, d_in]``, ``W_d (diag(cg) W_g + diag(cu) W_u)``,
    optionally folding pure-scale input norm ``n2_a`` (``[n, d]``) right into the matrix."""
    n, d = g.cg.shape[0], g.wg.shape[1]
    if kernels is not None and g.wd.is_cuda and g.wd.dtype == torch.bfloat16:
        rows = kernels.build_rows_bf16(g.wg, g.wu, g.cg, g.cu, n2_a)
    else:
        rows = g.cg.T[..., None] * g.wg[:, None]  # [f, n, d]
        if g.wu is not None:
            rows = rows + g.cu.T[..., None] * g.wu[:, None]
        if n2_a is not None:
            rows = rows * n2_a[None]
        rows = rows.flatten(1)
    return (g.wd @ rows).unflatten(1, (n, d)).transpose(0, 1)  # [n, d, d]


def contract_chunk_fp8(c: MLPChunk, seed: torch.Tensor, wd8: tuple,
                       w_max: tuple[torch.Tensor, torch.Tensor | None] | None = None) -> torch.Tensor:
    """Build ``M`` ``[n, d, d]`` (bf16) for ``c`` via unbiased stochastic-rounded FP8 (``use_fast_accum=False``).
    Input norm ``n2.a`` is never folded into FP8 ``rows8`` (Gemma 4's 80–1,600× norm scale range would blow up the
    per-tensor FP8 scale); it is applied in ``mlp_bmm_jvp`` / ``mlp_bmm_vjp`` instead."""
    return kernels.contract_fp8_sr(
        c.mlp.wg, c.mlp.wu, c.mlp.wd, c.mlp.cg, c.mlp.cu,
        None, None, seed, wd8=wd8, w_max=w_max)


def mlp_bmm_jvp(c: MLPChunk, M: torch.Tensor, Xc: torch.Tensor) -> torch.Tensor:
    """Apply pre-contracted ``M`` ``[n, d, d]`` in JVP mode (compiled with residual add & reduction)."""
    dt = M.dtype
    rescale = dt == torch.float16
    fold_in = (not c.fp8) and _pure_scale(c.n2, rescale)
    xm = Xc if fold_in else _nj(c.n2, Xc.float())
    xt = xm.transpose(0, 1)
    if rescale:
        xt = xt.float()
        sc = xt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        z = torch.bmm((xt / sc).to(dt), M.mT).float() * sc
    else:
        z = torch.bmm(xt if xt.dtype == dt else xt.to(dt), M.mT).float()
    return _nj(c.post2, z.transpose(0, 1))


def mlp_bmm_vjp(c: MLPChunk, M: torch.Tensor, Gc: torch.Tensor) -> torch.Tensor:
    """Apply pre-contracted ``M`` ``[n, d, d]`` in VJP mode (compiled with residual add & reduction)."""
    dt = M.dtype
    rescale = dt == torch.float16
    fold_in = (not c.fp8) and _pure_scale(c.n2, rescale)
    gz = Gc if c.post2 is None else _nt(c.post2, Gc.float())
    gt = gz.transpose(0, 1)
    if rescale:
        gt = gt.float()
        sc = gt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        gm = torch.bmm((gt / sc).to(dt), M).float() * sc
    else:
        gm = torch.bmm(gt if gt.dtype == dt else gt.to(dt), M).float()
    gm = gm.transpose(0, 1)
    return gm if fold_in else _nt(c.n2, gm)


def _mlp_jvp(m: DenseMLP, xn):
    h = m.cg * F.linear(xn, m.wg)
    if m.wu is not None:
        h = h + m.cu * F.linear(xn, m.wu)
    return F.linear(h, m.wd).float()


def _mlp_vjp(m: DenseMLP, G):
    gp = G.to(m.wd.dtype) @ m.wd
    gx = (m.cg * gp) @ m.wg
    return (gx if m.wu is None else gx + (m.cu * gp) @ m.wu).float()




def mlp_chunk_jvp(c: MLPChunk, Xc: torch.Tensor) -> torch.Tensor:
    """Tiled contracted MLP JVP over all ``d`` tangents on ``n`` rows (``Xc``: ``[d, n, d]``).
    Builds ``M`` ``[n, d, d]`` once and runs one compute-bound ``[n, d, d] @ [n, d, d]`` BMM."""
    dt = c.mlp.wd.dtype
    rescale = dt == torch.float16
    fold_in = _pure_scale(c.n2, rescale)
    M = _contract_rows(c.mlp, c.n2.a.to(dt) if fold_in else None)
    xm = Xc if fold_in else _nj(c.n2, Xc.float())
    xt = xm.transpose(0, 1)  # [n, d, d]
    if rescale:
        xt = xt.float()
        sc = xt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        z = torch.bmm((xt / sc).to(dt), M.mT).float() * sc
    else:
        z = torch.bmm(xt if xt.dtype == dt else xt.to(dt), M.mT).float()
    return _nj(c.post2, z.transpose(0, 1))


def mlp_chunk_vjp(c: MLPChunk, Gc: torch.Tensor) -> torch.Tensor:
    """Tiled contracted MLP VJP over all ``d`` cotangents on ``n`` rows (``Gc``: ``[d, n, d]``)."""
    dt = c.mlp.wd.dtype
    rescale = dt == torch.float16
    fold_in = _pure_scale(c.n2, rescale)
    M = _contract_rows(c.mlp, c.n2.a.to(dt) if fold_in else None)
    gz = Gc if c.post2 is None else _nt(c.post2, Gc.float())
    gt = gz.transpose(0, 1)  # [n, d, d]
    if rescale:
        gt = gt.float()
        sc = gt.abs().amax(dim=(0, 2), keepdim=True).clamp_min(1e-30)
        gm = torch.bmm((gt / sc).to(dt), M).float() * sc
    else:
        gm = torch.bmm(gt if gt.dtype == dt else gt.to(dt), M).float()
    gm = gm.transpose(0, 1)
    return gm if fold_in else _nt(c.n2, gm)


def _experts_fwd(m: MoE, x: torch.Tensor) -> torch.Tensor:
    """Tangents ``x`` (``[b, N, d]``) through each (row, slot)'s expert's RelP map, weighted by the
    router and summed over slots; ``[b, N, d]`` fp32. The pairs run in expert order, the tangent
    copies inside each expert's group (``[M·b, d]``)."""
    b, N, d = x.shape
    I = m.cg.shape[-1]
    offs = m.offs * b
    if kernels is not None and x.is_cuda:  # the gather, product and rule in one kernel
        h = kernels.moe_up(m.pos, m.offs, m.cg, m.cu, x, m.w_gu, jvp=True)
    else:
        gu = _gmm(x.transpose(0, 1)[m.pos].reshape(-1, d), m.w_gu, offs).view(-1, b, 2 * I)
        h = (m.cg[:, None] * gu[..., :I] + m.cu[:, None] * gu[..., I:]).reshape(-1, I)
    return _combine(m, _gmm(h, m.w_dn, offs).view(-1, b, d))


def _experts_bwd(m: MoE, g: torch.Tensor) -> torch.Tensor:
    """``_experts_fwd``'s transpose (the router's weight scales each pair's output either side)."""
    b, N, d = g.shape
    I = m.cg.shape[-1]
    offs = m.offs * b
    if kernels is not None and g.is_cuda:
        h = kernels.moe_up(m.pos, m.offs, m.cg, m.cu, g, m.w_dn, jvp=False)
    else:
        gp = _gmm(g.transpose(0, 1)[m.pos].reshape(-1, d), m.w_dn.transpose(1, 2), offs).view(-1, b, I)
        h = torch.cat((m.cg[:, None] * gp, m.cu[:, None] * gp), -1).reshape(-1, 2 * I)
    return _combine(m, _gmm(h, m.w_gu.transpose(1, 2), offs).view(-1, b, d))


def _combine(m: MoE, y: torch.Tensor) -> torch.Tensor:
    """Pairs' outputs (``[M, b, d]``, expert order) to rows: ``Σ_slot w · y``, ``[b, N, d]`` fp32 (a
    gather, fused with the sum, where scattering into rows would take atomic adds;
    ``kernels.moe_combine`` on CUDA)."""
    if kernels is not None and y.is_cuda:
        return kernels.moe_combine(m.inv, m.slot_w, y)
    return (y[m.inv] * m.slot_w[..., None, None]).sum(1).transpose(0, 1)


def _moe_jvp(m: MoE, xn: torch.Tensor) -> torch.Tensor:
    c = None
    if m.rx is not None:
        xn, c = xn[..., :-1], xn[..., -1:].float()  # [b, N, 1]
    b, N, d = xn.shape
    out = _experts_fwd(m, xn)
    # the router's softmax: over the chosen experts, or (p_all) over all of them, at the chosen ones
    dl = F.linear(xn, m.w_r).float()  # [b, N, E]
    if c is not None:
        dl = dl - c * m.ru
    ds = dl.gather(-1, m.idx.expand(b, -1, -1))  # [b, N, k]
    mean = (m.slot_w * ds if m.p_all is None else m.p_all * dl).sum(-1, keepdim=True)
    dw = m.slot_w * (ds - mean)
    out = out + torch.einsum("bnk,nkd->bnd", dw, m.eo)
    if m.sh is not None:  # the shared expert, behind its gate (a one-expert router)
        wg, wu, wd, scg, scu = m.sh
        out = out + m.sg * F.linear(scg * F.linear(xn, wg) + scu * F.linear(xn, wu), wd).float()
        if m.ws is not None:
            ds_g = F.linear(xn, m.ws).float()
            if c is not None:
                ds_g = ds_g - c * m.su
            out = out + m.dsg * ds_g * m.so
    return out


def _moe_vjp(m: MoE, G: torch.Tensor) -> torch.Tensor:
    dt = m.w_gu.dtype
    b, N, d = G.shape
    gw = m.slot_w * torch.einsum("bnd,nkd->bnk", G, m.eo)  # the router's softmax (_moe_jvp)
    gl = torch.zeros(b, N, m.w_r.shape[0], device=G.device).scatter_add(
        -1, m.idx.expand(b, -1, -1), gw if m.p_all is not None else gw - m.slot_w * gw.sum(-1, keepdim=True))
    if m.p_all is not None:
        gl = gl - m.p_all * gw.sum(-1, keepdim=True)
    gx = (gl.to(dt) @ m.w_r).float()
    e = None if m.rx is None else -(gl * m.ru).sum(-1, keepdim=True)  # [b, N, 1]
    if m.sh is not None:
        wg, wu, wd, scg, scu = m.sh
        gp = (m.sg * G).to(dt) @ wd
        gx = gx + ((scg * gp) @ wg + (scu * gp) @ wu).float()
        if m.ws is not None:
            gs = m.dsg * (G * m.so).sum(-1, keepdim=True)  # [b, N, 1]
            gx = gx + (gs.to(dt) @ m.ws).float()
            if e is not None:
                e = e - gs * m.su
    gx = gx + _experts_bwd(m, G.to(dt))
    return gx if e is None else torch.cat((gx, e), -1)

