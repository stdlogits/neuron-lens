"""Softmax attention RelP linear map, primal, JVP, and VJP."""
import inspect

import torch
import torch.nn.functional as F

from neuron_lens.estimator.layers.norms import (
    Attention, _f32, _lin, _lin8, _norm_jvp, _norm_vjp, _normed, _out_proj, _qk_jvp, _qk_normed, _qk_vjp, _rope,
    attention, gate_in_q, gate_proj, is_centred, is_gated, kernels, norm_weight,
)


def _attention(at, x, cos, sin, mask, S: int, exact: bool):
    """A softmax-attention mixer over a document, in fp32; its output ``[T, d]`` and map (in the model's dtype)."""
    T = x.shape[0]
    tp = mask.shape[1]
    wo = _out_proj(at)
    dt = wo.weight.dtype
    fused = getattr(at, "query_key_value", None)
    gated, wv = is_gated(at), None
    wq = None if fused is not None else at.q_proj.weight
    if fused is not None:  # GPT-NeoX: per head the query, key and value rows, no grouping
        hd, g = at.head_size, 1
        hk = fused.weight.shape[0] // (3 * hd)
        q, k, v = _f32(x, fused).view(T, hk, 3, hd).unbind(2)
    else:
        hd, g = at.head_dim, at.num_key_value_groups
        hk = at.k_proj.weight.shape[0] // hd
        if gated and exact:
            raise ValueError("true derivatives are not written out for gated attention")
        qp = _f32(x, at.q_proj)
        if gate_in_q(at):
            qp = qp.view(T, hk * g, 2 * hd)
            q, gate = qp[..., :hd], qp[..., hd:].reshape(T, -1)
        else:
            q = qp.view(T, hk * g, hd)
            if gated:  # its own projection (Olmicro): the map takes it as Qwen3.5's, its rows after each head's query's
                gate = _f32(x, gate_proj(at))
                wq = torch.cat((at.q_proj.weight.view(hk * g, hd, -1), gate_proj(at).weight.view(hk * g, hd, -1)), 1).reshape(-1, at.q_proj.weight.shape[-1])
        k = _f32(x, at.k_proj).view(T, hk, hd)
        wv = getattr(at, "v_proj", None)
        v = k if wv is None else _f32(x, wv).view(T, hk, hd)
    ks = getattr(at, "key_shift_dims", 0)
    if ks:
        k = torch.cat((F.pad(k[:-1, :, :ks], (0, 0, 0, 0, 1, 0)), k[:, :, ks:]), -1)
    q_silu_d = k_silu_d = None
    if getattr(at, "qk_silu", False):
        q_silu_d, k_silu_d = torch.sigmoid(q[S:]), torch.sigmoid(k[S:])
        q, k = F.silu(q), F.silu(k)
    qn_, kn_, vn_ = (getattr(at, n, None) for n in ("q_norm", "k_norm", "v_norm"))
    qn, rq, q = _qk_normed(qn_, q)
    kn, rk, k = _qk_normed(kn_, k)
    vn, rv = (v, None) if vn_ is None else _normed(vn_, v)
    B_p = getattr(at, "qk_bilinear", None)
    B_f = None if B_p is None else B_p.float()
    if B_f is not None:
        qn = torch.einsum("thk,hke->the", qn, B_f)
    cos, sin = cos.float(), sin.float()
    qr = _rope(qn, cos, sin).transpose(0, 1).reshape(hk, g, T, hd)
    kt, vt = _rope(kn, cos, sin).transpose(0, 1), vn.transpose(0, 1)  # [Hk, T, hd]
    pad = lambda t: F.pad(t, (0, 0, 0, tp - T))  # to [Hk, Tp, hd]
    kc, vc = pad(kt - kt.mean(1, keepdim=True)), pad(vt - vt.mean(1, keepdim=True))
    scores = (qr @ kc[:, None].mT) * at.scaling + mask
    pb = getattr(at, "pos_bias", None)
    if pb is not None:
        scores = scores + F.pad(pb[:, :T, :T].float().view(hk, g, T, T), (0, tp - T))
    p = torch.softmax(scores, -1)
    o = (p @ pad(vt)[:, None]).reshape(hk * g, T, hd).transpose(0, 1).reshape(T, -1)
    sg = torch.sigmoid(gate) if gated else None
    out = _f32(o if sg is None else o * sg, wo)
    part = lambda t: None if t is None else t[S:]
    _nw = lambda norm: None if norm is None else (
        torch.ones(hd, device=x.device) if norm_weight(norm) is None else norm_weight(norm).float()
    )
    m = Attention(wq=wq, wk=None if fused is not None else at.k_proj.weight,
                  wv=None if wv is None else wv.weight, wqkv=None if fused is None else fused.weight,
                  wo=wo.weight,
                  q=None if rq is None else q[S:].float(), rq=part(rq),
                  wqn=_nw(qn_),
                  k=None if rk is None else k[S:].float(), rk=part(rk),
                  wkn=_nw(kn_),
                  v=None if rv is None else v[S:].float(), rv=part(rv),
                  cos=cos[S:].float(), sin=sin[S:].float(),
                  qr=qr[:, :, S:].reshape(hk, -1, hd).to(dt), kr=pad(kt).to(dt), vn=pad(vt).to(dt),
                  kc=kc.to(dt), vc=vc.to(dt), p=p[:, :, S:].reshape(hk, -1, tp).to(dt),
                  o=None if sg is None else o[S:], sg=part(sg),
                  dsg=None if sg is None else sg[S:] * (1 - sg[S:]), scale=float(at.scaling), s0=S,
                  key_shift=ks, p_valid=p[:, :, S:, S:T].reshape(hk, -1, T - S).to(dt).contiguous(),
                  q_silu_d=q_silu_d, k_silu_d=k_silu_d, B=B_f)
    return out, m


def _scores_norm(m: Attention, norm, h: torch.Tensor, r: torch.Tensor, S: int) -> Attention:
    """The scores' input norm (module docstring): its true derivative is the LN rule's map less a rank-one part per
    position, ``u (x · dx) / d`` with ``u = a x r²`` (``x`` the centred input, ``a`` the scale times ``r``), so
    un-normed queries/keys (without q/k norms) and/or gated attention's output gate lose ``W u · (x · dx / d)``."""
    w = norm_weight(norm)
    x = h[S:].float()
    if is_centred(norm):
        x = x - x.mean(-1, keepdim=True)
    rr = r[S:].float()
    u = (1 if w is None else w.float()) * x * rr
    rx = x * rr.square()
    N, hk, _, hd = len(x), m.qr.shape[0], m.qr.shape[1], m.qr.shape[2]
    qu = ku = gu = None
    if m.wqn is None:
        if m.wqkv is not None:
            qu, ku = F.linear(u, m.wqkv.float()).view(N, hk, 3, hd)[:, :, :2].unbind(2)
        elif m.sg is None:
            qu, ku = F.linear(u, m.wq.float()).view(N, -1, hd), F.linear(u, m.wk.float()).view(N, hk, hd)
        else:
            qgu = F.linear(u, m.wq.float()).view(N, -1, 2 * hd)
            qu, gu = qgu[..., :hd], qgu[..., hd:].reshape(N, -1)
            ku = F.linear(u, m.wk.float()).view(N, hk, hd)
    elif m.sg is not None:
        gu = F.linear(u, m.wq.float()).view(N, -1, 2 * hd)[..., hd:].reshape(N, -1)
    return m._replace(rx=rx, qu=qu, ku=ku, gu=gu)


def attention_map(model, i: int, x: torch.Tensor) -> Attention:
    """Layer ``i``'s attention over a whole document, ``x`` ``[T, d]`` its normalized input, every position a
    query: for reading what a head did at one position (``sources.HeadSources``)."""
    T, dev, at = x.shape[0], x.device, attention(model.layers[i])
    tp = -(-T // 8) * 8
    mask = torch.full((T, tp), float("-inf"), device=dev).triu(1)
    window = getattr(at, "sliding_window", None)
    if window is not None:
        mask = mask.masked_fill(torch.arange(tp, device=dev)[None] <= torch.arange(T, device=dev)[:, None] - window, float("-inf"))
    rot = getattr(model, "rotary_emb", None)
    if rot is None:  # no RoPE (Olmo Hybrid)
        c = s = x.new_ones(1, T, 0)
    else:
        typed = "layer_type" in inspect.signature(rot.forward).parameters  # Gemma 4, OLMo 3: one table per layer type
        c, s = rot(x[None], torch.arange(T, device=dev)[None], *((model.config.layer_types[i],) if typed else ()))
    return _attention(at, x, c[0, :, None], s[0, :, None], mask, 0, False)[1]



def _attn_jvp(m: Attention, xn: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None,
              c: torch.Tensor | None = None) -> torch.Tensor:
    """Tangents at the mixer's (normed) input to tangents at its output, ``[b, N, d]`` fp32. Where the scores read the
    input norm's true derivative (``m.rx``), ``c`` carries ``x · dx / d`` (or, if omitted, the last channel of ``xn``)."""
    dt = m.wo.dtype
    if m.rx is not None and c is None:
        xn, c = xn[..., :-1], xn[..., -1:].float()  # [b, N, 1]
    b, N, _ = xn.shape
    hk, gn, hd = m.qr.shape
    g = gn // N
    w8 = (lambda name: None if fp8_w is None else fp8_w.get(name))
    x8, sx = (kernels.sr_fp8_quant(xn, seed) if fp8_w is not None else (None, None))
    if m.wqkv is not None:  # one fused projection, g = 1
        dq, dk, dv = (_lin8(x8, sx, fp8_w["wqkv"], dt) if fp8_w is not None else F.linear(xn, m.wqkv)).view(b, N, hk, 3, hd).float().unbind(3)
    else:
        qp = _lin8(x8, sx, fp8_w["wq"], dt) if fp8_w is not None else F.linear(xn, m.wq)
        if m.sg is None:
            dq = qp.view(b, N, hk * g, hd).float()
        else:
            qp = qp.view(b, N, hk * g, 2 * hd)
            dq, dgate = qp[..., :hd].float(), qp[..., hd:].reshape(b, N, -1).float()
        dk = (_lin8(x8, sx, fp8_w["wk"], dt) if fp8_w is not None else F.linear(xn, m.wk)).view(b, N, hk, hd).float()
        dv = dk if m.wv is None else (_lin8(x8, sx, fp8_w["wv"], dt) if fp8_w is not None else F.linear(xn, m.wv)).view(b, N, hk, hd).float()
    if c is not None:  # the scores' input norm's radial part (_scores_norm)
        if m.qu is not None:
            dq, dk = dq - c[..., None] * m.qu, dk - c[..., None] * m.ku
        if m.gu is not None:
            dgate = dgate - c * m.gu
    if m.key_shift:
        dk = torch.cat((F.pad(dk[:, :-1, :, :m.key_shift], (0, 0, 0, 0, 1, 0)), dk[:, :, :, m.key_shift:]), -1)
    if m.q_silu_d is not None:
        dq = dq * m.q_silu_d
    if m.wqn is not None:
        dq = _qk_jvp(dq, m.q, m.rq, m.wqn)
    if m.B is not None:
        dq = torch.einsum("bnhk,hke->bnhe", dq, m.B)
    dq = _rope(dq, m.cos, m.sin).to(dt).view(b, N, hk, g, hd).permute(2, 0, 3, 1, 4).reshape(hk, b * gn, hd)
    if m.k_silu_d is not None:
        dk = dk * m.k_silu_d
    if m.wkn is not None:
        dk = _qk_jvp(dk, m.k, m.rk, m.wkn)
    dk = _rope(dk, m.cos, m.sin)
    if m.rv is not None:
        dv = _norm_jvp(dv, m.v, m.rv, 1.0)
    dk_t = dk.to(dt).permute(2, 3, 0, 1).reshape(hk, hd, b * N)  # [Hk, hd, b·N]
    dv_t = dv.to(dt).permute(2, 1, 0, 3).reshape(hk, N, b * hd)  # [Hk, N, b·hd]
    keys = slice(m.s0, m.s0 + N)  # the valid positions, as keys
    tp = m.kr.shape[1]
    pv = m.p[..., keys] if m.p_valid is None else m.p_valid
    # Hk-batched BMMs: one huge GEMM per KV head across all b tangents; in-place slice add avoids a full-tp pad alloc
    ds = torch.bmm(dq, m.kc.mT).view(hk, b, gn, tp).float()
    ds[..., keys] += torch.bmm(m.qr, dk_t).view(hk, gn, b, N).transpose(1, 2).float()
    p = m.p[:, None]
    dp = (p * m.scale * (ds - (p * ds).sum(-1, keepdim=True))).to(dt)
    do = (torch.bmm(dp.reshape(hk, b * gn, tp), m.vc).view(hk, b, gn, hd)
          + torch.bmm(pv, dv_t).view(hk, gn, b, hd).transpose(1, 2))
    do = do.view(hk, b, g, N, hd).permute(1, 3, 0, 2, 4).reshape(b, N, -1)
    if m.sg is not None:  # the output gate, true product rule
        do = do.float() * m.sg + m.o * m.dsg * dgate
    return _lin(do.to(dt), m.wo, w8("wo"), seed).float()


def _attn_vjp(m: Attention, G: torch.Tensor, fp8_w: dict | None = None, seed: torch.Tensor | None = None,
              split_rx: bool = False):
    """Cotangents at the mixer's output to cotangents at its (normed) input; where ``m.rx``, returns ``(gx, e)``
    when ``split_rx=True`` (avoiding a full ``[b, N, d+1]`` concat copy) else concatenated ``[b, N, d+1]``."""
    dt = m.wo.dtype
    b, N, _ = G.shape
    hk, gn, hd = m.qr.shape
    g = gn // N
    w8 = (lambda name: None if fp8_w is None else fp8_w.get(name))
    gy = _lin(G.to(dt), m.wo.T, w8("wo_t"), seed)  # [b, N, Hq·hd]
    if m.sg is not None:
        gy = gy.float()
        ggate = gy * m.o * m.dsg
        gy = gy * m.sg
    go = gy.to(dt).view(b, N, hk, g, hd).permute(2, 0, 3, 1, 4).reshape(hk, b * gn, hd)
    keys = slice(m.s0, m.s0 + N)
    tp = m.kr.shape[1]
    pv = m.p[..., keys] if m.p_valid is None else m.p_valid
    gp = torch.bmm(go, m.vc.mT).view(hk, b, gn, tp).float()  # [Hk, b, g·N, Tp]
    p = m.p[:, None]
    gs = (p * (gp - (p * gp).sum(-1, keepdim=True)) * m.scale).to(dt)
    gq = torch.bmm(gs.reshape(hk, b * gn, tp), m.kc).view(hk, b, g, N, hd).permute(1, 3, 0, 2, 4).reshape(b, N, hk * g, hd)
    gs_k = gs[..., keys].transpose(2, 3).reshape(hk, b * N, gn)
    gk = torch.bmm(gs_k, m.qr).view(hk, b, N, hd).permute(1, 2, 0, 3)  # [b, N, Hk, hd]
    go_t = go.view(hk, b, gn, hd).transpose(1, 2).reshape(hk, gn, b * hd)
    gv = torch.bmm(pv.mT, go_t).view(hk, N, b, hd).permute(2, 1, 0, 3).float()
    gq = _rope(gq.float(), m.cos, -m.sin)
    if m.B is not None:
        gq = torch.einsum("bnhe,hke->bnhk", gq, m.B)
    if m.wqn is not None:
        gq = _qk_vjp(gq, m.q, m.rq, m.wqn)
    if m.q_silu_d is not None:
        gq = gq * m.q_silu_d
    gk = _rope(gk.float(), m.cos, -m.sin)
    if m.wkn is not None:
        gk = _qk_vjp(gk, m.k, m.rk, m.wkn)
    if m.k_silu_d is not None:
        gk = gk * m.k_silu_d
    if m.key_shift:
        gk = torch.cat((F.pad(gk[:, 1:, :, :m.key_shift], (0, 0, 0, 0, 0, 1)), gk[:, :, :, m.key_shift:]), -1)
    if m.rv is not None:
        gv = _norm_vjp(gv, m.v, m.rv, 1.0)
    e = None
    if m.rx is not None:
        e = -(ggate * m.gu).sum(-1, keepdim=True) if m.qu is None else \
            -((gq * m.qu).sum((-2, -1)) + (gk * m.ku).sum((-2, -1)))[..., None]
        if m.qu is not None and m.gu is not None:
            e = e - (ggate * m.gu).sum(-1, keepdim=True)
    if m.wqkv is not None:  # the fused projection's rows: per head the query, key, value
        gx = _lin(torch.stack((gq, gk, gv), 3).to(dt).reshape(b, N, -1), m.wqkv.T, w8("wqkv_t"), seed).float()
    else:
        if m.sg is not None:
            gq = torch.cat((gq, ggate.view(b, N, hk * g, hd)), -1)
        gx = _lin(gq.to(dt).reshape(b, N, -1), m.wq.T, w8("wq_t"), seed).float()
        if m.wv is None:  # the value is the raw key: both cotangents reach k_proj
            gx = gx + _lin((gk + gv).to(dt).reshape(b, N, -1), m.wk.T, w8("wk_t"), seed).float()
        else:
            gx = gx + _lin(gk.to(dt).reshape(b, N, -1), m.wk.T, w8("wk_t"), seed).float() \
                + _lin(gv.to(dt).reshape(b, N, -1), m.wv.T, w8("wv_t"), seed).float()
    if split_rx:
        return gx, e
    return gx if e is None else torch.cat((gx, e), -1)


# --------------------------------------------------------------------------- Gated DeltaNet

