"""Attention-head circuits as token maps (findings §10).

A head ``h`` of layer ``L`` reads the normed residual at layer ``L − 1``'s output and writes into
layer ``L``'s MLP input (in a parallel block, GPT-NeoX's, into layer ``L``'s output: ``mid`` becomes ``out``
below, ``lenses.head_write_lens``). Reading a token ``v`` there means its S-lens footprint
``X_v = K^out_{L−1}(e_v − ē)`` (the centred embedding at L0); a token ``u`` in the write means the
R-lens direction ``J^{mid⊤}_L γ_f u_u`` (``ov_R``) or the S-lens footprint ``K^mid_L(e_u − ē)``
(``ov_S``). A token map ``M = A Bᵀ`` over the vocabulary is never built: its rows and columns are
read from the 128-dimensional factors.
"""
import torch

from relp.layers import _rotate_half


_HEAD_SCRATCH_BYTES = 64 * 2**20  # 64 MiB scratch ceiling per V-chunk in own_token_z / copy_score


def own_token_z(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """``[V, H]``: each token's z in its own column of each head's map ``M[u, v] = A_u · B_v``
    (``A``, ``B``: ``[V, H, k]``), ``(M[v, v] − mean_u M[u, v]) / std_u M[u, v]``, from the mean and
    covariance of ``A``'s rows. Processes one head and bounded ``V``-chunks at a time so peak scratch
    stays ``<= 64 MiB`` without materializing a full ``[H, k, V]`` contiguous copy."""
    V, H, k = A.shape
    out = torch.empty((V, H), device=A.device, dtype=A.dtype)
    if V == 0 or H == 0:
        return out
    vc = max(1, _HEAD_SCRATCH_BYTES // max(1, k * A.element_size()))
    for h in range(H):
        ah_all = A[:, h, :]
        bh_all = B[:, h, :]
        abar = ah_all.mean(0)
        cov = torch.zeros((k, k), device=A.device, dtype=A.dtype)
        for v0 in range(0, V, vc):
            v1 = min(v0 + vc, V)
            ac = ah_all[v0:v1].clone(memory_format=torch.contiguous_format)
            ac.sub_(abar)
            cov.addmm_(ac.T, ac)
            del ac
        cov.div_(V)
        for v0 in range(0, V, vc):
            v1 = min(v0 + vc, V)
            ah = ah_all[v0:v1]
            bh = bh_all[v0:v1]
            bc = bh @ cov
            bc.mul_(bh)
            var = bc.sum(-1)
            del bc
            ab = ah * bh
            num = ab.sum(-1) - bh @ abar
            del ab
            out[v0:v1, h] = num / var.clamp_min(1e-30).sqrt()
        del cov
    return out


def copy_score(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """``[H]``: Elhage et al.'s copying score ``Σλ / Σ|λ|`` of each head's map ``A Bᵀ``, from the
    eigenvalues of ``Bᵀ A`` (``k × k``), which are its nonzero ones: +1 copies, −1 suppresses."""
    V, H, k = A.shape
    if H == 0:
        return torch.empty(0, dtype=torch.float32)
    vc = max(1, _HEAD_SCRATCH_BYTES // max(1, k * 4))
    ba = torch.zeros((H, k, k), device=A.device, dtype=torch.float32)
    for h in range(H):
        ah_all = A[:, h, :]
        bh_all = B[:, h, :]
        for v0 in range(0, V, vc):
            v1 = min(v0 + vc, V)
            ba[h].addmm_(bh_all[v0:v1].float().T, ah_all[v0:v1].float())
    lam = torch.linalg.eigvals(ba.cpu().double())
    return (lam.real.sum(-1) / lam.abs().sum(-1)).float()


def rope_mean(offsets: torch.Tensor, inv_freq: torch.Tensor, hd: int | None = None,
              attn_scale: float = 1.0) -> torch.Tensor:
    """``[H, hd, hd]``: RoPE's relative rotation averaged over each head's attention by offset
    (``offsets`` ``[H, T]``, normalized per head; zero-sum rows fall back to the identity), so that a logit
    is ``q̃ᵀ R̄ k̃``. RoPE on the first ``2·len(inv_freq)`` dims of a head of ``hd`` (GPT-NeoX's quarter): the
    identity on the rest. ``attn_scale`` scales the rotary block by ``attn_scale²`` (e.g. OLMo 3 YaRN)."""
    rd = 2 * len(inv_freq)
    hd = hd or rd
    tot = offsets.sum(-1, keepdim=True)
    probs = offsets / tot.clamp_min(1e-30)
    ang = torch.cat([inv_freq, inv_freq, inv_freq.new_zeros(hd - rd)]).to(probs)
    rot = torch.arange(offsets.shape[1], device=offsets.device)[:, None] * ang  # [T, hd]
    c, s = probs @ rot.cos(), probs @ rot.sin()
    P = torch.zeros(hd, hd, device=offsets.device, dtype=probs.dtype)
    P[:rd, :rd] = _rotate_half(torch.eye(rd, device=offsets.device, dtype=probs.dtype)).T  # P x = rotate_half(x) on the rotated dims
    R = torch.diag_embed(c) - torch.diag_embed(s) @ P
    if attn_scale != 1.0 and rd > 0:
        R[:, :rd, :rd] = R[:, :rd, :rd] * (attn_scale * attn_scale)
    zero = ~(tot.squeeze(-1) > 0)
    if zero.any():
        eye = torch.eye(hd, device=offsets.device, dtype=R.dtype)
        if attn_scale != 1.0 and rd > 0:
            eye[:rd, :rd] *= (attn_scale * attn_scale)
        R = torch.where(zero[:, None, None], eye, R)
    return R


def norm_derivative(weight: torch.Tensor, r: torch.Tensor, m: torch.Tensor, n: torch.Tensor,
                    width: int | None = None) -> torch.Tensor:
    """``[heads, hd, hd]``: the true derivative of a q/k RMSNorm (and the input norm's scaling),
    averaged over positions: ``diag(w)(E[r/ρ] I − E[r³ x xᵀ/ρ] / D)`` from the sums ``r``
    ``[heads]`` and ``m`` ``[heads, hd, hd]`` over ``n`` positions, ``w`` the scale (``[hd]``, or per head
    ``[heads, hd]``) and ``D`` the width the norm spans (``hd``; OLMo's whole projection, whose derivative this is
    each head's block of, the head read through its own query or key)."""
    hd = m.shape[-1]
    eye = torch.eye(hd, device=m.device)
    return weight[..., :, None] * (r[:, None, None] * eye - m / (width or hd)) / n


def _sym_sqrt(G: torch.Tensor) -> torch.Tensor:
    """Symmetric PSD square root ``L`` (``L @ L.mT == G``) for batched ``[..., r, r]`` matrices."""
    # CPU fp64 LAPACK dsyevd: cuSOLVER's batched fp32 Jacobi solver fails to converge on rank-deficient
    # Gram matrices with repeated exact zero eigenvalues (e.g. OLMo 3's zeroed q_norm coordinates).
    Gs = 0.5 * (G + G.mT)
    evals, evecs = torch.linalg.eigh(Gs.cpu().double())
    L = (evecs * evals.clamp_min(0).sqrt().unsqueeze(-2)) @ evecs.mT
    return L.to(device=G.device, dtype=torch.float32)


def operators(model_id: str, lay, st: dict | None, extra: dict | None, dev) -> dict[str, torch.Tensor]:
    """Effective factored head operators for layer ``lay``, all gauge-invariant and GQA-distinct:

    - ``src`` ``[H, d, hd]``: head write factor ``O_h (V_h S_in^2 V_hᵀ)^½`` (residual vector coords);
    - ``v`` ``[H, hd, d]``: value-receiver factor ``(O_hᵀ S_w^-2 O_h)^½ V_h`` (residual covector coords);
    - ``q`` ``[H, kd, d]``: query-receiver factor ``(K_h S_in^2 K_hᵀ)^½ Q_h`` (residual covector coords);
    - ``k`` ``[H, kd, d]``: key-receiver factor ``(Q_h S_in^2 Q_hᵀ)^½ K_h`` (residual covector coords).

    With ``st`` and ``extra`` from ``06_activations.py``, includes ``v_norm`` / ``q_norm`` / ``k_norm``
    true derivatives (or GPT-NeoX's input-norm derivative), average RoPE rotation, gated-attention
    output gates, and DeltaNet SiLU ratios. Without ``st``, falls back to pure checkpoint weights."""
    from neuron_lens.estimator import metric
    from neuron_lens.models import geometry, projections
    Hl, kvh, hd, kd = lay.q_heads, lay.kv_heads, lay.head_dim, lay.kd
    if st is not None:
        qk = weights(model_id, lay, st, dev)
        n_q, n_k = float(st["n_q"]), float(st["n_k"])
    else:
        qk = projections.qk(model_id, lay, dev)
        qk["Wv"], qk["Wo"] = projections.ov(model_id, lay, dev)
        n_q = n_k = None
    s2_in = metric.s2(model_id, "in", lay.index, dev)
    s2_w = metric.s2(model_id, "out" if geometry.parallel(model_id) else "mid", lay.index, dev)
    Wv = qk["Wv"].view(lay.v_heads, hd, -1)
    if st is not None and "v_r" in st and float(st["v_r"][lay.index, :kvh].abs().sum()) > 0:
        Av = norm_derivative(torch.ones(hd, device=dev), st["v_r"][lay.index, :kvh].float().to(dev),
                             st["v_m"][lay.index, :kvh, :hd, :hd].float().to(dev), n_k)
        Wv = torch.einsum("gij,gjd->gid", Av, Wv)
    V = Wv.repeat_interleave(Hl // lay.v_heads, dim=0)  # [H, hd, d]
    O = qk["Wo"].view(-1, Hl, hd).permute(1, 0, 2)  # [H, d, hd]
    Vs = metric.whiten_cov(V, s2_in)
    src = O @ _sym_sqrt(Vs @ Vs.mT)
    Os = metric.whiten_vec(O, s2_w, dim=1)
    R_v = _sym_sqrt(Os.mT @ Os) @ V
    Wq, Wk = qk["Wq"].view(Hl, kd, -1), qk["Wk"].view(kvh, kd, -1)
    if st is not None:
        if qk["q_norm"] is None:
            d = Wq.shape[-1]
            An = torch.eye(d, device=dev) - st["in_m"][lay.index].float().to(dev) / (d * float(st["in_r"][lay.index]))
            Q = Wq @ An
            K = (Wk @ An).repeat_interleave(Hl // kvh, dim=0)
        else:
            Aq = norm_derivative(qk["q_norm"], st["q_r"][lay.index, :Hl].float().to(dev),
                                 st["q_m"][lay.index, :Hl, :kd, :kd].float().to(dev), n_q, qk["q_width"])
            Ak = norm_derivative(qk["k_norm"], st["k_r"][lay.index, :kvh].float().to(dev),
                                 st["k_m"][lay.index, :kvh, :kd, :kd].float().to(dev), n_k, qk["k_width"])
            Q = torch.einsum("hij,hjd->hid", Aq, Wq)
            K = torch.einsum("gij,gjd->gid", Ak, Wk).repeat_interleave(Hl // kvh, dim=0)
        inv = geometry.layer_inv_freq(extra["inv_freq"], model_id, lay.index) if extra is not None else None
        if inv is not None:
            off = st["offset"][lay.index, :Hl].float().to(dev)
            Rbar = rope_mean(off, inv.to(dev), kd, attn_scale=geometry.layer_rope_attn_scale(model_id, lay.index))
            K = torch.einsum("hij,hjd->hid", Rbar, K)
    else:
        Q = Wq
        K = Wk.repeat_interleave(Hl // kvh, dim=0)
    if qk.get("B") is not None:
        B_h = qk["B"].to(dev)
        if B_h.shape[0] != Hl:
            B_h = B_h.repeat_interleave(Hl // B_h.shape[0], dim=0)
        K = torch.einsum("hij,hjd->hid", B_h, K)
    Ks = metric.whiten_cov(K, s2_in)
    Qs = metric.whiten_cov(Q, s2_in)
    R_q = _sym_sqrt(Ks @ Ks.mT) @ Q
    R_k = _sym_sqrt(Qs @ Qs.mT) @ K
    return {"src": src, "v": R_v, "q": R_q, "k": R_k}


def weights(model_id: str, lay, st: dict, dev) -> dict:
    """A layer's head circuits' weights as the reads take them: ``projections.qk``'s (``Wq``, ``Wk``, ``bq``, the q/k norms) and
    ``projections.ov``'s (``Wv``, ``Wo``), with the factors ``06_activations.py``'s sums ``st`` give, averaged over positions: a
    Gated DeltaNet's SiLU ratio ``σ(c)`` per channel after its convolution (the identity rule's; on the queries at the
    queries, on the keys and values at the keys), and an output gate's per channel on ``W_O`` (gated attention's
    ``σ(gate)``, a DeltaNet's output norm's scale and ``silu(z)``), at the queries."""
    from neuron_lens.models import projections
    out = projections.qk(model_id, lay, dev)
    out["Wv"], out["Wo"] = projections.ov(model_id, lay, dev)
    n_q, n_k = float(st["n_q"]), float(st["n_k"])
    H, kvh, hd, kd = lay.q_heads, lay.kv_heads, lay.head_dim, lay.kd
    if lay.deltanet:
        sig = st["sig"][lay.index].float().to(dev)
        sq, sk, sv = sig[:kvh * kd] / n_q, sig[kvh * kd:2 * kvh * kd] / n_k, sig[2 * kvh * kd:2 * kvh * kd + H * hd] / n_k
        out["Wq"] = out["Wq"] * sq.view(kvh, kd).repeat_interleave(H // kvh, 0).flatten()[:, None]
        out["Wk"], out["Wv"] = out["Wk"] * sk[:, None], out["Wv"] * sv[:, None]
        # Orient DeltaNet heads by their empirical sign of A (for W_O) and q·k (for W_Q), removing the q→−q, W_O→−W_O
        # gauge ambiguity so copy/suppress and QK self-similarity signs match softmax heads.
        qk_sgn = torch.where(st["qk_sign"][lay.index, :H].to(dev) < 0, -1.0, 1.0)
        out["Wq"] = out["Wq"] * qk_sgn.repeat_interleave(kd)[:, None]
        a_sgn = torch.where(st["a_sign"][lay.index, :H].to(dev) < 0, -1.0, 1.0)
        out["Wo"] = out["Wo"] * a_sgn.repeat_interleave(hd)
    elif (lay.qk_silu and "sig" in st and lay.index < st["sig"].shape[0]
          and st["sig"].shape[1] >= (H + kvh) * kd and float(st["sig"][lay.index, :(H + kvh) * kd].abs().sum()) > 0):
        sig = st["sig"][lay.index].float().to(dev)
        sq, sk = sig[:H * kd] / n_q, sig[H * kd:H * kd + kvh * kd] / n_k
        out["Wq"], out["Wk"] = out["Wq"] * sq[:, None], out["Wk"] * sk[:, None]
    if lay.gated:
        out["Wo"] = out["Wo"] * (st["og"][lay.index, :H, :hd].float().to(dev) / n_q).flatten()
    return out
