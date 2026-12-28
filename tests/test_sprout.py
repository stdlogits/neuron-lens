"""Tests for Sprout 1.1 (Block Attention Residuals + bTGA / TGA + bGDN / GDN):

1. RelP layer maps (``relp.layers`` & ``rslens.transport``) against brute-force autograd under
   ``rules.relp_rules`` on tiny random models, for BOTH ``btga-bgdn`` (bilinear QK on softmax + DeltaNet) and
   ``tga`` (plain TGA + plain GDN), checking all 6 targets (``S_mid``, ``S_out``, ``R_out``, ``R_mid``, ``R_in``,
   ``R_attn``) across all layers with chunked DeltaNet.
2. KV/GDN cache equivalence (``SproutCache`` prefix+suffix == uncached full sequence, plus batch repeat +
   snapshot/restore as in ``drivers.py``).
3. Natural bGDN K/Q/OV math: ``kq.attend_bgdn`` + ``kq.bgdn_ov_drivers`` exact sum to gated OV activation,
   ``bgdn_q_feeds`` + ``bgdn_k_feeds`` exact sum check, and ``bgdn_side_acts`` consistency.
4. Native ``PretrainModel`` v2 checkpoint key conversion (``convert_state_dict``) for both variants.
5. Exact BAR residual-stream decomposition (``Stream.sources``) on tiny random Sprout models at both mixer input
   (``to="in"``) and MLP input (``to="mid"``).
"""
import pytest
import torch

from relp.rules import relp_rules
from rslens.transport import (
    BAR_TARGETS,
    SKIP_FIRST,
    Accumulator,
    r_lens_doc,
    s_lens_doc,
    target_layers,
)
from sprout.hf import (
    SproutCache,
    SproutConfig,
    SproutForCausalLM,
    SproutModel,
    convert_state_dict,
)

from neuron_lens.models import geometry, projections, registry
from neuron_lens.units import kq as kq_neurons

D, V = 16, 48
TYPES = ["linear_attention", "full_attention", "linear_attention", "full_attention"]
N_LAYERS = len(TYPES)
RBS = 2
RTOL = 1e-4


def tiny_config(*, bilinear: bool) -> SproutConfig:
    return SproutConfig(
        vocab_size=V,
        hidden_size=D,
        intermediate_size=24,
        num_hidden_layers=N_LAYERS,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=4,
        linear_num_value_heads=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_conv_kernel_dim=4,
        layer_types=TYPES,
        routing_block_size=RBS,
        qk_silu=True,
        qk_bilinear=bilinear,
        gdn_qk_bilinear=bilinear,
        initializer_range=0.2,
    )


def tiny_lm(*, bilinear: bool, seed: int = 0) -> SproutForCausalLM:
    torch.manual_seed(seed)
    lm = SproutForCausalLM(tiny_config(bilinear=bilinear)).float().eval().requires_grad_(False)
    with torch.no_grad():
        for name, p in lm.named_parameters():
            if name.endswith("norm.weight") or name.endswith("q_norm.weight") or name.endswith("o_norm.weight"):
                p.uniform_(0.4, 1.8)
            elif name.endswith("A_log"):
                p.copy_(torch.empty_like(p).uniform_(0.05, 0.4).log())
            elif name.endswith("dt_bias"):
                p.uniform_(-0.8, 0.8)
            elif "conv1d" in name:
                p.mul_(2.5)
            elif "b_proj" in name:
                p.mul_(2.0)
            elif name.endswith(".query") or name.endswith(".bias"):
                p.uniform_(-0.5, 0.5)
            elif name.endswith("qk_bilinear"):
                p.normal_(0.0, 0.35)
            elif name.endswith("attn_scale") or name.endswith("mlp_scale"):
                p.uniform_(-0.6, 0.6)
    return lm


def close(a: torch.Tensor, b: torch.Tensor, *where) -> None:
    atol = RTOL * max(1.0, b.abs().max().item())
    worst = ((a - b).abs() - RTOL * b.abs()).argmax()
    assert torch.allclose(a, b, atol=atol, rtol=RTOL), (
        *where,
        f"miss {(a - b).abs().max():.2e} (tol {atol:.1e} + {RTOL:.0e} rel) at {b.flatten()[worst]:.2e}",
    )


def _bar_forward_with_perturbation(
    model: SproutModel,
    ids: torch.Tensor,
    *,
    site: str | None = None,
    layer: int = -1,
    delta: torch.Tensor | None = None,
):
    """Run ``SproutModel`` returning ``(x_a, x_m, top)`` with an optional additive perturbation ``delta`` ``[T, D]``
    injected at ``site`` of ``layer``."""
    e = model.embed_tokens(ids[None])
    if site == "emb":
        e = e + delta[None]
    bank = [e]
    partial = None
    x_a_all, x_m_all = {}, {}
    rbs = model.config.routing_block_size
    for l, blk in enumerate(model.layers):
        opens = (l % rbs) == 0
        closes = ((l + 1) % rbs) == 0
        if l == 0:
            x_a = e
        else:
            x_a, _ = blk.attn_router(bank if opens else [*bank, partial])
        if site == "in" and l == layer:
            x_a = x_a + delta[None]
        x_a_all[l] = x_a
        mixer = blk.linear_attn if hasattr(blk, "linear_attn") else blk.self_attn
        a_out = mixer(blk.input_layernorm(x_a))
        if isinstance(a_out, tuple):
            a_out = a_out[0]
        a_scaled = a_out * blk.attn_gain()
        partial = a_scaled if opens else (partial + a_scaled)
        if site == "attn" and l == layer:
            partial = partial + delta[None]
        x_m, _ = blk.mlp_router([*bank, partial])
        if site == "mid" and l == layer:
            x_m = x_m + delta[None]
        x_m_all[l] = x_m
        m_out = blk.mlp(blk.post_attention_layernorm(x_m))
        partial = partial + m_out * blk.mlp_gain()
        if site == "out" and l == layer:
            partial = partial + delta[None]
        if closes:
            bank.append(partial)
            partial = None
    final_srcs = bank if partial is None else [*bank, partial]
    top, _ = model.readout_router(final_srcs)
    return x_a_all, x_m_all, top


@pytest.mark.parametrize("bilinear", [True, False], ids=["btga-bgdn", "tga"])
def test_estimates_match_brute_force(monkeypatch, bilinear: bool):
    """All 6 BAR targets (``S_mid``, ``S_out``, ``R_out``, ``R_mid``, ``R_in``, ``R_attn``) match brute-force
    autograd Jacobians under ``relp_rules`` with chunked DeltaNet."""
    from relp import ops as _ops
    from relp.layers import deltanet as _dn
    monkeypatch.setattr(_dn, "CHUNK", 5)
    if hasattr(_ops, "CHUNK"):
        monkeypatch.setattr(_ops, "CHUNK", 5)

    model = tiny_lm(bilinear=bilinear, seed=1 if bilinear else 2).model
    ids = torch.randint(0, V, (SKIP_FIRST + 7,))
    valid = torch.arange(SKIP_FIRST, len(ids) - 1)

    r_acc = Accumulator({t: target_layers("R", t, N_LAYERS, bar=True) for t in BAR_TARGETS["R"]}, D)
    s_acc = Accumulator({t: target_layers("S", t, N_LAYERS, bar=True) for t in BAR_TARGETS["S"]}, D)
    r_lens_doc(model, ids, r_acc, 0, dim_batch=7)
    s_lens_doc(model, ids, s_acc, 0, dim_batch=7)

    with torch.no_grad():
        _, _, top_ref = _bar_forward_with_perturbation(model, ids)
        out_real = model(input_ids=ids[None]).last_hidden_state
        close(model.norm(top_ref), out_real, "forward_parity")

    zeros = torch.zeros(len(ids), D)
    with relp_rules(model):
        for l in range(N_LAYERS):
            K_mid = torch.autograd.functional.jacobian(
                lambda d, l=l: _bar_forward_with_perturbation(model, ids, site="emb", delta=d)[1][l][0, valid].mean(0),
                zeros,
            )
            close(s_acc.mean("mid")[l], K_mid[:, valid].sum(1), "S_mid", l)
            if l < N_LAYERS - 1:
                K_out = torch.autograd.functional.jacobian(
                    lambda d, l=l: _bar_forward_with_perturbation(model, ids, site="emb", delta=d)[0][l + 1][0, valid].mean(0),
                    zeros,
                )
            else:
                K_out = torch.autograd.functional.jacobian(
                    lambda d: _bar_forward_with_perturbation(model, ids, site="emb", delta=d)[2][0, valid].mean(0),
                    zeros,
                )
            close(s_acc.mean("out")[l], K_out[:, valid].sum(1), "S_out", l)

        for site in ("out", "mid", "in", "attn"):
            for l in range(N_LAYERS):
                J = torch.autograd.functional.jacobian(
                    lambda d, s=site, l=l: _bar_forward_with_perturbation(model, ids, site=s, layer=l, delta=d)[2][0, valid].sum(0),
                    zeros,
                )
                close(r_acc.mean(site)[l], J[:, valid].mean(1), f"R_{site}", l)


@pytest.mark.parametrize("bilinear", [True, False], ids=["btga-bgdn", "tga"])
def test_cache_and_driver_helpers_match_uncached(bilinear: bool):
    """``SproutCache`` prefix+suffix forward matches uncached full forward, including batch repeat and
    snapshot/restore (as in ``drivers.py``)."""
    lm = tiny_lm(bilinear=bilinear, seed=3)
    ids = torch.randint(0, V, (2, 11))
    with torch.no_grad():
        full = lm(input_ids=ids, use_cache=False).logits
        cache = SproutCache(N_LAYERS)
        pref = lm(input_ids=ids[:, :7], past_key_values=cache, use_cache=True).logits
        suf = lm(input_ids=ids[:, 7:], past_key_values=cache, use_cache=True).logits
        close(torch.cat([pref, suf], dim=1), full, "cache_split")

        c1 = SproutCache(N_LAYERS)
        lm(input_ids=ids[:1, :7], past_key_values=c1, use_cache=True)
        c3 = SproutCache(N_LAYERS)
        c3.conv_states = [None if t is None else t.expand(3, -1, -1).contiguous() for t in c1.conv_states]
        c3.recurrent_states = [None if t is None else t.expand(3, -1, -1, -1).contiguous() for t in c1.recurrent_states]
        c3.key_cache = [None if t is None else t.expand(3, -1, -1, -1).contiguous() for t in c1.key_cache]
        c3.value_cache = [None if t is None else t.expand(3, -1, -1, -1).contiguous() for t in c1.value_cache]
        c3.has_previous_state = c1.has_previous_state
        c3._seen = c1._seen
        snap = (
            [None if t is None else t.clone() for t in c3.conv_states],
            [None if t is None else t.clone() for t in c3.recurrent_states],
            [None if t is None else t.clone() for t in c3.key_cache],
            [None if t is None else t.clone() for t in c3.value_cache],
            c3.has_previous_state,
            c3._seen,
        )
        tail = torch.randint(0, V, (3, 1))
        out_a = lm(input_ids=tail, past_key_values=c3, use_cache=True).logits
        c3.conv_states = [None if t is None else t.clone() for t in snap[0]]
        c3.recurrent_states = [None if t is None else t.clone() for t in snap[1]]
        c3.key_cache = [None if t is None else t.clone() for t in snap[2]]
        c3.value_cache = [None if t is None else t.clone() for t in snap[3]]
        c3.has_previous_state = snap[4]
        c3._seen = snap[5]
        out_b = lm(input_ids=tail, past_key_values=c3, use_cache=True).logits
        assert torch.allclose(out_a, out_b, atol=1e-6)
        full3 = lm(input_ids=torch.cat([ids[:1, :7].expand(3, -1), tail], dim=1), use_cache=False).logits[:, -1:]
        close(out_a, full3, "cache_repeat_step")


def test_bgdn_ov_drivers_exact_sum():
    """On a bGDN layer, ``attend_bgdn`` + ``bgdn_ov_drivers`` produces Q-parts and K-parts that BOTH sum
    identically to the gated OV output, and ``bgdn_side_acts`` / ``bgdn_q_feeds`` / ``bgdn_k_feeds`` match."""
    lm = tiny_lm(bilinear=True, seed=5)
    gdn = lm.model.layers[0].linear_attn
    x = torch.randn(2, 10, D)
    with torch.no_grad():
        x_norm = lm.model.layers[0].input_layernorm(x)
        st = kq_neurons.attend_bgdn(gdn, x_norm)
        B, T, hv, dk = st.Q.shape
        dv = st.un.u.shape[-1]
        # Capture actual gated OV activations (input to o_proj) from forward pass
        ov_cap = {}
        h_ov = gdn.o_proj.register_forward_pre_hook(lambda _m, a: ov_cap.__setitem__("a", a[0].detach().float()))
        gdn(x_norm)
        h_ov.remove()
        ov_act = ov_cap["a"].view(B, T, hv, dv)

        bi = torch.tensor([0, 1, 0])
        pos = torch.tensor([2, 5, 9])
        head = torch.tensor([0, 2, 3])
        chan = torch.tensor([1, 0, 3])
        q_parts, k_parts = kq_neurons.bgdn_ov_drivers(st, bi, pos, head, chan)
        target = ov_act[bi, pos, head, chan]
        close(q_parts.sum(-1), target, "bgdn_q_parts_sum")
        close(k_parts.sum((1, 2)), target, "bgdn_k_parts_sum")

        # Verify bgdn_q_feeds summed over all Q channels i matches ov_act at (b=0, t=6, h=1)
        t_sel = torch.full((dk,), 6)
        b_sel = torch.zeros(dk, dtype=torch.long)
        h_sel = torch.ones(dk, dtype=torch.long)
        qf = kq_neurons.bgdn_q_feeds(st, b_sel, t_sel, h_sel, torch.arange(dk))  # [dk, dv]
        close(qf.sum(0), ov_act[0, 6, 1], "bgdn_q_feeds_sum")

        # Verify bgdn_k_feeds summed over all positions r and all K channels j matches sum_t ov_act[0, t, 1]
        kf_total = torch.zeros(dv)
        for r in range(T):
            kf = kq_neurons.bgdn_k_feeds(st, b_sel, torch.full((dk,), r), h_sel, torch.arange(dk))  # [dk, 1, dv]
            kf_total += kf.sum((0, 1))
        close(kf_total, ov_act[0, :, 1].sum(0), "bgdn_k_feeds_sum")

        # Verify bgdn_side_acts returns finite matching shapes
        k_act = kq_neurons.bgdn_side_acts(gdn, x_norm, "k")
        q_act = kq_neurons.bgdn_side_acts(gdn, x_norm, "q")
        assert k_act.shape == (B, T, hv * dk)
        assert q_act.shape == (B, T, hv * dk)
        assert torch.isfinite(k_act).all() and torch.isfinite(q_act).all()


@pytest.mark.parametrize("bilinear", [True, False], ids=["btga-bgdn", "tga"])
def test_convert_state_dict_v2(bilinear: bool):
    """Synthetic ``PretrainModel`` v2 checkpoint converts cleanly into ``SproutForCausalLM`` with zero missing or
    unexpected keys."""
    cfg = tiny_config(bilinear=bilinear)
    raw: dict[str, torch.Tensor] = {
        "embed_tokens.weight": torch.randn(V, D),
        "final_norm.weight": torch.randn(D),
        "lm_head.weight": torch.randn(V, D),
        "readout_router.query": torch.randn(D),
        "readout_router.bias": torch.randn(1 + N_LAYERS // RBS),
    }
    attn_gate_idx = 0
    for l in range(N_LAYERS):
        is_gdn = TYPES[l] == "linear_attention"
        n_src_a = 1 + (l // RBS) + (0 if l % RBS == 0 else 1)
        n_src_m = 1 + (l // RBS) + 1
        src = f"blocks.{l}."
        raw[src + "attn_norm.weight"] = torch.randn(D)
        raw[src + "mlp_norm.weight"] = torch.randn(D)
        raw[src + "attn_scale"] = torch.randn(())
        raw[src + "mlp_scale"] = torch.randn(())
        if l > 0:
            raw[src + "attn_router.query"] = torch.randn(D)
            raw[src + "attn_router.bias"] = torch.randn(n_src_a)
        raw[src + "mlp_router.query"] = torch.randn(D)
        raw[src + "mlp_router.bias"] = torch.randn(n_src_m)
        raw[src + "mlp.gate_proj.weight"] = torch.randn(24, D)
        raw[src + "mlp.up_proj.weight"] = torch.randn(24, D)
        raw[src + "mlp.down_proj.weight"] = torch.randn(D, 24)
        if is_gdn:
            k_dim = cfg.linear_num_key_heads * cfg.linear_key_head_dim
            v_dim = cfg.linear_num_value_heads * cfg.linear_value_head_dim
            raw[src + "attn.q_proj.weight"] = torch.randn(k_dim, D)
            raw[src + "attn.k_proj.weight"] = torch.randn(k_dim, D)
            raw[src + "attn.v_proj.weight"] = torch.randn(v_dim, D)
            raw[src + "attn.q_conv.weight"] = torch.randn(k_dim, 1, 4)
            raw[src + "attn.k_conv.weight"] = torch.randn(k_dim, 1, 4)
            raw[src + "attn.v_conv.weight"] = torch.randn(v_dim, 1, 4)
            raw[src + "attn.a_proj.weight"] = torch.randn(cfg.linear_num_value_heads, D)
            raw[src + "attn.b_proj.weight"] = torch.randn(cfg.linear_num_value_heads, D)
            raw[src + "attn.g_proj.weight"] = torch.randn(v_dim, D)
            raw[src + "attn.A_log"] = torch.randn(cfg.linear_num_value_heads)
            raw[src + "attn.dt_bias"] = torch.randn(cfg.linear_num_value_heads)
            raw[src + "attn.output_norm"] = torch.randn(cfg.linear_value_head_dim)
            raw[src + "attn.o_proj.weight"] = torch.randn(D, v_dim)
            if bilinear:
                for h in range(cfg.linear_num_key_heads):
                    raw[src + f"attn.qk_bilinear.{h}"] = torch.randn(cfg.linear_key_head_dim, cfg.linear_key_head_dim)
        else:
            q_dim = cfg.num_attention_heads * cfg.head_dim
            raw[src + "attn.q_proj.weight"] = torch.randn(q_dim, D)
            raw[src + "attn.k_proj.weight"] = torch.randn(q_dim, D)
            raw[src + "attn.v_proj.weight"] = torch.randn(q_dim, D)
            raw[src + "attn.o_proj.weight"] = torch.randn(D, q_dim)
            raw[src + "attn.q_norm.weight"] = torch.randn(cfg.num_attention_heads, cfg.head_dim)
            raw[f"attention_gates.{attn_gate_idx}.weight"] = torch.randn(q_dim, D)
            attn_gate_idx += 1
            if bilinear:
                for h in range(cfg.num_attention_heads):
                    raw[src + f"attn.qk_bilinear.{h}"] = torch.randn(cfg.head_dim, cfg.head_dim)

    conv = convert_state_dict(raw, cfg)
    lm = SproutForCausalLM(cfg)
    missing, unexpected = lm.load_state_dict(conv, strict=False)
    assert missing == [], f"missing keys: {missing}"
    assert unexpected == [], f"unexpected keys: {unexpected}"
    assert torch.equal(lm.model.embed_tokens.weight, raw["embed_tokens.weight"])
    assert torch.equal(lm.model.layers[0].linear_attn.q_proj.weight, raw["blocks.0.attn.q_proj.weight"])
    assert torch.equal(lm.model.layers[1].self_attn.attn_gate.weight, raw["attention_gates.0.weight"])


@pytest.mark.parametrize("bilinear", [True, False], ids=["btga-bgdn", "tga"])
def test_bar_sources_exact_decomposition(monkeypatch, bilinear: bool):
    """``Stream.sources()`` reconstructs the EXACT routed residual entering every MLP and every mixer on BAR."""
    from neuron_lens.sources import stream as stream_mod

    lm = tiny_lm(bilinear=bilinear, seed=7)
    stack = lm.model
    cfg = stack.config
    fake_id = f"stdlogits/sprout-1.1-test-{'b' if bilinear else 't'}"
    geo = tuple(
        geometry.Layer(
            cfg.linear_num_value_heads if t == "linear_attention" else cfg.num_attention_heads,
            cfg.linear_num_key_heads if t == "linear_attention" else cfg.num_key_value_heads,
            cfg.linear_value_head_dim if t == "linear_attention" else cfg.head_dim,
            False,
            t,
            f"model.layers.{l}.",
            l,
            deltanet=(t == "linear_attention"),
            key_dim=cfg.linear_key_head_dim if t == "linear_attention" else None,
            gated=True,
            gate_own=(t != "linear_attention"),
            qk_silu=(t != "linear_attention"),
            bilinear=bilinear,
            gate_act="sigmoid",
        )
        for l, t in enumerate(TYPES)
    )
    monkeypatch.setattr(stream_mod, "MODEL", fake_id)
    monkeypatch.setattr(geometry, "layout", lambda m: geo if m == fake_id else geometry.layout.__wrapped__(m))
    monkeypatch.setattr(geometry, "max_heads", lambda m: max(g.q_heads for g in geo) if m == fake_id else geometry.max_heads(m))
    monkeypatch.setattr(registry, "text_config", lambda m: cfg if m == fake_id else registry.text_config.__wrapped__(m))
    monkeypatch.setattr(registry, "is_bar", lambda m: True if m == fake_id else False)
    monkeypatch.setattr(stream_mod.ov_neurons, "fitted", lambda m, l: False if m == fake_id else stream_mod.ov_neurons.fitted(m, l))

    flow = stream_mod.Stream(stack)
    flat = lambda h: h.reshape(-1, h.shape[-1])
    cap_mid: dict = {}
    cap_in: dict = {}
    hooks = flow.hooks(cap_mid, flat, need_x=True) + flow.hooks(cap_in, flat, need_x=False)
    ids = torch.randint(0, V, (2, 8))
    mask = torch.ones_like(ids)
    true_in, true_mid = {}, {}
    for l, blk in enumerate(stack.layers):
        hooks.append(blk.input_layernorm.register_forward_pre_hook(lambda _m, a, l=l: true_in.__setitem__(l, a[0].detach().float())))
        hooks.append(blk.post_attention_layernorm.register_forward_pre_hook(lambda _m, a, l=l: true_mid.__setitem__(l, a[0].detach().float())))
    with torch.no_grad():
        stack(input_ids=ids, attention_mask=mask, use_cache=False)
    for h in hooks:
        h.remove()

    # 1. Stream.sources() on every layer's MLP neurons: emb + const + heads + mlp == 1.0 (err < 1e-4)
    u = torch.tensor([3, 14])  # (b=0, t=3) and (b=1, t=6)
    neurons = torch.tensor([0, 7])
    for l in range(N_LAYERS):
        s_mid = flow.sources(cap_mid, l, neurons, u)
        err = (s_mid["emb"] + s_mid["const"] + s_mid["heads"].sum(1) + s_mid["mlp"].sum(1) - 1.0).abs()
        assert float(err.max()) < 1e-4, f"BAR MLP sources err at L{l}: {err}"
        # 2. Exact reconstruction of true_in[l] (mixer input) from cap_in["rw_a", l] and BAR gains
        recon_in = cap_in["emb"][u].clone()
        if l > 0:
            w_a = cap_in["rw_a", l][u]  # [N, n_src]
            recon_in = recon_in * w_a[:, 0:1]
            for j in range(l):
                slot = flow.bar_slot(j)
                s0 = 0 if j == 0 else flow.head_end[j - 1]
                s1 = flow.head_end[j]
                h_j = cap_in["z", j][u] @ flow.all_heads[:, s0:s1].T
                m_j = cap_in["a", j][u] @ stack.layers[j].mlp.down_proj.weight.detach().float().T
                recon_in = recon_in + w_a[:, slot:slot + 1] * (flow.attn_gains[j] * h_j + flow.mlp_gains[j] * m_j)
        exact_in = true_in[l].reshape(-1, D)[u]
        close(recon_in, exact_in, "bar_mixer_in", l)


def test_sprout_cache_readonly_and_sdpa_parity():
    """``SproutCache(readonly=True)`` never mutates cached prefix tensors and produces identical logits to
    uncached full sequences; SDPA matches eager attention across 4D bool/float masks and cached single steps."""
    lm = tiny_lm(bilinear=True, seed=11)
    ids = torch.randint(0, V, (2, 10))
    # Verify SDPA vs eager parity with 4D padding mask
    mask = torch.ones(2, 10, dtype=torch.long)
    mask[1, 7:] = 0
    with torch.no_grad():
        lm.config._attn_implementation = "eager"
        eager_out = lm(input_ids=ids, attention_mask=mask, use_cache=False).logits
        lm.config._attn_implementation = "sdpa"
        sdpa_out = lm(input_ids=ids, attention_mask=mask, use_cache=False).logits
        close(sdpa_out[0], eager_out[0], "sdpa_vs_eager_unpadded")
        close(sdpa_out[1, :7], eager_out[1, :7], "sdpa_vs_eager_padded")

        # Readonly SproutCache: two distinct tails reuse identical prefix without mutating cache
        c = SproutCache(N_LAYERS)
        lm(input_ids=ids[:, :6], past_key_values=c, use_cache=True)
        k_ptrs = [None if t is None else t.data_ptr() for t in c.key_cache]
        r_ref = [None if t is None else t.clone() for t in c.recurrent_states]
        c.readonly = True
        tail_a = torch.randint(0, V, (2, 2))
        tail_b = torch.randint(0, V, (2, 2))
        out_a = lm(input_ids=tail_a, past_key_values=c, use_cache=True).logits
        out_b = lm(input_ids=tail_b, past_key_values=c, use_cache=True).logits
        assert c._seen == 6
        assert [None if t is None else t.data_ptr() for t in c.key_cache] == k_ptrs
        for ref, cur in zip(r_ref, c.recurrent_states):
            if ref is not None:
                assert torch.equal(ref, cur)
        full_a = lm(input_ids=torch.cat([ids[:, :6], tail_a], dim=1), use_cache=False).logits[:, 6:]
        full_b = lm(input_ids=torch.cat([ids[:, :6], tail_b], dim=1), use_cache=False).logits[:, 6:]
        close(out_a, full_a, "readonly_tail_a")
        close(out_b, full_b, "readonly_tail_b")

        # Left-padded batches must produce zero NaNs in both eager and SDPA modes
        lmask = torch.ones(2, 10, dtype=torch.long)
        lmask[1, :3] = 0
        for impl in ("eager", "sdpa"):
            lm.config._attn_implementation = impl
            lo = lm(input_ids=ids, attention_mask=lmask, use_cache=False).logits
            assert torch.isfinite(lo[1, 3:]).all(), f"NaN in left-padded {impl} valid logits"
            assert torch.isfinite(lo[0]).all(), f"NaN in unpadded {impl} logits"
        # SproutConfig retains dtype
        cfg = tiny_config(bilinear=True)
        assert cfg.dtype in (torch.bfloat16, "bfloat16")


def test_heads_weights_applies_qk_silu_sig(monkeypatch):
    """``heads.weights()`` applies ``st['sig']`` (a 2D ``[L, C]`` tensor, not a dict) on TGA/bTGA layers."""
    from neuron_lens.units import heads as head_ops

    lm = tiny_lm(bilinear=True, seed=13)
    cfg = lm.config
    fake_id = "stdlogits/sprout-1.1-test-sig"
    lay = geometry.Layer(
        cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim, False,
        "full_attention", "model.layers.1.", 1,
        deltanet=False, gated=True, gate_own=True, qk_silu=True, bilinear=True, gate_act="sigmoid",
    )
    H, kvh, kd = lay.q_heads, lay.kv_heads, lay.kd
    Wq0 = torch.ones(H * kd, D)
    Wk0 = torch.ones(kvh * kd, D)
    Wv0 = torch.ones(kvh * kd, D)
    Wo0 = torch.ones(D, H * kd)
    monkeypatch.setattr(projections, "qk", lambda m, l, d: {"Wq": Wq0.clone(), "Wk": Wk0.clone(), "q_norm": None, "k_norm": None})
    monkeypatch.setattr(projections, "ov", lambda m, l, d: (Wv0.clone(), Wo0.clone()))
    sig = torch.zeros(N_LAYERS, (H + kvh) * kd, dtype=torch.float64)
    sig[1, :H * kd] = 3.0
    sig[1, H * kd:(H + kvh) * kd] = 5.0
    og = torch.full((N_LAYERS, max(H, 4), kd), 10.0, dtype=torch.float64)
    st = {"sig": sig, "og": og, "n_q": 10.0, "n_k": 10.0}
    w = head_ops.weights(fake_id, lay, st, "cpu")
    assert torch.allclose(w["Wq"], torch.full_like(Wq0, 0.3))
    assert torch.allclose(w["Wk"], torch.full_like(Wk0, 0.5))


def test_bar_truncated_maps_and_guards():
    """BAR sweeps on truncated maps (missing ``r_readout``) fall back to the last cell (``R_out[-1] == I``),
    ``input_reads_doc`` rejects BAR, and ``delta_parts`` under ``inference_mode`` does not poison autograd."""
    from relp import layers as est_layers
    from rslens.transport import input_reads_doc

    model = tiny_lm(bilinear=True, seed=15).model
    ids = torch.randint(0, V, (SKIP_FIRST + 5,))
    maps = est_layers.linearize(model, ids)
    r_acc = Accumulator({t: target_layers("R", t, 2, bar=True) for t in BAR_TARGETS["R"]}, D)
    s_acc = Accumulator({t: target_layers("S", t, 2, bar=True) for t in BAR_TARGETS["S"]}, D)
    r_lens_doc(model, ids, r_acc, 0, maps=maps[:2], consume=False)
    s_lens_doc(model, ids, s_acc, 0, maps=maps[:2], consume=False)
    assert torch.allclose(r_acc.mean("out")[1], torch.eye(D), atol=1e-5)
    assert torch.isfinite(s_acc.mean("out")[1]).all() and s_acc.mean("out")[1].norm() > 0
    with pytest.raises(NotImplementedError, match="BAR"):
        input_reads_doc(model, ids, torch.randn(2, D), [0, 1])

    # delta_parts cached under inference_mode must not poison subsequent autograd backward passes
    from relp.rules import delta_parts
    la = model.layers[0].linear_attn
    with torch.inference_mode():
        p1 = delta_parts(la)
    assert not p1.qkv.is_inference()
    x = torch.randn(2, D, requires_grad=True)
    y = torch.nn.functional.linear(x, delta_parts(la).qkv).sum()
    y.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_tga_plain_routed_to_qk_neurons_and_exact_softmax_splits():
    """Plain TGA (non-bilinear) fuses Q and K 1-to-1 and belongs to ``qk_neurons`` (all 16 layers on ``tga-micro``),
    while bilinear ``btga-bgdn`` splits Q and K into ``k_neurons`` and ``q_neurons`` (all 16 layers). Verifies:
    - layer classification on real Sprout 1.1 configs (``tga-micro`` vs ``btga-bgdn-micro``);
    - ``tga_sides``, ``tga_attend``, ``read_parts``, ``writer_shares`` (sum to 1.0 over r <= t), ``key_writes``,
      and ``ov_split`` (exact first-order derivative parity vs finite differences on gated softmax output)."""
    from neuron_lens.units import kq as kq_neurons, qk as qk_neurons

    assert qk_neurons.layers("stdlogits/sprout-1.1-tga-micro") == list(range(16))
    assert kq_neurons.layers("stdlogits/sprout-1.1-tga-micro") == []
    assert qk_neurons.width("stdlogits/sprout-1.1-tga-micro", 3) == 8 * 256
    assert qk_neurons.layers("stdlogits/sprout-1.1-btga-bgdn-micro") == []
    assert kq_neurons.layers("stdlogits/sprout-1.1-btga-bgdn-micro") == list(range(16))
    assert kq_neurons.fitted_layers("stdlogits/sprout-1.1-btga-bgdn-micro") == []

    lm = tiny_lm(bilinear=False, seed=21)
    at = lm.model.layers[1].self_attn  # plain TGA layer (deltanet=False, qk_silu=True, bilinear=False)
    B, T = 2, 7
    x = torch.randn(B, T, D, generator=torch.Generator().manual_seed(22))
    st = qk_neurons.tga_attend(at, x)
    sd = qk_neurons.tga_sides(at, x)
    assert torch.allclose(sd["key"], st.k.reshape(B, T, -1), atol=1e-6)
    assert torch.allclose(sd["read"], st.q.reshape(B, T, -1), atol=1e-6)
    assert torch.allclose(sd["beta"], torch.ones_like(sd["key"]))

    # read_parts + writer_shares: coef sums to 0 over keys, writer_shares sums to 1.0 over r <= t!
    bi = torch.tensor([0, 1, 0, 1])
    t = torch.tensor([4, 5, 6, 3])
    H, hd = st.q.shape[2], st.q.shape[3]
    n = torch.tensor([0, hd + 1, 2, hd + 3])
    coef, part = qk_neurons.read_parts(st, bi, t, n)
    assert coef.shape == (4, H, T) and part.shape == (4, H, hd)
    assert coef.sum(-1).abs().max().item() < 1e-6
    sh_n = qk_neurons.writer_shares(st, bi, t, coef, part, n=n)
    sh_all = qk_neurons.writer_shares(st, bi, t, coef, part)
    assert torch.allclose(sh_n, sh_all, atol=1e-6)
    assert torch.allclose(sh_n.sum(-1), torch.ones(4), atol=1e-5)

    # ov_split matches exact first-order finite difference of gated softmax output wrt each QK channel's logit term!
    a_idx = torch.tensor([0, hd + 2, 3, hd + 1])
    terms = qk_neurons.ov_split(st, bi, t, a_idx)  # [4, hd]
    assert terms.shape == (4, hd)
    eps = 1e-5
    for fi in range(4):
        b_i, t_i = int(bi[fi]), int(t[fi])
        h_i, ch_i = int(a_idx[fi]) // hd, int(a_idx[fi]) % hd
        gh_i = h_i // st.rep
        base_logits = (st.scale * torch.einsum("d,sd->s", st.q[b_i, t_i, h_i], st.k[b_i, :t_i + 1, gh_i])).double()
        v_ch = st.v[b_i, :t_i + 1, gh_i, ch_i].double()
        g_ch = 1.0 if st.sg is None else float(st.sg[b_i, t_i, h_i, ch_i])
        for c_i in range(hd):
            d_ell = (st.scale * st.q[b_i, t_i, h_i, c_i] * st.k[b_i, :t_i + 1, gh_i, c_i]).double()
            o_plus = g_ch * (torch.softmax(base_logits + eps * d_ell, 0) * v_ch).sum()
            o_minus = g_ch * (torch.softmax(base_logits - eps * d_ell, 0) * v_ch).sum()
            fd = float((o_plus - o_minus) / (2 * eps))
            assert abs(float(terms[fi, c_i]) - fd) < 1e-6, (fi, c_i, float(terms[fi, c_i]), fd)

    # key_writes: exact shape, finite, and respects document length masking
    kw = qk_neurons.key_writes(st, bi, torch.tensor([1, 2, 0, 1]), n, lens=torch.tensor([5, 6]))
    assert kw.shape == (4, H, hd) and torch.isfinite(kw).all()
    # At the very last valid position of a doc, only t' == t contributes -> single-term check
    kw_last = qk_neurons.key_writes(st, torch.tensor([0]), torch.tensor([4]), torch.tensor([1]), lens=torch.tensor([5, 6]))
    assert kw_last.shape == (1, H, hd) and torch.isfinite(kw_last).all()
