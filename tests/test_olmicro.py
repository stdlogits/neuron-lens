"""The layer maps (``neuron_lens.layers``) on Olmicro (``neuron_lens.olmicro``) against autograd through the model under the
rules (``rules.relp_rules``), on tiny random models: peri-norm layers (a norm on each sublayer's input and output),
Olmo Hybrid's Gated DeltaNet (separate projections, values wider than keys, β up to 2), attention without RoPE whose
output gate has its own projection, and embeddings that enter the residual through an RMSNorm, so both lenses start at
the norm's output (``anatomy.embed``)."""
import pytest
import torch

from neuron_lens import anatomy, layers
from neuron_lens.olmicro import OlmicroConfig, OlmicroModel
from neuron_lens.rules import gate_in_q, gate_proj, is_gated, relp_rules
from neuron_lens.transport import SKIP_FIRST, Accumulator, r_lens_doc, s_lens_doc, valid_positions

D, V = 16, 50
TYPES = ["linear_attention", "linear_attention", "full_attention", "linear_attention"]
N_LAYERS = len(TYPES)
RTOL = 1e-4  # as test_olmo's: β near 2 lets DeltaNet's triangular solve carry fp32 roundoff to ~1e-4 of the map's largest


def tiny_model(per_head: bool = True):
    torch.manual_seed(0)
    model = OlmicroModel(OlmicroConfig(
        vocab_size=V, hidden_size=D, intermediate_size=24, num_hidden_layers=N_LAYERS, layer_types=TYPES,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4, use_head_qk_norm=per_head, linear_num_key_heads=2,
        linear_num_value_heads=2, linear_key_head_dim=8, linear_value_head_dim=12, initializer_range=0.2,
        pad_token_id=1, eos_token_id=2, attn_implementation="eager"))
    model = model.float().eval().requires_grad_(False)
    with torch.no_grad():  # norms and decays away from their initialisations
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.uniform_(0.3, 2.0)
            elif name.endswith("A_log"):
                p.copy_(torch.empty_like(p).uniform_(0.02, 0.5).log())
            elif name.endswith("dt_bias"):
                p.uniform_(-1, 1)
            elif "conv1d" in name:
                p.mul_(3)
            elif "b_proj" in name:  # β across (0, 2)
                p.mul_(4)
    return model


def close(a, b, *where) -> None:
    atol = RTOL * max(1.0, b.abs().max().item())
    worst = ((a - b).abs() - RTOL * b.abs()).argmax()
    assert torch.allclose(a, b, atol=atol, rtol=RTOL), (*where, f"miss {(a - b).abs().max():.2e} (tolerance {atol:.1e} + "
                                                        f"{RTOL:.0e} of each entry) at {b.flatten()[worst]:.2e}")


def run_with(model, ids, layer, h_new):
    """MLP inputs (the residual ``ffn_layernorm`` reads) and layer outputs, with layer ``layer``'s output replaced by
    ``h_new`` (``layer=None``: ``h_new`` replaces the residual's input, the embedding norm's output)."""
    mids, outs = {}, {}
    hooks = [block.ffn_layernorm.register_forward_pre_hook(lambda _m, a, i=i: mids.__setitem__(i, a[0]))
             for i, block in enumerate(model.layers)]
    for i, block in enumerate(model.layers):
        def out_hook(_m, _a, o, i=i):
            if i == layer:
                o = h_new[None]
            outs[i] = o
            return o
        hooks.append(block.register_forward_hook(out_hook))
    if layer is None:
        hooks.append(model.embed_norm.register_forward_hook(lambda _m, _a, _o: h_new[None]))
    model(input_ids=ids[None])
    for h in hooks:
        h.remove()
    return mids, outs


def mlp_out(block, x):
    return x + block.post_feedforward_layernorm(block.mlp(block.ffn_layernorm(x)))


def test_parts():
    """The anatomy reads a peri-norm layer as Gemma 4's sandwich, and the attention's gate as its own projection."""
    model = tiny_model()
    for block, kind in zip(model.layers, TYPES):
        p = anatomy.parts(block)
        assert (p.n1, p.post1, p.n2, p.post2) == ("input_layernorm", "post_attention_layernorm", "ffn_layernorm",
                                                  "post_feedforward_layernorm")
        assert p.deltanet == (kind == "linear_attention") and p.scalar is None
        if kind == "full_attention":
            at = block.self_attn
            assert is_gated(at) and not gate_in_q(at) and gate_proj(at) is at.attn_gate
    ids = torch.randint(0, V, (12,))
    seen = {}
    hook = model.embed_norm.register_forward_hook(lambda _m, _a, o: seen.__setitem__("x", o[0]))
    model(input_ids=ids[None])
    hook.remove()
    assert torch.allclose(anatomy.embed(model, ids), seen["x"])


@pytest.mark.parametrize("chunk,per_head", [(32, True), (5, True), (32, False)])
def test_estimates_match_brute_force(chunk, per_head, monkeypatch):
    """Chunks of 5 split DeltaNet's positions into several, with padding; q/k norms per head or over the projection."""
    monkeypatch.setattr(layers, "CHUNK", chunk)
    model = tiny_model(per_head)
    ids = torch.randint(0, V, (SKIP_FIRST + 9,))
    valid = valid_positions(len(ids))
    r = Accumulator({"out": N_LAYERS - 1, "mid": N_LAYERS}, D)
    r_lens_doc(model, ids, r, 0, dim_batch=7)
    s = Accumulator({"mid": N_LAYERS, "out": N_LAYERS}, D)
    s_lens_doc(model, ids, s, 0, dim_batch=7)
    emb = anatomy.embed(model, ids).detach()
    with relp_rules(model):
        mids, outs = run_with(model, ids, None, emb)
        for layer in range(N_LAYERS - 1):  # J_L = mean_t Σ_t' ∂final(t')/∂h_L(t)
            h = outs[layer][0].detach()
            J = torch.autograd.functional.jacobian(
                lambda x: run_with(model, ids, layer, x)[1][N_LAYERS - 1][0, valid].sum(0), h)
            close(r.mean("out")[layer], J[:, valid].mean(1), "out", layer)
        for layer in range(N_LAYERS):  # from layer L's MLP input
            block = model.layers[layer]

            def final_from_mid(x, layer=layer, block=block):
                return run_with(model, ids, layer, mlp_out(block, x[None])[0])[1][N_LAYERS - 1][0, valid].sum(0)
            J = torch.autograd.functional.jacobian(final_from_mid, mids[layer][0].detach())
            close(r.mean("mid")[layer], J[:, valid].mean(1), "mid", layer)
        for layer in range(N_LAYERS):  # K_L = mean_t Σ_s ∂h_L(t)/∂e(s), e the residual's input
            for kind in ("mid", "out"):
                K = torch.autograd.functional.jacobian(
                    lambda x, layer=layer, kind=kind: run_with(model, ids, None, x)[0 if kind == "mid" else 1]
                    [layer][0, valid].mean(0), emb)
                close(s.mean(kind)[layer], K[:, valid].sum(1), kind, layer)
