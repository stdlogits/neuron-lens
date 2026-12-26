"""The layer maps (``neuron_lens.layers``) on Gemma 4 against autograd through HF's own
``Gemma4UnifiedTextModel`` under the RelP rules, on a tiny model shaped like the 12B: sliding
and full layers with different head sizes and key-head counts, keys as values on the full
layers, partial RoPE there, four norms per layer with non-unit weights, layer scalars."""
import pytest
import torch

gemma = pytest.importorskip("transformers.models.gemma4_unified.modeling_gemma4_unified")
from transformers.models.gemma4_unified.configuration_gemma4_unified import Gemma4UnifiedTextConfig

from neuron_lens.estimator.rules import relp_rules
from neuron_lens.estimator.transport import SKIP_FIRST, Accumulator, r_lens_doc, s_lens_doc, valid_positions

D, N_LAYERS, V = 16, 4, 50
TYPES = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]


def tiny_model():
    torch.manual_seed(0)
    cfg = Gemma4UnifiedTextConfig(
        vocab_size=V, hidden_size=D, intermediate_size=32, num_hidden_layers=N_LAYERS,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, global_head_dim=16,
        num_global_key_value_heads=1, attention_k_eq_v=True, layer_types=TYPES,
        rope_parameters={"sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
                         "full_attention": {"rope_type": "proportional", "rope_theta": 1e6,
                                            "partial_rotary_factor": 0.25}},
        initializer_range=0.2, attn_implementation="eager")
    model = gemma.Gemma4UnifiedTextModel(cfg).float().eval().requires_grad_(False)
    with torch.no_grad():  # norms, scalars and RoPE away from their identity initialisations
        for name, p in model.named_parameters():
            if "norm" in name:
                p.uniform_(0.3, 2.0)
        for layer in model.layers:
            layer.layer_scalar.uniform_(0.5, 1.5)
    return model


def mid_norm(block):
    return block.pre_feedforward_layernorm


def mlp_out(block, x):
    """The layer's output from its MLP input ``x`` (the residual after attention)."""
    return (x + block.post_feedforward_layernorm(block.mlp(block.pre_feedforward_layernorm(x)))) * block.layer_scalar


def run_with(model, ids, layer, h_new):
    mids, outs = {}, {}
    hooks = []
    for i, block in enumerate(model.layers):
        hooks.append(mid_norm(block).register_forward_pre_hook(lambda _m, a, i=i: mids.__setitem__(i, a[0])))

        def out_hook(_m, _a, o, i=i):
            if i == layer:
                o = h_new[None]
            outs[i] = o
            return o
        hooks.append(block.register_forward_hook(out_hook))
    model(inputs_embeds=h_new[None]) if layer is None else model(input_ids=ids[None])
    for h in hooks:
        h.remove()
    return mids, outs


def test_estimates_match_brute_force():
    model = tiny_model()
    assert model.layers[1].self_attn.v_proj is None and model.layers[0].self_attn.v_proj is not None
    ids = torch.randint(0, V, (SKIP_FIRST + 8,))  # keys padded to a multiple of 8 (Tp)
    valid = valid_positions(len(ids))
    r = Accumulator({"out": N_LAYERS - 1, "mid": N_LAYERS}, D)
    r_lens_doc(model, ids, r, 0, dim_batch=7)
    s = Accumulator({"mid": N_LAYERS, "out": N_LAYERS}, D)
    s_lens_doc(model, ids, s, 0, dim_batch=7)
    emb = model.embed_tokens(ids[None])[0].detach()
    with relp_rules(model):
        _, outs = run_with(model, ids, None, emb)
        for layer in range(N_LAYERS - 1):  # J_L = mean_t Σ_t' ∂final(t')/∂h_L(t)
            h = outs[layer][0].detach()
            J = torch.autograd.functional.jacobian(
                lambda x: run_with(model, ids, layer, x)[1][N_LAYERS - 1][0, valid].sum(0), h)
            assert torch.allclose(r.mean("out")[layer], J[:, valid].mean(1), atol=1e-4), layer
        for layer in range(N_LAYERS):  # from layer L's MLP input
            block = model.layers[layer]
            mid = run_with(model, ids, None, emb)[0][layer][0].detach()

            def final_from_mid(x, layer=layer, block=block):
                return run_with(model, ids, layer, mlp_out(block, x[None])[0])[1][N_LAYERS - 1][0, valid].sum(0)
            J = torch.autograd.functional.jacobian(final_from_mid, mid)
            assert torch.allclose(r.mean("mid")[layer], J[:, valid].mean(1), atol=1e-4), ("mid", layer)
        for layer in range(N_LAYERS):  # K_L = mean_t Σ_s ∂h_L(t)/∂e(s)
            for kind in ("mid", "out"):
                K = torch.autograd.functional.jacobian(
                    lambda x, layer=layer, kind=kind: run_with(model, ids, None, x)[0 if kind == "mid" else 1]
                    [layer][0, valid].mean(0), emb)
                assert torch.allclose(s.mean(kind)[layer], K[:, valid].sum(1), atol=1e-4), (kind, layer)
