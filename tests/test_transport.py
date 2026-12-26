"""The estimators against brute-force Jacobians of the patched model, on a tiny Qwen3, dense and sparse (Qwen3-MoE:
routed experts renormalised over their top k, no shared expert)."""
import pytest
import torch
from transformers import Qwen3Config, Qwen3Model, Qwen3MoeConfig, Qwen3MoeModel

from neuron_lens.rules import relp_rules
from neuron_lens.transport import (
    SKIP_FIRST,
    Accumulator,
    r_lens_doc,
    s_lens_doc,
    valid_positions,
)

D, N_LAYERS = 16, 3


def tiny_model(moe: bool = False, **overrides):
    torch.manual_seed(0)
    cfg = dict(vocab_size=50, hidden_size=D, intermediate_size=32, num_hidden_layers=N_LAYERS,
               num_attention_heads=2, num_key_value_heads=1, head_dim=8, attn_implementation="eager")
    if moe:
        cfg |= dict(num_experts=8, num_experts_per_tok=3, moe_intermediate_size=12, norm_topk_prob=True)
        return Qwen3MoeModel(Qwen3MoeConfig(**cfg | overrides)).float().eval().requires_grad_(False)
    return Qwen3Model(Qwen3Config(**cfg | overrides)).float().eval().requires_grad_(False)


def realistic_model(moe: bool = False):
    """Two query heads per KV head (8B has four), weights large enough that the MLP's RelP
    coefficients are not near zero, and random norm weights, which the default init leaves at 1:
    the tiny model cannot tell a swapped GQA layout or a dropped norm weight from the right ones."""
    model = tiny_model(moe, num_attention_heads=4, num_key_value_heads=2, initializer_range=0.2)
    torch.manual_seed(1)
    for name, p in model.named_parameters():
        if name.endswith("norm.weight"):  # input, post-attention, q, k and final norms
            p.uniform_(0.3, 2.0)
    return model


def run_with(model, ids, layer: int | None, h_new: torch.Tensor):
    """Mid residuals and outputs per layer, with layer ``layer``'s output replaced by ``h_new``
    (``layer=None``: ``h_new`` replaces the embeddings)."""
    mids, outs = {}, {}
    hooks = []
    for i, block in enumerate(model.layers):
        hooks.append(block.post_attention_layernorm.register_forward_pre_hook(
            lambda _m, a, i=i: mids.__setitem__(i, a[0])))

        def out_hook(_m, _a, o, i=i):
            if i == layer:
                o = h_new[None]
            outs[i] = o
            return o
        hooks.append(block.register_forward_hook(out_hook))
    if layer is None:
        model(inputs_embeds=h_new[None])
    else:
        model(input_ids=ids[None])
    for h in hooks:
        h.remove()
    return mids, outs


def exact(model, ids, f):
    """Jacobian of ``f(mids, outs)`` w.r.t. the embeddings (``[*out, T, d]``)."""
    e = model.embed_tokens(ids[None])[0].detach()
    return torch.autograd.functional.jacobian(lambda x: f(*run_with(model, ids, None, x)), e)


def exact_from(model, ids, layer, f):
    """Jacobian of ``f(outs)`` w.r.t. layer ``layer``'s output (``[*out, T, d]``)."""
    _, outs = run_with(model, ids, None, model.embed_tokens(ids[None])[0].detach())
    h = outs[layer][0].detach()
    return torch.autograd.functional.jacobian(lambda x: f(run_with(model, ids, layer, x)[1]), h)


@pytest.mark.parametrize("moe", [False, True])
def test_estimates_match_brute_force(moe):
    """The hand-written maps against autograd through the model under the RelP rules."""
    model = realistic_model(moe)
    ids = torch.randint(0, 50, (SKIP_FIRST + 7,))  # keys padded to a multiple of 8 (Tp)
    valid = valid_positions(len(ids))
    r = Accumulator({"out": N_LAYERS - 1, "mid": N_LAYERS}, D)
    r_lens_doc(model, ids, r, 0, dim_batch=7)
    s = Accumulator({"mid": N_LAYERS, "out": N_LAYERS}, D)
    s_lens_doc(model, ids, s, 0, dim_batch=7)
    s1 = Accumulator({"mid": N_LAYERS, "out": N_LAYERS}, D)
    s_lens_doc(model, ids, s1, 0, dim_batch=7, source=1)
    with relp_rules(model):
        for layer in range(N_LAYERS - 1):  # J_L = mean_t Σ_t' ∂final(t')/∂h_L(t)
            J = exact_from(model, ids, layer, lambda outs: outs[N_LAYERS - 1][0, valid].sum(0))
            assert torch.allclose(r.mean("out")[layer], J[:, valid].mean(1), atol=1e-4), layer
        emb = model.embed_tokens(ids[None])[0].detach()
        for layer in range(N_LAYERS):  # the same from layer L's MLP input
            block = model.layers[layer]
            mid = run_with(model, ids, None, emb)[0][layer][0].detach()

            def final_from_mid(x, layer=layer, block=block):
                out = x + block.mlp(block.post_attention_layernorm(x[None]))[0]
                return run_with(model, ids, layer, out)[1][N_LAYERS - 1][0, valid].sum(0)
            J = torch.autograd.functional.jacobian(final_from_mid, mid)
            assert torch.allclose(r.mean("mid")[layer], J[:, valid].mean(1), atol=1e-4), ("mid", layer)
        for layer in range(N_LAYERS):  # K_L = mean_t Σ_s ∂h_L(t)/∂e(s)
            for kind in ("mid", "out"):
                K = exact(model, ids, lambda mids, outs, layer=layer, kind=kind:
                          (mids if kind == "mid" else outs)[layer][0, valid].mean(0))
                assert torch.allclose(s.mean(kind)[layer], K[:, valid].sum(1), atol=1e-4), (kind, layer)
        for layer in range(1, N_LAYERS):  # seeded at layer 1's input: mean_t Σ_s ∂h_L(t)/∂h_0(s)
            K = exact_from(model, ids, 0, lambda outs, layer=layer: outs[layer][0, valid].mean(0))
            assert torch.allclose(s1.mean("out")[layer], K[:, valid].sum(1), atol=1e-4), ("from 1", layer)


def test_position_weighted_accumulator_and_stratified_docs(tmp_path):
    """Variable-length documents weight by valid position count across both contracted and uncontracted sweeps,
    ``from_state`` stays backward-compatible with equal-weighted states without ``weights``, and stratified
    ``lens_docs`` is pair-balanced across halves and prefix-stable for resume."""
    import json
    from neuron_lens.corpus import lens_docs

    # Position weighting: two documents of different valid lengths must equal their valid-position-weighted average
    # on both the contracted (dense) and uncontracted (MoE) sweeps.
    ids_a = torch.randint(0, 50, (SKIP_FIRST + 5,))   # N = 4 valid positions
    ids_b = torch.randint(0, 50, (SKIP_FIRST + 13,))  # N = 12 valid positions
    na, nb = len(valid_positions(len(ids_a))), len(valid_positions(len(ids_b)))
    for moe in (False, True):
        model = realistic_model(moe=moe)
        for fn, targets in ((r_lens_doc, {"out": N_LAYERS - 1, "mid": N_LAYERS}),
                            (s_lens_doc, {"mid": N_LAYERS, "out": N_LAYERS})):
            a, b, both = Accumulator(targets, D), Accumulator(targets, D), Accumulator(targets, D)
            fn(model, ids_a, a, 0, dim_batch=7)
            fn(model, ids_b, b, 1, dim_batch=7)
            fn(model, ids_a, both, 0, dim_batch=7)
            fn(model, ids_b, both, 1, dim_batch=7)
            assert both.n_docs == [1, 1] and both.weights == [float(na), float(nb)]
            for t in targets:
                want = (na * a.mean(t) + nb * b.mean(t)) / (na + nb)
                assert torch.allclose(both.mean(t), want, atol=1e-5)
            # Merge & legacy state without ``weights``
            merged = Accumulator.from_state(a.state())
            merged.merge(b)
            assert merged.weights == both.weights and torch.allclose(merged.mean("mid"), both.mean("mid"))
            legacy = Accumulator.from_state({"sums": a.sums, "n_docs": a.n_docs})
            assert legacy.weights == [1.0, 0.0]

    # Stratified bucket selection: pair-balanced halves, exact bucket lengths, pending reuse, prefix stability.
    p = tmp_path / "toy.jsonl"
    lengths = [400, 150, 400, 140, 200, 400, 400, 50, 280, 400, 400, 400, 400, 400]
    p.write_text("\n".join(json.dumps({"text": "x " * L}) for L in lengths) + "\n")
    tok = lambda s: {"input_ids": list(range(len(s.split())))}  # noqa: E731
    rows12 = lens_docs(p, tok, 12, (128, 256, 384), SKIP_FIRST + 2)
    rows6 = lens_docs(p, tok, 6, (128, 256, 384), SKIP_FIRST + 2)
    assert len(rows12) == 12 and rows6 == rows12[:6]
    assert [len(r) for r in rows12] == [128, 128, 256, 256, 384, 384, 128, 128, 256, 256, 384, 384]
    assert sorted(len(r) for r in rows12[0::2]) == sorted(len(r) for r in rows12[1::2])
