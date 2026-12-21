"""The routed maps (``neuron_lens.routing``) on Sprout (``neuron_lens.sprout``) against autograd through the model under
the rules (``rules.relp_rules``), on tiny random models: Block AttnRes in place of a residual stream (cells of three
layers, routers with random queries and biases), Gated DeltaNet with ``β = 2σ`` and a low-rank biased sigmoid gate, and
NoPE grouped-query attention with a SiLU before its q/k norms (TGA: both; DGA: keys), per-head query gains and gainless
keys. The R-lens runs from each write (the partial after a sublayer) to the readout router's read, the S-lens from the
token embedding to each read; a stack cut inside a cell (the penultimate lens's) ends at the readout of its partial."""
import pytest
import torch

from neuron_lens import layers, routing
from neuron_lens.rules import relp_rules
from neuron_lens.sprout import SproutConfig, SproutModel
from neuron_lens.transport import SKIP_FIRST, Accumulator, input_reads_doc, r_lens_doc, s_lens_doc, valid_positions

D, V = 16, 50
RTOL = 1e-4  # as test_olmicro's: β near 2 lets DeltaNet's triangular solve carry fp32 roundoff to ~1e-4 of the map's


def tiny_model(n_layers: int, qk_silu: bool, key_silu: bool) -> SproutModel:
    torch.manual_seed(0)
    model = SproutModel(SproutConfig(
        vocab_size=V, hidden_size=D, intermediate_size=24, num_hidden_layers=n_layers, routing_block_size=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=4, linear_num_heads=2, linear_head_dim=8,
        qk_silu=qk_silu, key_silu=key_silu))
    model = model.float().eval().requires_grad_(False)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):  # norms away from ones (the queries' a gain per head and channel)
                p.uniform_(0.3, 2.0)
            elif name.endswith("A_log"):
                p.copy_(torch.empty_like(p).uniform_(0.02, 0.5).log())
            elif name.endswith("dt_bias") or name.endswith("router.bias") or name.endswith("gate_up.bias"):
                p.uniform_(-1, 1)
            elif name.endswith("router.query"):  # routers far from uniform
                p.normal_(0, 1.5)
            elif "conv1d" in name:
                p.normal_(0, 0.6)
            elif "b_proj" in name:  # β across (0, 2)
                p.normal_(0, 0.8)
            elif name == "embed_tokens.weight":
                p.normal_(0, 1)
            else:
                p.normal_(0, 0.2)
    return model


def close(a, b, *where) -> None:
    atol = RTOL * max(1.0, b.abs().max().item())
    worst = ((a - b).abs() - RTOL * b.abs()).argmax()
    assert torch.allclose(a, b, atol=atol, rtol=RTOL), (*where, f"miss {(a - b).abs().max():.2e} (tolerance {atol:.1e} + "
                                                        f"{RTOL:.0e} of each entry) at {b.flatten()[worst]:.2e}")


def run_with(model, emb, name=None, delta=None):
    """``{place: value}`` at every named place of the forward (``SproutModel.points``), with ``delta`` added at ``name``."""
    seen = {}

    def points(where, x):
        if where == name:
            x = x + delta[None]
        seen[where] = x
        return x
    model.points = points
    try:
        model.top(emb[None])
    finally:
        model.points = None
    return seen


@pytest.mark.parametrize("n_layers,qk_silu,key_silu", [(6, True, False), (5, True, False), (6, False, True)])
def test_estimates_match_brute_force(monkeypatch, n_layers, qk_silu, key_silu):
    """Chunks of 5 split DeltaNet's positions into several, with padding."""
    monkeypatch.setattr(layers, "CHUNK", 5)
    model = tiny_model(n_layers, qk_silu, key_silu)
    ids = torch.randint(0, V, (SKIP_FIRST + 9,))
    valid = valid_positions(len(ids))
    emb = model.embed_tokens(ids[:-1]).detach()
    _, top = routing._run(model, ids)
    close(top, model.top(emb[None])[0], "primal")
    r = Accumulator({"out": n_layers, "mid": n_layers}, D)
    r_lens_doc(model, ids, r, 0, dim_batch=7)
    s = Accumulator({"mid": n_layers, "out": n_layers}, D)
    s_lens_doc(model, ids, s, 0, dim_batch=7)
    reads = {"mid": lambda l: f"L{l}.mlp.read", "out": lambda l: f"L{l + 1}.attn.read" if l + 1 < n_layers else "top"}
    writes = {"mid": lambda l: f"L{l}.attn.write", "out": lambda l: f"L{l}.mlp.write"}
    with relp_rules(model):
        for layer in range(n_layers):
            for kind in ("mid", "out"):  # J_L = mean_t Σ_t' ∂top(t')/∂p_L(t)
                J = torch.autograd.functional.jacobian(
                    lambda x, w=writes[kind](layer): run_with(model, emb, w, x)["top"][0, valid].sum(0),
                    torch.zeros_like(emb))
                close(r.mean(kind)[layer], J[:, valid].mean(1), "R", kind, layer)
                K = torch.autograd.functional.jacobian(  # K_L = mean_t Σ_s ∂x_L(t)/∂e(s)
                    lambda x, w=reads[kind](layer): run_with(model, x)[w][0, valid].mean(0), emb)
                close(s.mean(kind)[layer], K[:, valid].sum(1), "S", kind, layer)
    c = torch.randn(3, D)
    at = [0, n_layers - 1, 1]
    got = input_reads_doc(model, ids, c, at)
    close(got, torch.stack([c[i] @ s.mean("mid")[l] for i, l in enumerate(at)]), "input reads")
