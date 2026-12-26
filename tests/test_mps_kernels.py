"""The Metal kernels (``neuron_lens.mps_kernels``, Apple Silicon MPS only) and MPS ``torch.compile``
steps against their CPU/eager torch references."""
import numpy as np
import pytest
import torch

if not torch.backends.mps.is_available():
    pytest.skip("the MPS kernels run on Apple Silicon MPS", allow_module_level=True)

from neuron_lens.estimator import layers, transport
from neuron_lens.estimator.kernels import mps as mps_kernels
from neuron_lens.units import qk as qk_neurons

if not mps_kernels.available():
    pytest.skip("torch.mps.compile_shader unavailable", allow_module_level=True)

q35 = pytest.importorskip("transformers.models.qwen3_5_moe.modeling_qwen3_5_moe")
from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def delta_layer(dk: int = 32, dv: int = 32):
    torch.manual_seed(0)
    cfg = Qwen3_5MoeTextConfig(
        vocab_size=50, hidden_size=64, num_hidden_layers=1, layer_types=["linear_attention"],
        num_attention_heads=2, num_key_value_heads=1, head_dim=32,
        linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=dk, linear_value_head_dim=dv,
        linear_conv_kernel_dim=4, initializer_range=0.2, num_experts=4, num_experts_per_tok=2,
        moe_intermediate_size=16, shared_expert_intermediate_size=16,
        rope_parameters={"rope_type": "default", "rope_theta": 10_000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 0], "mrope_interleaved": True})
    return q35.Qwen3_5MoeTextModel(cfg).float().eval().requires_grad_(False).layers[0].linear_attn


def test_delta_pattern_matches_cpu():
    """``layers.delta_pattern`` (Metal ``unit_tril_inv`` + ``delta_lw`` + MPS ``F.conv1d``) and
    ``delta_pattern_prefix`` / ``delta_pattern_suffix_key`` against CPU fp32 reference."""
    la = delta_layer()
    x = torch.randn(3, 150, 64)
    with torch.no_grad():
        want = layers.delta_pattern(la, x)
        la_m = la.to("mps")
        got = layers.delta_pattern(la_m, x.to("mps"))
        D, B, P, S = 3, 5, 24, 17
        x_pre, x_suf = torch.randn(D, P, 64, device="mps"), torch.randn(D * B, S, 64, device="mps")
        A = layers.delta_pattern(la_m, torch.cat([x_pre.repeat_interleave(B, 0), x_suf], 1), need_gate=False)
        A = A.A[:, :, P + 1:].abs()
        key = layers.delta_pattern_suffix_key(la_m, layers.delta_pattern_prefix(la_m, x_pre), x_suf)
    for name in ("A", "c", "q0", "k0", "gate"):
        assert rel(getattr(got, name).cpu(), getattr(want, name)) < 1e-4, name
    assert rel(key, (A[..., P] / A.sum(-1).clamp_min(1e-30)).mean(-1)) < 1e-4


@pytest.mark.parametrize("dk,dv", [(32, 32), (24, 48), (128, 128)])
def test_qk_sides_match_loop(dk: int, dv: int):
    """``mps_kernels.delta_sides`` against ``qk_neurons._rule`` on CPU, including ``keep``, ``final``,
    prefix continuation and document-major broadcast."""
    la = delta_layer(dk, dv)
    with torch.no_grad():
        la.A_log.copy_(torch.empty_like(la.A_log).uniform_(0.02, 0.5).log())
        la.dt_bias.uniform_(-1, 1)
    x, P = torch.randn(3, 70, 64), 40
    with torch.no_grad():
        want = qk_neurons.sides(la, x, keep=True, final=True)
        pre = qk_neurons.sides(la, x[:, :P], final=True)["state"]
        la_m = la.to("mps")
        got = qk_neurons.sides(la_m, x.to("mps"), keep=True, final=True)
        pre_m = qk_neurons.sides(la_m, x[:, :P].to("mps"), final=True)["state"]
        cont = qk_neurons.sides(la_m, x[:, P:].to("mps"), state=pre_m)
        B_rep = 4
        x_suf = torch.randn(3 * B_rep, 17, 64, device="mps")
        cont_bc = qk_neurons.sides(la_m, x_suf, state=pre_m)
        cont_rep = qk_neurons.sides(la_m, x_suf, state=(pre_m[0].repeat_interleave(B_rep, 0),
                                                        pre_m[1].repeat_interleave(B_rep, 0)))
    for name in ("key", "read", "o", "u", "gr"):
        assert rel(got[name].cpu(), want[name]) < 1e-5, name
    assert rel(got["state"][0].cpu(), want["state"][0]) < 1e-5 and rel(pre_m[0].cpu(), pre[0]) < 1e-5
    for name in ("read", "o"):
        assert rel(cont[name].cpu(), want[name][:, P:]) < 1e-5, name
        assert rel(cont_bc[name], cont_rep[name]) < 1e-5, f"broadcast {name}"


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("signed", [True, False])
def test_stats_and_hist_matches_bucketize(dtype, signed):
    """``mps_kernels.stats_and_hist`` matches exact ``torch.bucketize`` + ``index_add_`` bit-for-bit
    across dtypes, including boundary powers of two, zeros and subnormals."""
    torch.manual_seed(0)
    edges = torch.tensor([0.0] + [2.0 ** (k / 4) for k in range(-40, 41)], device="mps", dtype=torch.float32)
    nb = len(edges) + 1
    raw = torch.from_numpy((np.arange(65536, dtype=np.uint32) << 16).view(np.float32).copy())
    bins = ((raw < 0).int() * nb + torch.bucketize(raw.abs(), edges.cpu())).int().to("mps")
    P, N = 1500, 197
    x = torch.randn(P, N, device="mps", dtype=torch.float32) * 3.0
    if not signed:
        x = x.abs()
    special = torch.cat([
        edges, -edges if signed else edges,
        torch.tensor([0.0, -0.0, 1e-38, -1e-38, 1e-7, -1e-7, 2.0 ** 10, -(2.0 ** 10), 1e4, -1e4], device="mps"),
    ])
    if not signed:
        special = special.abs()
    x[:len(special), 0] = special
    x[:len(special), 1] = torch.nextafter(special, torch.full_like(special, float("inf")))
    x[:len(special), 2] = torch.nextafter(special, torch.full_like(special, float("-inf")))
    xd = x.to(dtype)
    xf = xd.float()
    sum_out = torch.zeros(N, device="mps", dtype=torch.float32)
    sumsq_out = torch.zeros(N, device="mps", dtype=torch.float32)
    cnt_out = torch.zeros((2, nb, N) if signed else (nb, N), device="mps", dtype=torch.int32)
    mps_kernels.stats_and_hist(xd, bins, edges, sum_out, sumsq_out, cnt_out)
    b = torch.bucketize(xf.abs(), edges, out_int32=True)
    if signed:
        b = b + nb * (xf < 0).int()
    cnt_want = torch.zeros_like(cnt_out)
    cols = torch.arange(N, device="mps", dtype=torch.int32)
    cnt_want.view(-1).index_add_(0, (b * N + cols).flatten(), torch.ones(xd.numel(), dtype=torch.int32, device="mps"))
    assert torch.equal(cnt_out, cnt_want), f"max bin diff {(cnt_out - cnt_want).abs().max().item()}"
    assert rel(sum_out, xf.sum(0)) < 1e-5
    assert rel(sumsq_out, xf.pow(2).sum(0)) < 1e-5


def test_mps_compiled_transport_matches_eager():
    """MPS ``torch.compile`` in ``transport._step`` matches eager on both R-lens and S-lens."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=32)
    stack = Qwen3ForCausalLM(cfg).model.to("mps", dtype=torch.bfloat16).eval().requires_grad_(False)
    ids = torch.randint(0, 64, (48,))
    orig = transport._step
    for lens in ("R", "S"):
        targets = {"out": 1, "mid": 2} if lens == "R" else {"mid": 2, "out": 2}
        acc_c = transport.Accumulator(targets, 128, device="mps")
        transport.lens_doc(lens, stack, ids, acc_c, 0, dim_batch=64)
        transport._step = lambda step, device: step
        try:
            acc_e = transport.Accumulator(targets, 128, device="mps")
            transport.lens_doc(lens, stack, ids, acc_e, 0, dim_batch=64)
        finally:
            transport._step = orig
        for k in targets:
            assert rel(acc_c.sums[(k, 0)], acc_e.sums[(k, 0)]) < 5e-3, (lens, k)
