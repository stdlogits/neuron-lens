"""Each MLP neuron's read and write directions as the residual sees them, across models, for the
catalog stages (``08_reads.py``, ``14_media_tables.py``, ``16_edges.py``) and the checks (``checks/reads_at_firings.py``).
``poles`` gives them in the residual's metric (``neuron_lens.metric``): the covector a pole reads with and its vector.

An MLP neuron ``n`` of layer ``L`` reads the MLP input through its gate and up rows times the norm that
feeds the MLP (Qwen3: ``post_attention_layernorm``; Gemma 4: ``pre_feedforward_layernorm``), and
writes column ``n`` of ``down_proj``. Gemma 4's MLP output then passes a post-feedforward RMSNorm,
whose scale the LN rule holds constant, and the layer's residual is multiplied by its
``layer_scalar``: what reaches the residual is ``s · γ_post ⊙ W_down[:, n]``, the write the
catalog reads. Qwen3's is ``W_down[:, n]`` itself. GPT-NeoX's MLP is ungated, ``W_out GELU(W_in x + b)``: its input
row plays the gate's part (``gate``; no ``up``), each neuron has one pole (``geometry.n_poles``), and its rows are
``centre``d, as its LayerNorm reads the centred residual.
"""

import torch

from neuron_lens.estimator import metric
from neuron_lens.models import anatomy, projections
from neuron_lens.models.geometry import centre, layout
from neuron_lens.models.projections import norm_scale
from neuron_lens.models.registry import text_config
from neuron_lens.models.weights import tensors


def mlp_names(model_id: str, layer: int) -> dict:
    """A dense MLP's tensor names in the checkpoint (``anatomy``): ``gate``, ``up`` (gated MLPs), ``down``, and the
    norm that feeds it (``norm``; none where it reads the residual itself, OLMo 2 and 3), the norm on its output
    (``post``: Gemma 4, OLMo) and the layer's scalar (``scalar``: Gemma 4), where the layer has them."""
    p = anatomy.layer_parts(model_id, layer)
    w = lambda path, what="weight": anatomy.weight_name(model_id, layer, path, what)
    names = {"gate": w(p.gate), "down": w(p.down)}
    for key, path in (("up", p.up), ("norm", p.n2), ("post", p.post2)):
        if path is not None:
            names[key] = w(path)
    if p.scalar is not None:
        names["scalar"] = w(p.scalar, "")
    return names


def expert_weights(model_id: str, layer: int, dev="cpu") -> dict:
    """A sparse MLP's weights from the checkpoint, in fp32: ``gate_up`` ``[E, 2I, d]`` (per expert its gate rows, then its
    up rows) and ``down`` ``[E, d, I]``, from fused tensors (Qwen3.5's ``experts.gate_up_proj``) or one set per expert
    (Qwen3-MoE's and OLMoE's ``experts.<e>.gate_proj``); the shared expert's ``shared_gate``, ``shared_up`` ``[Is, d]``,
    ``shared_down`` ``[d, Is]`` and its sigmoid gate's row ``shared_gate_row`` ``[1, d]``, where the layer has them."""
    keys, pre = anatomy.checkpoint_keys(model_id), f"{anatomy.stack_prefix(model_id)}layers.{layer}.mlp."
    if pre + "experts.gate_up_proj" in keys:
        names = {"gate_up": pre + "experts.gate_up_proj", "down": pre + "experts.down_proj"}
        w = tensors(model_id, sorted(names.values()))
        out = {k: w[n].float().to(dev) for k, n in names.items()}
    else:
        E = sum(1 for k in keys if k.startswith(pre + "experts.") and k.endswith(".gate_proj.weight"))
        names = [pre + f"experts.{e}.{part}_proj.weight" for e in range(E) for part in ("gate", "up", "down")]
        w = tensors(model_id, names)
        get = lambda e, part: w[pre + f"experts.{e}.{part}_proj.weight"].float()
        out = {"gate_up": torch.stack([torch.cat([get(e, "gate"), get(e, "up")]) for e in range(E)]).to(dev),
               "down": torch.stack([get(e, "down") for e in range(E)]).to(dev)}
    shared = {f"shared_{part}": pre + f"shared_expert.{part}_proj.weight" for part in ("gate", "up", "down")}
    if shared["shared_gate"] in keys:
        if pre + "shared_expert_gate.weight" in keys:
            shared["shared_gate_row"] = pre + "shared_expert_gate.weight"
        w = tensors(model_id, sorted(shared.values()))
        out |= {k: w[n].float().to(dev) for k, n in shared.items()}
    return out


def n_neurons(model_id: str, layer: int) -> int:
    """A layer's MLP neurons: a dense MLP's width, or a sparse one's experts side by side (``expert · I + i``), then its
    shared expert's."""
    tc = text_config(model_id)
    if not anatomy.layer_parts(model_id, layer).sparse:
        return tc.intermediate_size
    mlp = anatomy.skeleton(model_id)[1].layers[layer].mlp
    shared = getattr(mlp, "shared_expert", None)
    return mlp.experts.num_experts * mlp.experts.intermediate_dim + (0 if shared is None else shared.down_proj.in_features)


def writes(model_id: str, layer: int, dev="cpu") -> torch.Tensor:
    """``[d, f]``: each MLP neuron's write direction as the residual sees it, loading only ``down_proj`` (and any
    post-MLP norm / layer scalar) without loading ``gate_proj`` or ``up_proj``."""
    p, lay = anatomy.layer_parts(model_id, layer), layout(model_id)[layer]
    if p.sparse:
        keys, pre = anatomy.checkpoint_keys(model_id), f"{anatomy.stack_prefix(model_id)}layers.{layer}.mlp."
        if pre + "experts.down_proj" in keys:
            w = tensors(model_id, [pre + "experts.down_proj"])
            dn = w[pre + "experts.down_proj"].float().to(dev)
        else:
            E = sum(1 for k in keys if k.startswith(pre + "experts.") and k.endswith(".down_proj.weight"))
            names = [pre + f"experts.{e}.down_proj.weight" for e in range(E)]
            w = tensors(model_id, names)
            dn = torch.stack([w[n].float() for n in names]).to(dev)
        write = dn.transpose(0, 1).reshape(dn.shape[1], -1)
        sh_name = pre + "shared_expert.down_proj.weight"
        if sh_name in keys:
            write = torch.cat([write, tensors(model_id, [sh_name])[sh_name].float().to(dev)], 1)
        bg = projections.branch_gain(model_id, layer, "mlp")
        return write if bg == 1.0 else bg * write
    nm = mlp_names(model_id, layer)
    want = [nm[k] for k in ("down", "post", "scalar") if k in nm]
    w = {k: v.float().to(dev) for k, v in tensors(model_id, sorted(want)).items()}
    write = w[nm["down"]]
    if p.post2 is not None:
        write = norm_scale(model_id, lay, p.post2, dev)[:, None] * write
    if "scalar" in nm:
        write = w[nm["scalar"]].reshape(()) * write
    bg = projections.branch_gain(model_id, layer, "mlp")
    if bg != 1.0:
        write = bg * write
    return centre(write, model_id, 0)


def directions(model_id: str, layer: int, dev="cpu") -> dict:
    """``write`` ``[d, f]`` (the direction each neuron adds to the residual; where a norm follows the MLP, Gemma 4's
    and OLMo's, its size at a position also scales with that norm there), and the read rows ``gate``, ``up``
    ``[f, d]`` times the MLP input norm's scale (``projections.norm_scale``; none in OLMo 2 and 3), ``centre``d, in fp32; no
    ``up`` for an ungated MLP."""
    p, lay = anatomy.layer_parts(model_id, layer), layout(model_id)[layer]
    if p.sparse:  # experts side by side, then the shared expert (n_neurons)
        w = expert_weights(model_id, layer, dev)
        E, I2, d = w["gate_up"].shape
        g = norm_scale(model_id, lay, p.n2, dev)
        gate, up = w["gate_up"][:, :I2 // 2].reshape(-1, d), w["gate_up"][:, I2 // 2:].reshape(-1, d)
        write = w["down"].transpose(0, 1).reshape(d, -1)  # [d, E·I]
        if "shared_gate" in w:
            gate, up = torch.cat([gate, w["shared_gate"]]), torch.cat([up, w["shared_up"]])
            write = torch.cat([write, w["shared_down"]], 1)
        if g is not None:
            gate, up = gate * g, up * g
        bg = projections.branch_gain(model_id, layer, "mlp")
        if bg != 1.0:
            write = bg * write
        return {"write": write, "gate": gate, "up": up}
    nm = mlp_names(model_id, layer)
    w = {k: v.float().to(dev) for k, v in tensors(model_id, sorted(nm.values())).items()}
    g = norm_scale(model_id, lay, p.n2, dev)
    write = w[nm["down"]]
    if p.post2 is not None:
        write = norm_scale(model_id, lay, p.post2, dev)[:, None] * write
    if "scalar" in nm:
        write = w[nm["scalar"]].reshape(()) * write
    bg = projections.branch_gain(model_id, layer, "mlp")
    if bg != 1.0:
        write = bg * write
    rows = {k: w[nm[k]] if g is None else w[nm[k]] * g for k in ("gate", "up") if k in nm}
    return {"write": centre(write, model_id, 0), **{k: centre(v, model_id) for k, v in rows.items()}}


def softcap(model_id: str) -> float | None:
    """The final logits' softcap (Gemma: ``30 · tanh(x / 30)``), or ``None``."""
    return getattr(text_config(model_id), "final_logit_softcapping", None)


def read_rows(a: torch.Tensor, b: torch.Tensor, lobe: torch.Tensor) -> torch.Tensor:
    """``[2f, d]``, the poles' read directions, ``+`` poles then ``−``, from the unit gate and up rows
    ``a``, ``b`` ``[f, d]``: ``â ± b̂``, and the up row alone, ``∓b̂``, for the poles on SiLU's negative lobe
    (``lobe``, ``catalog.lobe_signs``). There SiLU is nearly flat, so the activation follows ``up``, opposite
    in sign to the pole, and which way of the gate raises it varies from pole to pole (findings §7)."""
    return torch.where(lobe.to(a)[:, None] < 0, torch.cat([-b, b]), torch.cat([a + b, a - b]))


def poles(model_id: str, layer: int, lobe: torch.Tensor, dev="cpu", J: torch.Tensor | None = None,
          sigma_in: torch.Tensor | None = None) -> dict:
    """A layer's neurons in the residual's metric (``neuron_lens.estimator.metric``, findings §29): ``write`` ``[d, f]``; ``a``, ``b``
    ``[f, d]``, the gate and up rows times the MLP input norm (covectors) at unit length in the metric; ``cov`` ``[2f, d]``,
    the poles' read covectors (``read_rows``), what the S-lens pulls back and a write meets; ``s2`` ``[d, d]``, the metric at
    the MLP input. With the raw R-lens at the MLP input ``J`` (``R_mid``) and its canonical input Hessian ``sigma_in``,
    also ``vec`` ``[2f, d]``, the vectors the R-lens transports: the gate and up rows each at unit length in
    ``G = metric.read_metric(model_id, J, s2, sigma_in)``, combined as ``read_rows`` does, through ``G``, at unit length.
    An ungated MLP has no ``b``, and its poles' rows are ``a`` (``[f, d]``: one pole a neuron)."""
    w = directions(model_id, layer, dev)
    s2 = metric.s2(model_id, "mid", layer, dev)
    a, b = (w[k] / metric.cov_norm(w[k], s2).clamp_min(1e-30) if k in w else None for k in ("gate", "up"))
    cov = a if b is None else read_rows(a, b, lobe)
    out = {"write": w["write"], "a": a, "b": b, "cov": cov, "s2": s2}
    if J is not None:
        if sigma_in is None:
            raise ValueError("sigma_in is required when J is provided to mlp.poles")
        G = metric.read_metric(model_id, J.to(dev), s2, sigma_in.to(dev))
        unit = lambda x: x / ((x @ G) * x).sum(1, keepdim=True).clamp_min(1e-30).sqrt()
        rows = unit(w["gate"]) if b is None else read_rows(unit(w["gate"]), unit(w["up"]), lobe)
        out["vec"] = metric.to_vector(rows, G)
    return out


def write_cosines(write: torch.Tensor, a: torch.Tensor, b: torch.Tensor, lobe: torch.Tensor,
                  s2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(cos_gate, cos_up)``, ``[2f]`` each: the cosine, in the metric ``s2``, of each pole's write with the gate and up
    rows (``poles``' unit ``a``, ``b``), each on the side its firings sit (the gate below zero on the negative lobe, ``up``
    opposite the pole there), positive where the pole writes toward them. Ungated (``b`` None): ``[f]`` with the input
    row, and NaN for ``up``."""
    w = write.T / metric.vec_norm(write.T, s2).clamp_min(1e-30)
    x = (w * a).sum(1)
    if b is None:
        return x, torch.full_like(x, float("nan"))
    y = (w * b).sum(1)
    return torch.cat([x, -x]) * lobe.to(x), torch.cat([y, y]) * lobe.to(x)


def orthogonal_write(write: torch.Tensor, a: torch.Tensor, b: torch.Tensor, s2: torch.Tensor) -> torch.Tensor:
    """``[d, f]``: each write minus its parts along its neuron's gate and up patterns (``s² ⊙ a``, ``s² ⊙ b``), so that
    neither row reads it, what it adds beyond anything it reads (``a``, ``b`` unit in the metric ``s2``, as ``poles``;
    ungated, ``b`` None: minus its part along ``s² ⊙ a`` alone)."""
    pa, w = metric.vector(a, s2), write.T
    if b is None:
        return (w - (a * w).sum(1, keepdim=True) * pa).T
    pb = metric.vector(b, s2)
    g = (a * pb).sum(1)
    ra, rb = (a * w).sum(1), (b * w).sum(1)
    det = (1 - g.pow(2)).clamp_min(1e-6)
    alpha, beta = (ra - g * rb) / det, (rb - g * ra) / det
    return (w - alpha[:, None] * pa - beta[:, None] * pb).T
