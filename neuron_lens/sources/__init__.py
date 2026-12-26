"""What drives a neuron pole when it fires, of every kind: an exact split of its activation over its sources (findings §12).

At a firing of an MLP neuron of layer ``M`` at position ``t``, its MLP input is the residual ``x`` there,
normalized, and ``x`` is a sum: the embedding, every head's write at layers ≤ ``M`` and every MLP neuron's at
layers < ``M``, all at ``t``. Holding the norm's scale and the activation's ratio ``s = φ(g)/g`` (RelP's rules),
the gate and up pre-activations ``g``, ``u`` split exactly over these sources, and so does the activation
by the half rule: source X contributes ``½ s (g u_X + u g_X)``, and the contributions sum to
``a = φ(g) u``. A share is a contribution over ``a``.

What a model does to a write on its way to ``x`` is ``arch``'s: a norm after the attention or the MLP divides
it by that output's RMS at the position, and a layer scalar multiplies everything the layer passes on. At one
firing these are numbers, so the sum stays exact (``Stream``).

A head has three inputs where an MLP neuron has one read direction, and at one firing each becomes a read of the
residual entering its layer, at a position or several (``HeadSources``). The sources of each are the embedding, and
the heads and MLP neurons of earlier layers, at those positions.

- **Value** (``v``, what it copies): with the attention pattern, the norms' scales, an output gate and the head's own
  output ``o`` held, ``o`` is linear in the residual at every position it attends to. A source's share is its part of
  ``o`` along ``o``, and the shares sum to 1. A Gated DeltaNet's head mixes its values through ``A`` (``o = A v``,
  ``layers.delta_pattern``), each value a SiLU of a causal convolution over the four positions up to it: with ``A``,
  SiLU's ratio ``σ(c)`` and the output's gate (its norm's scale and ``silu(z)``) held, ``o`` is linear in the residual
  at every position up to the query, and splits the same way. Its query, key, write strength and decay set ``A``
  together, a split this table leaves for later: a DeltaNet head's ``q`` and ``k`` columns are empty.
- **Query** and **key** (``q``, ``k``, why it looks there): the score ``q_t · k_s`` is bilinear. The number split is the
  most attended key's margin (past the sink) over the mean of the keys (past the sink), so ``q`` splits it over the
  sources at the query's position with the keys held, and ``k`` over the sources at the keys' positions with the query
  held. Each sums to 1, exactly for the score and to first order for the pattern it sets.

An OV neuron (``OVSources``) has two inputs, read as a head's are: its value, a head's value along its own
channel of what the head mixes, and its gate's pre-activation at its position. Its reads are one row of the residual each,
weighted by position, so a document's firings split together. In a model with OV neurons, a source's part in an
upstream head is also kept by OV neuron (``Stream.ov_top``), each in the pole its activation's sign gives.

A model with biases (GPT-NeoX) adds a constant source, ``const``: the residual's bias writes, read as the rest are, and
the read's own constant (an ungated MLP neuron's ``W_in β + b_in``, a head's ``W β + b`` for its value, query and key, ``β``
the LayerNorm's bias). With it the shares still sum to 1. An ungated activation ``φ(g) g`` splits as ``g`` does (the
identity rule; no half rule), and in a parallel block (GPT-NeoX's) a layer's MLP reads its input, so its heads' sources
are the earlier layers'. Where the norms are LayerNorms, the reads are centred and the scale is ``1 / std``.
"""

from neuron_lens.sources.fp32 import Fp32Cast, fp32_layer, load_fp32_stack, remove_fp32, restore_fp32
from neuron_lens.sources.fused import run_fused
from neuron_lens.sources.heads import HeadSources
from neuron_lens.sources.mlp import ExpertSources, Sources
from neuron_lens.sources.ov import OVSources, acts_at, keep_top
from neuron_lens.sources.qk import KQSources, QKSources
from neuron_lens.sources.stream import (
    CHANNELS,
    FIRE,
    PIECE,
    RANK,
    RANK_WITH,
    ROWS,
    SHARES,
    Held,
    Stream,
    _input_norm,
    acts_column,
    by_id,
    fires_with,
    head_list,
    joined,
    mean_top,
    merged,
    mixer_parts,
    pole_list,
    ranked,
    split,
    times,
    top_by_row,
)

__all__ = [
    "CHANNELS", "FIRE", "PIECE", "RANK", "RANK_WITH", "ROWS", "SHARES",
    "ExpertSources", "Fp32Cast", "HeadSources", "Held", "KQSources", "OVSources",
    "QKSources", "Sources", "Stream",
    "acts_at", "acts_column", "by_id", "fires_with", "fp32_layer", "head_list",
    "joined", "keep_top", "load_fp32_stack", "mean_top", "merged", "mixer_parts",
    "pole_list", "ranked", "remove_fp32", "restore_fp32", "run_fused", "split", "times", "top_by_row",
]
