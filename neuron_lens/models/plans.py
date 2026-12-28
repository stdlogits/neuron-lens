"""Reading plans and depth bands per model (findings §8).

Run ``python -m neuron_lens.models.plans`` after changing ``PLANS`` to rewrite ``data/summary/depth.json``."""
import dataclasses
import json
from dataclasses import dataclass

from neuron_lens.paths import SUMMARY


def _stem(model_id: str) -> str:
    return model_id.split("/")[-1].lower()



@dataclass(frozen=True)
class Plan:
    """A model's reading plan (findings §8): which read a label card shows at each depth, and the depth edges the bands
    are cut from. The input edges were set by reading: two raters of different lineages rated each weight read's coherence,
    blind to the lens, at 15-16 layers of each model (``checks/depth_reads.py``), and the plan takes the most coherent.
    The write read is the R-lens's at every depth (it also predicts steering, §3, §19). The head lines follow each
    model's census of head reads (§10, §11, §19); the next-word edge is Qwen3-8B's L21 at the same relative depth in the
    other Qwen3 sizes, and Gemma 4's L33 (§15). Qwen3.5's and OLMo 3's next-word edges come from their census of reads
    at firings (§8, ``checks/reads_at_firings.py``): the first layer where ``write_R`` names what follows the firings
    for over 10% of poles (the same rule puts Qwen3-8B's at L23, two layers after the edge above). OLMo 3's head edges
    follow its census of head reads; Qwen3.5's are the Qwen3 ladder's at the same relative depth, and its census of
    heads finds their weight reads weak at every depth (§31), so its cards take one head line throughout. Olmicro's sizes
    were rated as Qwen3.5's were (a size between two rated ones of its depth takes their input edges) and take their
    next-word edges from their census; their steering follows ``write_R`` at every depth (median r 0.54 and up), so they
    have no write edge, but for the 2.7B's L0 (0.27), and their heads, gated, take Qwen3.5's head edges at the same
    relative depth. Olmo Hybrid's Instruct DPO, the checkpoint labelled, was rated and edged in the same way.
    OV neurons (§31) take an input edge of their own for both their reads, rated the same way
    (``checks/depth_reads.py --site ov``): the value's and the gate's S read through ``ov_s_last``, the MLP
    neurons' ``s_last`` unless their rating puts it elsewhere (Qwen3.5-0.8B's and 2B's agree with their MLP neurons', the 4B's comes
    three layers earlier), their R read after, the gate at every depth (``ov_reads``); from ``late`` a card shows the value's S read beside its R read, since a late
    value often carries a token to copy, whose form the S-lens names. The depth bands
    (``bands``) and the site's are cut from these edges."""
    layers: int
    s_last: int  # the input read is the S-lens's through this layer (-1: at no depth)
    assoc_last: int  # then the R-lens's, which here often names a concept associated with the firings, through this layer
    write_edge: int  # before this layer steering follows the write read less closely (0: no such layers)
    late: int  # writes from this layer often name the next word (§5)
    heads_early: int  # the early heads' OV read is ``heads_early_read``'s through this layer
    heads_late: int  # the late heads' band from this layer
    s_read: str = "read_S"  # the S-lens input read: plain, or its z read (Qwen3-4B)
    heads_early_read: str = "ov_S"
    ov_s_last: int | None = None  # OV neurons' value and gate S reads through this layer (None: ``s_last``)


_SPROUT_PLAN = Plan(16, s_last=15, assoc_last=15, write_edge=0, late=12, heads_early=3, heads_late=12)


PLANS = {
    "qwen3-0.6b": Plan(28, s_last=5, assoc_last=8, write_edge=0, late=16, heads_early=3, heads_late=20),
    "qwen3-1.7b": Plan(28, s_last=9, assoc_last=18, write_edge=0, late=16, heads_early=3, heads_late=20),
    "qwen3-4b": Plan(36, s_last=5, assoc_last=8, write_edge=3, late=21, heads_early=4, heads_late=26, s_read="read_S_z"),
    "qwen3-8b": Plan(36, s_last=3, assoc_last=8, write_edge=4, late=21, heads_early=8, heads_late=28),
    "qwen3-14b": Plan(40, s_last=8, assoc_last=11, write_edge=7, late=23, heads_early=4, heads_late=28),
    "gemma-4-12b": Plan(48, s_last=-1, assoc_last=19, write_edge=11, late=33, heads_early=13, heads_late=33,
                        heads_early_read="ov_R"),
    # rated: read_S the more coherent at L0 and level at L3-L4, read_R from L5 (1.25 against 0.56); read_R agrees with
    # the contexts for 25-62% of poles through L11 and 75-88% at L13 and L16 (the census of reads at firings alone put
    # s_last at L6); write_R over 10% from L14 (0.03, 0.14, 0.18, 0.35 at L13-L16). OV neurons (Claude and
    # Gemini, 12 layers, Pearson 0.87): value_S ahead through L3 (1.31 against 0.62), value_R from L5; gate_S ahead at
    # L1 (1.25 against 1.00), gate_R from L3 (0.88-1.19 at the DeltaNet layers from L5)
    "qwen3.5-2b": Plan(24, s_last=4, assoc_last=11, write_edge=0, late=14, heads_early=3, heads_late=17),
    # rated (Claude and Gemini, 16 layers, Pearson 0.85): read_S the more coherent through L8 (1.19-1.44 against
    # 0.56-1.06), read_R from L9 (1.44 against 0.81); read_R agrees with the contexts for 31-56% of poles through L15 and
    # 75-100% at L16 and L18, so its association line runs to L15 and motor (from L14) holds. write_R over 10% from L14
    # (0.04, 0.12, 0.13, 0.25 at L13-L16); steering's median r is 0.60 at L0. Its census has the 2B's shape, the head
    # edges the 2B's. OV neurons (Claude and Gemini, 12 layers, Pearson 0.86): the value's and the gate's S read
    # level with or ahead of their R read through L7 (value 1.50 against 1.12 there), the R read ahead from L9 (value
    # 1.31 against 0.88, gate 1.25 against 0.75)
    "qwen3.5-0.8b": Plan(24, s_last=8, assoc_last=15, write_edge=0, late=14, heads_early=3, heads_late=17),
    # rated (Claude and Gemini, 16 layers, Pearson 0.89): read_S the more coherent through L4 (0.69-0.94 against
    # 0.44-0.69) and level with read_R at L6-L7, where the census names peak tokens with read_S for 31% of poles against
    # 5%; read_R from L8 (0.50-1.44 against 0.06-0.81). read_R agrees with the contexts for 19-50% of poles through L22
    # and 69% at L24, so its association line runs to L22 and motor (from L20) holds. write_R over 10% from L20 (0.04,
    # 0.06, 0.17 at L18-L20). Head edges at the Qwen3 ladder's relative depth. OV neurons (Claude and Gemini, 12
    # layers, Pearson 0.85) switch earlier than its MLP neurons: value_S and gate_S ahead at L1 (0.69 and 1.31 against 0.38
    # and 0.56), level or behind at L3, value_R ahead from L5 (0.62-1.06 against 0.06-0.50 at L5-L7), gate_R from L3
    "qwen3.5-4b": Plan(32, s_last=7, assoc_last=22, write_edge=0, late=20, heads_early=3, heads_late=23, ov_s_last=4),
    # rated (Claude and Gemini, 16 layers, Pearson 0.89): read_S the more coherent at L0 (0.94 against 0.50) and level
    # with read_R at L2 (0.69), where the census of reads at firings still favours it (0.49 of firing poles against
    # 0.34); read_R from L4 (0.50-2.00 against 0.00-0.50), five layers earlier than in the 4B. read_R agrees with the
    # contexts for 12-75% of poles through L18 and 75-100% at L20-L22, so its association line runs to L18, and motor
    # from L19. write_R over 10% from L19 (0.04, 0.08, 0.12 at L17-L19). Head edges as the 4B's. OV neurons
    # (Claude and Gemini, 12 layers, Pearson 0.88): value_S and gate_S ahead at L1 (1.12 and 0.94 against 0.44 and
    # 0.62), value_R ahead from L3 (0.75 against 0.44; 1.12 against 0.12 at L7), so they take the MLP neurons' edge
    "qwen3.5-9b": Plan(32, s_last=2, assoc_last=18, write_edge=0, late=19, heads_early=3, heads_late=23),
    # rated (Claude and Gemini, 16 layers): read_S the more coherent at L0, L7 and L9 (0.44-0.56 against 0.12-0.31), read_R
    # at L3 and from L11, and the census names peak tokens with read_S at L0-L2 and L10 (0.49 against 0.04); read_R agrees
    # with the contexts for 0-50% of poles through L27 and 69-75% at L31-L36. Its write and next-word edges are its base's,
    # where its steering also turns (median r 0.08 to 0.36 at L11, 0.55 to 0.65 at L33), and its heads' census has its
    # base's shape (OV·R past chance only late)
    "gemma-4-12b-it": Plan(48, s_last=10, assoc_last=30, write_edge=11, late=33, heads_early=13, heads_late=33,
                           heads_early_read="ov_R"),
    # rated (Claude and Gemini, 16 layers, Pearson 0.84): read_S the more coherent through L7 (0.56-1.19 against
    # 0.19-0.31; read_S_z ahead at L7, behind at L0) and level with read_R at L9-L10, where the census still names peak
    # tokens with read_S for 42-62% of poles against 1-2%; read_R from L13, agreeing with the contexts for 25-50% of
    # poles through L24 and 75-81% at L27-L29. write_R over 10% from L19 (0.07 at L18, 0.14 at L19); steering's median r
    # passes 0.4 at L9 (0.24-0.38 at L1-L8). The heads' census: OV·S past p 0.05 for 25-44% of heads at L0-L5 and 3-22%
    # after, OV·R for 22-59% from L18, QK·S highest at L24-L25
    "olmo-3-7b-instruct": Plan(32, s_last=10, assoc_last=26, write_edge=9, late=19, heads_early=5, heads_late=24),
    # rated (Claude and Gemini, 10 layers over two rounds, Pearson 0.84): read_S the more coherent through L6 (0.81-1.50
    # against 0.00-0.88) and level with read_R at L7-L9 (1.00-1.06 against 0.94-1.12), where read_R agrees with the
    # contexts for more poles from L8 (0.53-0.62 against 0.31-0.50); the census names peak tokens with read_S for 45-83%
    # of firing poles at every depth against 5-10%. write_R over 10% from L5 (0.06 at L4, 0.10 at L5, 0.21 at L6), and
    # steering follows it at every depth (median r 0.73-1.00). OV neurons (10 layers, Pearson 0.83): value_S ahead
    # or level at every depth (0.84-1.62 against 0.00-1.06), furthest at the global attention layers L4 and L9, where the
    # census names the firing token with it for 77-92% of poles; gate_S ahead but at L6-L7 (0.81-1.31 against 1.31-1.50)
    "olmicro-275m-base": Plan(10, s_last=7, assoc_last=9, write_edge=0, late=5, heads_early=1, heads_late=7, ov_s_last=9),
    # not rated: the 810M's input edges (the same 15 layers, and a census of the same shape: read_S names peak tokens for
    # 29-91% of firing poles against 1-16%); write_R over 10% from L8 (0.08 at L7, 0.22 at L8)
    "olmicro-450m-base": Plan(15, s_last=9, assoc_last=14, write_edge=0, late=8, heads_early=2, heads_late=11),
    # rated (Claude and Gemini, 13 layers over two rounds, Pearson 0.82): read_S ahead of or level with read_R through L9
    # (0.38-1.25 against 0.12-1.06; level at L2, L5-L6 and L9), read_R from L10, agreeing with the contexts for more poles
    # at every layer from there (0.25-0.75 against 0.00-0.44), though read_S stays about as coherent (0.56-0.94 against
    # 0.44-1.06) and the census names peak tokens with it for 21-40% of firing poles against 3-6%. write_R over 10% from
    # L8 (0.05 at L7, 0.14 at L8), and steering follows it at every depth (median r 0.67-1.00). OV neurons (13
    # layers, Pearson 0.86): value_S ahead at the global attention layers (L4, L9, L14: 0.88-1.38 against 0.19-0.75) and
    # level with value_R at the DeltaNet layers (R ahead at L6 and L10), gate_S ahead through L4 and level after (R ahead
    # at L10-L11): they take the MLP neurons' edge, the value's S read shown beside its R read from L10
    "olmicro-810m-base": Plan(15, s_last=9, assoc_last=14, write_edge=0, late=8, heads_early=2, heads_late=11),
    # rated (Claude and Gemini, 15 layers over two rounds, Pearson 0.82): read_S the more coherent through L11 (0.75-1.06
    # against 0.25-0.88 from L1; L0's lists are incoherent under both), read_R from L12 (1.25 against 0.50), agreeing with
    # the contexts for at least as many poles at every rated layer from there (0.38-0.88 against 0.06-0.62); the two are
    # level in coherence at L13-L18, and the census names peak tokens with read_S for 16-38% of firing poles there against
    # 8-24%. write_R over 10% from L12 (0.06 at L11, 0.11 at L12), and steering follows it at every depth (median r
    # 0.54-1.00). OV neurons (17 layers, Pearson 0.86): value_S ahead at most depths (value_R at L6, L9, L12 and
    # L14), gate_S through L9 and at L13-L14, gate_R at L11-L12 and L15-L18 (1.06-1.75 against 0.75-1.31): they take
    # the MLP neurons' edge, the value's S read shown beside its R read from L12
    "olmicro-1.4b-base": Plan(20, s_last=11, assoc_last=19, write_edge=0, late=12, heads_early=2, heads_late=14),
    # rated (Claude and Gemini, 14 layers over two rounds, Pearson 0.80): read_S ahead at L0, L3 and L12 (0.69-0.94
    # against 0.12-0.44), and the census names peak tokens with it for 37-97% of firing poles through L9 against 1-3%,
    # though read_R rated ahead at L6 and L9 (0.59-1.06 against 0.34-0.81); read_R from L13, agreeing with the contexts
    # for more poles at every rated layer from there (0.25-0.56 against 0.12-0.31), while read_S stays as coherent
    # (0.69-1.06 against 0.44-0.94); read_R never agrees for most poles, so the association band runs to the end, the
    # one Olmicro size with one. write_R over 10% from L18 (0.04 at L16, 0.08 at L17, 0.16 at L18); steering follows it
    # from L1 (median r 0.43-1.00; 0.27 at L0). OV neurons (17 layers, Pearson 0.85): value_S ahead or level at
    # most depths through L18 (value_R at L7 and L14: 0.88-1.12 against 0.56-0.62), the R read ahead at L19, L22 and
    # L29 but the S read at the global L24 (0.94 against 0.50; the census names the firing token with it for 77% of
    # poles there); gate_S ahead through L7 and at L14-L17 (0.81-0.94 against 0.25-0.50): their S read runs to L17, past
    # the MLP neurons' edge, and the value's S read is shown beside its R read from L18
    "olmicro-2.7b-base": Plan(30, s_last=12, assoc_last=29, write_edge=1, late=18, heads_early=3, heads_late=21,
                              ov_s_last=17),
    "olmo-hybrid-instruct-dpo-7b": Plan(32, s_last=7, assoc_last=25, write_edge=8, late=22, heads_early=3, heads_late=23,
                                        s_read="read_S_z"),
    # measured on micro (L=16, 4 BAR blocks L0-3, L4-7, L8-11, L12-15): MLP read_S strong across all layers (0.75-0.96),
    # write_R strong in L12-15 (0.46) and causal steer r=0.85+ at every depth; OV value_S strong throughout, write_R
    # 0.51 in L12-15. All layers are gated so head_ov_read selects ov_R everywhere. Registered directly for all four
    # Sprout 1.1 models (not via sibling()) so labels.py inherit never copies labels across different widths/architectures.
    "sprout-1.1-btga-bgdn-pico": _SPROUT_PLAN,
    "sprout-1.1-btga-bgdn-nano": _SPROUT_PLAN,
    "sprout-1.1-btga-bgdn-micro": _SPROUT_PLAN,
    "sprout-1.1-tga-micro": _SPROUT_PLAN,
    # rated (Claude and Gemini, 15 layers over two rounds, Pearson 0.84): the S read the more coherent through L7
    # (read_S_z 0.75-1.44, read_S 0.69-1.06, read_R 0.00-0.88), read_R from L8 (0.62 against 0.25-0.44); read_S_z ahead
    # of read_S or level at every layer rated through L7 (0.96 against 0.81 on average, agreeing with the contexts for
    # 58% of poles against 51%) and as literal by eye (lectures×4, ENT×9, satisfaction), so the cards show it, as
    # Qwen3-4B's do. Every read fades at L10-L14 (0.00-0.38). read_R agrees with the contexts for 0-62% of poles
    # through L25 and 75% at L27. write_R over 10% from L22 (0.07 at L21, 0.15 at L22); steering's median r passes 0.4
    # at L8 (0.09-0.28 at L0-L7) and dips at each softmax-attention layer. Its heads take Qwen3.5's 32-layer head edges
    # (its DeltaNet heads are gated). OV neurons (its DeltaNet layers', 13 layers, Pearson 0.86): value_S and
    # gate_S ahead through L6 (value 0.56-1.19 against 0.06-0.50, gate 0.56-0.94 against 0.00-0.50), value_R and gate_R
    # from L8 (0.62-0.94 against 0.25-0.56): the MLP neurons' edge (L7 is a softmax-attention layer)
}
ROLES = ("sensory", "association", "workspace", "motor")


OLMO_3 = tuple(f"allenai/Olmo-3-{s}" for s in ("1025-7B", "7B-Instruct-SFT", "7B-Instruct-DPO", "7B-Think-SFT", "7B-Think-DPO",
                                                "7B-Think"))
OLMO_HYBRID = tuple(f"allenai/Olmo-Hybrid-{s}7B" for s in ("", "Instruct-SFT-", "Think-SFT-"))


def sibling(model_id: str) -> str | None:
    """The labelled model whose labels this one carries (``10_labels.py inherit``) and whose reading plan it takes
    (``plan``): a base model's post-trained sibling, for OLMo 3's base and the other checkpoints of its two
    post-training lines the Instruct, and for Olmo Hybrid's the Instruct DPO. Gemma 4 12B's base has none: its IT's
    neurons don't track it (findings §32), so each is labelled and planned on its own. Sprout 1.1 variants each carry
    their own entry in ``PLANS`` and have no label sibling."""
    s = _stem(model_id)
    if s in map(_stem, OLMO_3):
        return "allenai/Olmo-3-7B-Instruct"
    if s in map(_stem, OLMO_HYBRID):
        return "allenai/Olmo-Hybrid-Instruct-DPO-7B"
    return model_id.removesuffix("-Base") if model_id.endswith("-Base") else None


def plan(model_id: str) -> Plan | None:
    """The model's reading plan: its own, else that of the model whose labels it carries (``sibling``; a stem without
    ``-base``, for a stem given). Qwen3's and Qwen3.5's bases share their post-trained model's (§19, §32: the same
    neurons, close reads), as OLMo 3's and Olmo Hybrid's other checkpoints share their labelled one's, whose labels
    they carry; Gemma 4 12B's base and IT each have their own, since the IT's neurons aren't its base's (§32)."""
    s, sib = _stem(model_id), sibling(model_id)
    return PLANS.get(s) or (PLANS.get(_stem(sib)) if sib else None) or PLANS.get(s.removesuffix("-base"))


def head_ov_read(model: str, layer: int, plan: Plan | None = None) -> str:
    """The head OV read selected by the reading plan at ``layer`` (``"ov_S"`` or ``"ov_R"``).

    Gated models (Qwen3.5, Olmo Hybrid, Olmicro, Sprout) always use ``"ov_R"`` because their heads' weight reads
    average out the gate (§31); models without a plan default to ``"ov_R"``. Otherwise layers through
    ``p.heads_early`` inclusive take ``p.heads_early_read`` (``"ov_S"`` on Qwen3 / OLMo 3, ``"ov_R"`` on Gemma 4)
    and later layers take ``"ov_R"``.
    """
    p = globals()["plan"](model) if plan is None else plan
    if p is None:
        return "ov_R"
    from neuron_lens.models import geometry
    if any(lay.gated for lay in geometry.layout(model)):
        return "ov_R"
    return p.heads_early_read if layer <= p.heads_early else "ov_R"


def ov_reads(p: Plan, layer: int) -> dict[str, list[str]]:
    """An OV neuron card's input reads at ``layer`` under plan ``p`` (§31): ``value``, the S-lens's through
    ``ov_s_last`` and the R-lens's after, from ``late`` with the S read beside it; ``gate``, the value's first lens (L0
    has no R read)."""
    s = layer <= (p.s_last if p.ov_s_last is None else p.ov_s_last) or layer == 0
    return {"value": ["value_S"] if s else ["value_R", "value_S"] if layer >= p.late else ["value_R"],
            "gate": ["gate_S" if s else "gate_R"]}


def qk_reads(p: Plan, layer: int, model: str | None = None) -> dict[str, list[str]]:
    """A QK neuron card's input reads at ``layer``: each side's row through the S-lens and, from L1 (or from L0 on
    BAR models, whose L0 has an R-lens read), the R-lens. The two hit rows nearly independently at every depth
    (Olmicro's and Qwen3.5's, the share both hit the product of their rates), so a card shows both; late, R reads the
    query side best."""
    has_r = bool(layer)
    if not has_r and model is not None:
        from neuron_lens.models import registry
        has_r = registry.is_bar(model)
    cols = ["read_S"] + (["read_R"] if has_r else [])
    return {"k": list(cols), "q": list(cols)}


def depth_bands(model_id: str) -> dict[str, tuple[int, int]]:
    """The model's depth bands, ``{role: (first, last)}``, cut from its reading plan at the edges where a card's read or
    its line changes: sensory while the input read is the S-lens's, association while the R-lens's carries the
    association line, workspace after, and motor from where writes often name the next word. Motor holds where it
    starts first (Qwen3-1.7B's association line runs to L18 and its next-word writes from L16: no workspace band); a
    model without an S-lens input read (Gemma 4 12B's base) has no sensory band. A model without a plan (Pythia, the
    mixtures of experts) gets quarters, named by their layers."""
    p = plan(model_id)
    if p is None:
        from neuron_lens.models.registry import text_config
        n = text_config(model_id).num_hidden_layers
        if n < 4:
            return {f"L{i}-L{i}": (i, i) for i in range(n)}
        q = n // 4
        return {f"L{lo}-L{hi}": (lo, hi) for lo, hi in ((i * q, (i + 1) * q - 1 if i < 3 else n - 1) for i in range(4))}
    role = lambda L: ("motor" if L >= p.late else "sensory" if L <= p.s_last else "association" if L <= p.assoc_last
                      else "workspace")
    out: dict[str, tuple[int, int]] = {}
    for L in range(p.layers):
        out[role(L)] = (out.get(role(L), (L, L))[0], L)
    assert list(out) == [r for r in ROLES if r in out], f"{model_id}: bands out of order"
    return out


def bands(model_id: str) -> list[tuple[int, int]]:
    """The model's depth bands, ``[(first, last)]`` in depth order (``depth_bands``), for the summaries."""
    return list(depth_bands(model_id).values())


def write_depth(path=None) -> None:
    """Every plan and its bands as JSON (``data/summary/depth.json``), for what reads them outside Python: the site's
    catalog build and its words for each band. A checkpoint that takes its sibling's plan has an entry of its own (a base
    named ``-base`` finds its post-trained model's by its name). Rerun after changing ``PLANS``: ``python -m neuron_lens.models.plans``."""
    models = dict.fromkeys([*PLANS, *map(_stem, OLMO_3 + OLMO_HYBRID)])  # and the checkpoints that take a sibling's
    out = {m: {"plan": dataclasses.asdict(plan(m)),
               "bands": [{"role": r, "first": a, "last": b} for r, (a, b) in depth_bands(m).items()]}
           for m in models}
    path = path or SUMMARY / "depth.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{path}: " + "; ".join(f"{m} " + " ".join(f"{b['role']} L{b['first']}-{b['last']}" for b in v["bands"])
                                  for m, v in out.items()))




if __name__ == "__main__":
    write_depth()
