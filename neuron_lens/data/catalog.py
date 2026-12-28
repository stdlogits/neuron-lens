"""The catalog: parquet tables under ``data/catalog/<model>/``, laid out as the release.

Every unit table starts with the same four primary key columns: ``site`` (string), ``layer`` (int16),
``unit`` (int32), and ``pole`` (int8: ``+1`` / ``−1`` for signed sites, ``0`` for unsigned ``head`` and ``expert``):

- ``mlp_neurons/<table>/L<layer>.parquet``: a row per (MLP neuron, pole), ``+`` poles first then ``−``;
- ``ov_neurons/<table>/L<layer>.parquet``: a gated or ICA-basis mixer's OV neurons, with ``head`` and ``channel``;
- ``qk_neurons/<table>/L<layer>.parquet``: a Gated DeltaNet's QK neurons, with ``side`` (``"k"`` then ``"q"``),
  ``head`` and ``channel`` (``labels`` and ``lineage`` stay one row per slot without ``side``);
- ``k_neurons/<table>/L<layer>.parquet``, ``q_neurons/<table>/L<layer>.parquet``: K and Q neurons, with ``head`` and ``channel``;
- ``heads/<table>.parquet``: a row per query head (``pole = 0``), with ``kv_head``;
- ``experts/<table>.parquet``: a sparse model's experts (``pole = 0``).

Tables per site: ``acts`` (``activations.py``), ``drivers`` (``drivers.py``), ``reads`` (``reads.py``),
``firings`` (``firings.py`` — firing lens reads plus aggregate source shares and looked-at/matched contexts),
``labels`` (``labels.py``), and ``lineage`` (``checks/lineage.py``). Every inter-unit link lives in the unified
``graph/*.parquet`` table (``neuron_lens.data.graph``), beside self-contained ``units.parquet``,
``tokens/units.parquet``, ``layers.parquet``, ``docs.parquet``, and ``manifest.json``.

All Parquet writes go through ``write_table`` (atomic, ``zstd`` level 3, ``BYTE_STREAM_SPLIT`` on float columns,
``row_group_size=16_384``). Top-64 score lists (``*_val``) use 10-bit mantissa rounding (``round_tf32``) in ``float32``
storage, preserving the full ``float32`` exponent range (``1e-38..3e38``) while cutting catalog size by ~28%.

The model is Qwen3-8B unless ``NEURON_LENS_MODEL`` names another (``google/gemma-4-12B``): every stage reads it here.

    python -m neuron_lens.data.catalog show 21 1180 -          # layer, unit, pole
    python -m neuron_lens.data.catalog head 20 17              # layer, head
    python -m neuron_lens.data.catalog expert 12 37            # layer, expert (a sparse model's)
    python -m neuron_lens.data.catalog search 'Bible|圣经' [--column write_R_str] [--layers 8-20]

``--site ov`` shows and searches OV neurons, ``--site qk`` QK neurons (both ``k`` and ``q`` sides), ``--site k`` / ``q`` K/Q neurons.
"""
import argparse
import functools
import itertools
import json
import os
import re
import weakref

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from neuron_lens.paths import DATA

MODEL = os.environ.get("NEURON_LENS_MODEL", "Qwen/Qwen3-8B")
TABLES = ("acts", "drivers", "reads", "labels", "firings", "lineage")
TOP = 64  # every ranked list the catalog stores keeps this many: tokens, top firings, edges, sources, media labels and documents (findings §8)
MIN_COUNT = 5  # tokens seen fewer times in the activation corpora are undertrained (findings §2)
CONTEXT_BEFORE, CONTEXT_AFTER = 12, 3
N_CONTEXTS = 5  # top contexts kept in the acts tables; the rest stay held out for scoring
HELD_OUT = 24  # label checks draw held-out firings from ranks past N_CONTEXTS up to this (findings §13)
TYPICAL = 24  # act_top, a unit's typical high activation, is the median over its top this many documents (the definition doses and rates rest on)
ROW_GROUP_SIZE = 16_384


SILENT = 0.05  # act_top under this: near-silent (§2, §8, §13), at the scale a write meets the residual (silent_floor)


def round_tf32(x: torch.Tensor) -> torch.Tensor:
    """Round an fp32 tensor to 10-bit mantissa (tf32 precision, ~3.3 sig figs) in fp32 storage: preserves the full
    fp32 exponent range (down to ``1e-38``) and NaN/Inf while shrinking zstd + ``BYTE_STREAM_SPLIT`` Parquet size ~28%."""
    f = x.float().contiguous()
    u = f.view(torch.int32)
    finite = torch.isfinite(f)
    lsb = (u >> 13) & 1
    rounded = (u + (0xFFF + lsb)) & -0x2000  # 0xFFFFE000 in int32 two's complement
    return torch.where(finite, rounded, u).view(torch.float32)


def _parquet_leaf_paths(schema: pa.Schema) -> tuple[list[str], list[str]]:
    """Return ``(float_paths, dict_paths)`` matching PyArrow Parquet leaf column paths.

    - ``float32`` / ``float64`` leaf paths go to ``float_paths`` (``BYTE_STREAM_SPLIT``).
    - ``float16`` leaf paths go to neither (plain + zstd, skipping futile dictionary encoding on continuous arrays).
    - Remaining non-float leaf paths go to ``dict_paths`` (dictionary encoding).
    """
    floats, others = [], []

    def _walk(path: str, t: pa.DataType) -> None:
        if pa.types.is_fixed_size_list(t) or pa.types.is_list(t) or pa.types.is_large_list(t):
            _walk(f"{path}.list.element", t.value_type)
        elif pa.types.is_struct(t):
            for child in t:
                _walk(f"{path}.{child.name}", child.type)
        elif pa.types.is_float32(t) or pa.types.is_float64(t):
            floats.append(path)
        elif pa.types.is_float16(t):
            pass
        else:
            others.append(path)

    for f in schema:
        _walk(f.name, f.type)
    return floats, others


def with_hf_image_metadata(table: pa.Table, image_cols: tuple[str, ...]) -> pa.Table:
    """Attach Hugging Face ``b"huggingface"`` Arrow schema metadata marking ``image_cols`` as ``datasets.Image()``,
    preserving any existing schema metadata."""
    import datasets

    feats = datasets.Features.from_arrow_schema(table.schema)
    for col in image_cols:
        feats[col] = datasets.Image()
    meta = dict(table.schema.metadata or {})
    hf_meta = json.loads(meta[b"huggingface"].decode()) if b"huggingface" in meta else {}
    info = dict(hf_meta.get("info", {}))
    info["features"] = feats.to_dict()
    hf_meta["info"] = info
    meta[b"huggingface"] = json.dumps(hf_meta).encode()
    return table.replace_schema_metadata(meta)


def write_table(table: pa.Table, path, *, row_group_size: int = ROW_GROUP_SIZE) -> None:
    """Atomically write ``table`` as Parquet with zstd level 3 and ``BYTE_STREAM_SPLIT`` on float32/float64 columns."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    float_cols, other_cols = _parquet_leaf_paths(table.schema)
    pq.write_table(
        table, tmp,
        compression="zstd", compression_level=3,
        row_group_size=row_group_size,
        use_dictionary=other_cols if other_cols else False,
        use_byte_stream_split=float_cols if float_cols else False,
    )
    os.replace(tmp, path)


def silent_floor(act_top, layer: int, model: str = MODEL, site: str = "mlp") -> float:
    """The ``act_top`` under which a pole of ``layer`` is near-silent (§2)."""
    import numpy as np

    from neuron_lens.models.anatomy import layer_parts
    p = layer_parts(model, layer)
    if site in ("mlp", "ov") and (p.post1 if site == "ov" else p.post2) is None:
        return SILENT
    arr = np.asarray(act_top, dtype=float)
    pos = arr[np.isfinite(arr) & (arr > 0)]
    if len(pos) == 0:
        return SILENT
    return SILENT * min(1.0, float(np.median(pos)))


def catalog_dir(model: str = MODEL):
    return DATA / "catalog" / model.split("/")[-1].lower()


def acts_path(model: str = MODEL):
    """``activations.py``'s collected state, with every document's tokens."""
    return DATA / "acts" / f"{model.split('/')[-1].lower()}.pt"


def doc_tokens(acts: dict) -> list[torch.Tensor]:
    """Each document's tokens from an activations file (stored flat, with each document's start)."""
    flat, start = acts["tokens"], acts["doc_start"].tolist()
    return [flat[a:b] for a, b in itertools.pairwise(start)]


def flat_tokens(model: str = MODEL) -> tuple[torch.Tensor, torch.Tensor]:
    """Every activation document's tokens, flat, and each document's start (the end last): from
    ``activations.py``'s file when present, else rebuilt from the corpus (``corpus_doc_tokens``)."""
    if acts_path(model).exists():
        acts = torch.load(acts_path(model), weights_only=False, map_location="cpu", mmap=True)
        return acts["tokens"].long(), acts["doc_start"].long()
    docs = corpus_doc_tokens(model)
    return torch.tensor(list(itertools.chain(*docs))), torch.tensor([0, *itertools.accumulate(map(len, docs))])


def documents(model: str = MODEL) -> list[torch.Tensor]:
    """Each activation document's tokens (``flat_tokens``), as the ``acts`` tables' ``top_doc`` index them."""
    flat, start = flat_tokens(model)
    return [flat[a:b] for a, b in itertools.pairwise(start.tolist())]


def firing_tokens(flat: torch.Tensor, start: torch.Tensor, doc: torch.Tensor, pos: torch.Tensor,
                  offset: int = 0) -> torch.Tensor:
    """The token ``offset`` after each firing (``doc``, ``pos``) in ``flat_tokens``, −1 past its document's end."""
    p = pos + offset
    return torch.where(p < start[doc + 1] - start[doc], flat[(start[doc] + p).clamp_max(len(flat) - 1)], -1)


def corpus_doc_tokens(model: str = MODEL, seq_len: int | None = None) -> list[list[int]]:
    """Each document's tokens rebuilt from the activation slices, as ``activations.py`` cut them."""
    from neuron_lens.models import registry
    from neuron_lens.data.corpus import _rows, act_file, act_slices

    if seq_len is None:
        seq_len = min(256, getattr(registry.text_config(model), "max_position_embeddings", 256))
    tok = tokenizer(model)
    rows = {name: list(_rows(act_file(name, model), tok, seq_len)) for name in act_slices(model)}
    out = []
    for r in pq.read_table(catalog_dir(model) / "docs.parquet").to_pylist():
        ids = rows[r["slice"]][r["line"]]
        assert len(ids) == r["tokens"], f"document {r['doc']}: {len(ids)} tokens rebuilt, {r['tokens']} in the catalog"
        out.append(ids)
    return out


SITES = {"mlp": "mlp_neurons", "ov": "ov_neurons", "qk": "qk_neurons", "k": "k_neurons", "q": "q_neurons"}
UNIT = {"mlp": "mlp", "ov": "ov", "qk": "qk", "k": "k", "q": "q"}


def neuron_table(table: str, layer: int, model: str = MODEL, site: str = "mlp"):
    return catalog_dir(model) / SITES[site] / table / f"L{layer:02d}.parquet"


def lobe_signs(layer: int, model: str = MODEL) -> torch.Tensor:
    """``[2f]``: +1 for the poles whose top firings ride SiLU's positive side, −1 for those on its negative lobe."""
    t = pq.read_table(neuron_table("acts", layer, model), columns=["neg_lobe"])
    return 1 - 2 * (torch.from_numpy(t.column(0).to_numpy().copy()) > 0.5).float()


def ov_signs(layer: int, model: str = MODEL) -> tuple[torch.Tensor, torch.Tensor]:
    """``(value_sign, gate_sign)``, each ``[2f]`` (+1 or −1) for layer ``layer``'s OV neuron poles.
    Reads ``v_pos_share`` from ``ov_neurons/firings`` (folded from ``sources`` in v4.0)."""
    from neuron_lens.models import geometry
    from neuron_lens.units import ov as ov_neurons
    f = ov_neurons.width(model, layer)
    pole_sign = torch.cat([torch.ones(f), -torch.ones(f)])
    gate_sign = torch.ones(2 * f)
    if not geometry.layout(model)[layer].deltanet:
        return pole_sign, gate_sign
    acts = neuron_table("acts", layer, model, site="ov")
    if acts.exists():
        nl = torch.from_numpy(pq.read_table(acts, columns=["neg_lobe"]).column(0).to_numpy().copy())
        gate_sign = 1 - 2 * (nl > 0.5).float()
    val_sign = pole_sign * gate_sign
    fir = neuron_table("firings", layer, model, site="ov")
    if fir.exists():
        vp = torch.from_numpy(pq.read_table(fir, columns=["v_pos_share"]).column(0).to_numpy().copy())
        val_sign = torch.where(vp.isnan(), val_sign, torch.where(vp >= 0.5, 1.0, -1.0))
    else:
        print(f"WARNING: ov_signs({model} L{layer}) missing {fir.name}; falling back to pole_sign * gate_sign",
              flush=True)
    return val_sign, gate_sign


def head_table(table: str, model: str = MODEL):
    return catalog_dir(model) / "heads" / f"{table}.parquet"


def expert_table(table: str, model: str = MODEL):
    return catalog_dir(model) / "experts" / f"{table}.parquet"


def expert_keys(layers: list[int], n_experts: int) -> dict:
    """Canonical 4-column primary keys of an expert table, layer-major (``pole = 0``)."""
    n = len(layers) * n_experts
    return {
        "site": pa.array(["expert"] * n, pa.string()),
        "layer": pa.array(torch.tensor(layers).repeat_interleave(n_experts).numpy(), pa.int16()),
        "unit": pa.array(torch.arange(n_experts).repeat(len(layers)).numpy(), pa.int32()),
        "pole": pa.array([0] * n, pa.int8()),
    }


def neuron_type(f: int = 0) -> pa.DataType:
    """Canonical unit index type: always ``int32`` across dense and sparse models so family schemas match."""
    return pa.int32()


def neuron_dtype(f: int = 0) -> torch.dtype:
    """``neuron_type`` as a torch dtype: always ``torch.int32``."""
    return torch.int32


@functools.cache
def tokenizer(model: str = MODEL):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model)


@functools.cache
def vocab(model: str = MODEL) -> list[str]:
    """Every token decoded, newlines as ``⏎`` and carriage returns as ``␍``."""
    tok = tokenizer(model)
    return [s.replace("\n", "⏎").replace("\r", "␍") for s in tok.batch_decode([[i] for i in range(len(tok))])]


@functools.cache
def kept(model: str = MODEL) -> torch.Tensor:
    """The token ids every token read covers: seen ``MIN_COUNT``+ times, without byte-fallback pieces."""
    from neuron_lens.models.registry import counts_path
    counts = torch.load(counts_path(model), weights_only=False)["counts"]
    v = vocab(model)
    ids = (counts >= MIN_COUNT).nonzero().squeeze(1)
    return ids[torch.tensor(["\ufffd" not in v[i] for i in ids.tolist()])]


def kept_index(model: str = MODEL) -> torch.Tensor:
    """``[vocabulary]``: each token's row among ``kept``, −1 for the rest."""
    k = kept(model)
    idx = torch.full((len(tokenizer(model)),), -1)
    idx[k] = torch.arange(len(k))
    return idx


def fixed(t: torch.Tensor) -> pa.Array:
    """A ``[n, k]`` tensor as a fixed-size list column."""
    return pa.FixedSizeListArray.from_arrays(pa.array(t.flatten().numpy()), t.shape[1])


def column(table: pa.Table, name: str, k: int | None = None) -> torch.Tensor:
    """A fixed-size or uniform-length list column as a ``[rows, k]`` tensor: its first ``k`` entries."""
    c = table.column(name).combine_chunks()
    n = len(c)
    flat = c.flatten()
    if pa.types.is_fixed_size_list(c.type):
        width = c.type.list_size
    elif pa.types.is_list(c.type) or pa.types.is_large_list(c.type):
        width = len(flat) // n if n > 0 else 0
        if n > 0:
            import numpy as np
            offs = c.offsets.to_numpy(zero_copy_only=False)
            if len(flat) != n * width or (np.diff(offs) != width).any():
                raise ValueError(f"column {name!r} has non-uniform list lengths")
    else:
        raise TypeError(f"column {name!r} has unsupported type {c.type} (expected list or fixed_size_list)")
    arr = flat.to_numpy(zero_copy_only=False).reshape(n, width)
    return torch.from_numpy(arr[:, :k].copy())


_VOCAB_PA_CACHE: dict[str, tuple[list[str], pa.Array]] = {}


def _vocab_pa(model: str = MODEL) -> pa.Array:
    """Cached Arrow string array matching ``vocab(model)``, invalidated automatically if ``vocab(model)`` changes."""
    v = vocab(model)
    cached = _VOCAB_PA_CACHE.get(model)
    if cached is not None and cached[0] is v:
        return cached[1]
    arr = pa.array(v, type=pa.string())
    _VOCAB_PA_CACHE[model] = (v, arr)
    return arr


def joined(ids: torch.Tensor, k: int = 8, model: str = MODEL) -> pa.Array:
    """Join the first ``k`` non-negative token ids per row with ``" | "`` (vectorized in PyArrow)."""
    arr = ids[:, :k].detach().cpu().numpy()
    n, w = arr.shape
    if n == 0:
        return pa.array([], type=pa.string())
    if w == 0:
        return pc.fill_null(pa.nulls(n, type=pa.string()), "")
    v_pa = _vocab_pa(model)
    neg = arr < 0
    if w == 1:
        col0 = v_pa.take(pa.array(arr[:, 0], mask=neg[:, 0]))
        return pc.fill_null(col0, "")
    cols = [v_pa.take(pa.array(arr[:, j], mask=neg[:, j])) for j in range(w)]
    # PyArrow's binary_join_element_wise(null_handling="skip") omits rows where every input column is null;
    # replacing column 0 with "" on all-negative rows preserves exact row count and "" output.
    all_neg = neg.all(axis=1)
    if all_neg.any():
        cols[0] = pc.if_else(pa.array(all_neg), "", cols[0])
    return pc.binary_join_element_wise(*cols, " | ", null_handling="skip")


def put(cols: dict, name: str, ids: torch.Tensor, val: torch.Tensor, model: str = MODEL) -> None:
    """One token list's columns: ``<name>_ids`` (int32), ``<name>_val`` (tf32-rounded float32), ``<name>_str``."""
    cols[f"{name}_ids"] = fixed(ids.to(torch.int32))
    cols[f"{name}_val"] = fixed(round_tf32(val))
    cols[f"{name}_str"] = joined(ids, model=model)


def neuron_keys(layer: int, f: int, model: str = MODEL, site: str = "mlp", *, side: str | None = None) -> dict:
    """Canonical 4-column primary keys ``(site, layer, unit, pole)`` for a neuron table (``+`` poles first, then ``−``),
    plus optional ``side`` (``"k"`` or ``"q"`` for sided QK tables) and ``head`` / ``channel`` for mixer units."""
    s = site_signs(model, site)
    n = len(s) * f
    out: dict = {
        "site": pa.array([site] * n, pa.string()),
        "layer": pa.array([layer] * n, pa.int16()),
        "unit": pa.array(list(range(f)) * len(s), pa.int32()),
        "pole": pa.array([x for x in s for _ in range(f)], pa.int8()),
    }
    if side is not None:
        out["side"] = pa.array([side] * n, pa.string())
    if site in ("k", "q"):
        from neuron_lens.units import kq as kq_neurons
        h, c = kq_neurons.head_channel(model, layer, site)
        out |= {"head": pa.array(h.repeat(len(s)).numpy(), pa.int16()), "channel": pa.array(c.repeat(len(s)).numpy(), pa.int16())}
    elif site != "mlp":
        from neuron_lens.units import ov as ov_neurons, qk as qk_neurons
        h, c = (ov_neurons if site == "ov" else qk_neurons).head_channel(model, layer)
        out |= {"head": pa.array(h.repeat(len(s)).numpy(), pa.int16()), "channel": pa.array(c.repeat(len(s)).numpy(), pa.int16())}
    return out


def qk_sided_keys(layer: int, f: int, model: str = MODEL) -> dict:
    """Stacked long-format keys for ``qk_neurons`` (``4f`` rows: ``side="k"`` ``+``/``−`` poles, then ``side="q"`` ``+``/``−``)."""
    tk = pa.table(neuron_keys(layer, f, model, site="qk", side="k"))
    tq = pa.table(neuron_keys(layer, f, model, site="qk", side="q"))
    tab = pa.concat_tables([tk, tq])
    return {name: tab.column(name) for name in tab.column_names}


def site_signs(model: str = MODEL, site: str = "mlp") -> tuple[int, ...]:
    """A site's poles: the MLP's (``geometry.signs``), or both signs for OV, QK, K and Q neurons."""
    from neuron_lens.models.geometry import signs
    return signs(model) if site == "mlp" else (1, -1)


def head_keys(model: str = MODEL) -> dict:
    """Canonical 4-column primary keys ``(site, layer, unit, pole)`` + ``kv_head`` over the grid of heads."""
    from neuron_lens.models.geometry import layout, max_heads
    lay, H = layout(model), max_heads(model)
    n = len(lay) * H
    head = torch.arange(H).repeat(len(lay))
    group = torch.tensor([x.q_heads // x.kv_heads for x in lay]).repeat_interleave(H)
    return {
        "site": pa.array(["head"] * n, pa.string()),
        "layer": pa.array(torch.arange(len(lay)).repeat_interleave(H).numpy(), pa.int16()),
        "unit": pa.array(head.numpy(), pa.int32()),
        "pole": pa.array([0] * n, pa.int8()),
        "kv_head": pa.array((head // group).numpy(), pa.int16()),
    }


def write(cols: dict, path, *, row_group_size: int = ROW_GROUP_SIZE) -> None:
    write_table(pa.table(cols), path, row_group_size=row_group_size)


def write_heads(cols: dict, path, model: str = MODEL, *, row_group_size: int = ROW_GROUP_SIZE) -> None:
    """A head table from columns over the grid of heads (``head_keys``), filtered to heads that exist."""
    from neuron_lens.models.geometry import head_grid
    tab = pa.table(cols).filter(pa.array(head_grid(model).flatten().numpy()))
    write_table(tab, path, row_group_size=row_group_size)


def head_rows(model: str = MODEL) -> torch.Tensor:
    """Each head table row's place in the grid, ``layer · geometry.max_heads + head``."""
    from neuron_lens.models.geometry import head_grid
    return head_grid(model).flatten().nonzero().squeeze(1)


def gridded(x, model: str = MODEL, fill=float("nan")) -> torch.Tensor:
    """A head table column on the grid, ``[layers, max_heads, ...]``, ``fill`` where no head is."""
    from neuron_lens.models.geometry import head_grid
    x = torch.as_tensor(x)
    grid = head_grid(model)
    dtype = x.dtype if x.is_floating_point() or not isinstance(fill, float) else torch.float32
    out = torch.full((grid.numel(), *x.shape[1:]), fill, dtype=dtype)
    out[grid.flatten()] = x.to(dtype)
    return out.view(*grid.shape, *x.shape[1:])


def context(tok, ids, pos: int, src: int | None = None, after: int = CONTEXT_AFTER) -> str:
    """The text around ``pos`` with the token there in ``⟦ ⟧``, newlines as ``⏎``, optional ``src`` in ``⟪ ⟫``."""
    dec = lambda a, b: tok.decode(ids[max(0, a):max(0, b)].tolist() if hasattr(ids, "tolist") else [int(i) for i in ids[max(0, a):max(0, b)]])
    start = max(0, pos - CONTEXT_BEFORE)
    tail = f"⟦{dec(pos, pos + 1)}⟧{dec(pos + 1, pos + 1 + after)}"
    if src is not None and src > pos:
        mid = dec(pos + 1, src) if src - pos <= CONTEXT_BEFORE else f"{dec(pos + 1, pos + 3)} … {dec(src - 8, src)}"
        text = f"{dec(start, pos)}⟦{dec(pos, pos + 1)}⟧{mid}⟪{dec(src, src + 1)}⟫{dec(src + 1, src + 1 + after)}"
        return text.replace("\n", "⏎")
    if src is None or src == pos:
        text = dec(start, pos) + tail
    elif src >= start:
        text = f"{dec(start, src)}⟪{dec(src, src + 1)}⟫{dec(src + 1, pos)}" + tail
    else:
        text = f"{dec(src - 4, src)}⟪{dec(src, src + 1)}⟫{dec(src + 1, src + 3)} … {dec(pos - 8, pos)}" + tail
    return text.replace("\n", "⏎")


_DEC1_CACHE: "weakref.WeakKeyDictionary[object, dict[int, str]]" = weakref.WeakKeyDictionary()


def _single_token_cache(tok) -> dict[int, str]:
    try:
        cache = _DEC1_CACHE.get(tok)
        if cache is None:
            cache = {}
            _DEC1_CACHE[tok] = cache
        return cache
    except TypeError:
        return {}


def flat_doc_index(docs) -> tuple[np.ndarray, np.ndarray]:
    """Pack a sequence of 1-D document token tensors/lists into ``(flat_np, start_np)`` for O(1) vectorized lookup."""
    n = len(docs)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.zeros(1, dtype=np.int64)
    lens = np.fromiter((len(d) for d in docs), dtype=np.int64, count=n)
    start = np.empty(n + 1, dtype=np.int64)
    start[0] = 0
    np.cumsum(lens, out=start[1:])
    if torch.is_tensor(docs[0]):
        flat = torch.cat([
            d if (d.dtype == torch.long and d.device.type == "cpu") else d.detach().cpu().long()
            for d in docs
        ]).numpy()
    else:
        flat = np.concatenate([np.asarray(d, dtype=np.int64) for d in docs])
    return flat, start


def batch_contexts(tok, docs, entries: list[tuple[int, int, int | None]], after: int = CONTEXT_AFTER,
                   *, flat_docs: tuple[np.ndarray, np.ndarray] | None = None) -> list[str]:
    """``context`` for many ``(doc_idx, pos, src)`` entries at once using one ``tok.batch_decode`` call."""
    if not entries:
        return []
    flat_np, start_np = flat_doc_index(docs) if flat_docs is None else flat_docs
    dec1_cache = _single_token_cache(tok)
    spans: list[list[int]] = []
    plans: list[list] = []

    def add(d0: int, doc_len: int, a: int, b: int):
        a = 0 if a < 0 else (doc_len if a > doc_len else a)
        b = 0 if b < 0 else (doc_len if b > doc_len else b)
        if b <= a:
            return ""
        if b - a == 1:
            tid = int(flat_np[d0 + a])
            s = dec1_cache.get(tid)
            if s is None:
                s = tok.decode([tid])
                dec1_cache[tid] = s
            return s
        idx = len(spans)
        spans.append(flat_np[d0 + a:d0 + b].tolist())
        return idx

    for d, pos, src in entries:
        d0 = int(start_np[d])
        doc_len = int(start_np[d + 1]) - d0
        start = max(0, pos - CONTEXT_BEFORE)
        p_tok = add(d0, doc_len, pos, pos + 1)
        p_after = add(d0, doc_len, pos + 1, pos + 1 + after)
        if src is not None and src > pos:
            if src - pos <= CONTEXT_BEFORE:
                mid = [add(d0, doc_len, pos + 1, src)]
            else:
                mid = [add(d0, doc_len, pos + 1, pos + 3), " … ", add(d0, doc_len, src - 8, src)]
            plans.append([add(d0, doc_len, start, pos), "⟦", p_tok, "⟧", *mid,
                          "⟪", add(d0, doc_len, src, src + 1), "⟫", add(d0, doc_len, src + 1, src + 1 + after)])
        elif src is None or src == pos:
            plans.append([add(d0, doc_len, start, pos), "⟦", p_tok, "⟧", p_after])
        elif src >= start:
            plans.append([add(d0, doc_len, start, src), "⟪", add(d0, doc_len, src, src + 1), "⟫",
                          add(d0, doc_len, src + 1, pos), "⟦", p_tok, "⟧", p_after])
        else:
            plans.append([add(d0, doc_len, src - 4, src), "⟪", add(d0, doc_len, src, src + 1), "⟫",
                          add(d0, doc_len, src + 1, src + 3), " … ", add(d0, doc_len, pos - 8, pos),
                          "⟦", p_tok, "⟧", p_after])
    dec = tok.batch_decode(spans) if spans else []
    return ["".join(dec[p] if isinstance(p, int) else p for p in plan).replace("\n", "⏎") for plan in plans]


def load_layer(layer: int, model: str = MODEL, site: str = "mlp", *, side: str | None = None) -> pa.Table:
    """A layer's neuron tables side by side. For ``site="qk"``, ``acts``/``drivers``/``reads``/``firings`` have a
    ``side`` column (``"k"`` then ``"q"``), while ``labels``/``lineage`` have one row per slot; pass ``side="k"`` or
    ``"q"`` to filter to one side (joining slot tables cleanly), or ``side=None`` to broadcast slot tables across both sides."""
    cols = {}
    slot_tabs = []
    for t in TABLES:
        path = neuron_table(t, layer, model, site)
        if not path.exists():
            continue
        tab = pq.read_table(path)
        if site == "qk":
            has_side = "side" in tab.column_names
            if has_side and side is not None:
                tab = tab.filter(pc.equal(tab.column("side"), side))
            elif not has_side:
                slot_tabs.append(tab)
                continue
        for name in tab.column_names:
            cols.setdefault(name, tab.column(name))
    if not cols and slot_tabs:
        for tab in slot_tabs:
            for name in tab.column_names:
                cols.setdefault(name, tab.column(name))
        return pa.table(cols)
    out = pa.table(cols)
    for tab in slot_tabs:
        if side is None and out.num_rows == 2 * tab.num_rows:
            tab = pa.concat_tables([tab, tab])
        for name in tab.column_names:
            if name not in out.column_names:
                out = out.append_column(name, tab.column(name))
    return out


def load_heads(model: str = MODEL) -> pa.Table:
    """The head tables side by side, one row per head."""
    cols = {}
    for t in TABLES:
        path = head_table(t, model)
        if path.exists():
            tab = pq.read_table(path)
            for name in tab.column_names:
                cols.setdefault(name, tab.column(name))
    return pa.table(cols)


def entry(layer: int, unit: int, pole: int, model: str = MODEL, site: str = "mlp", *, side: str | None = None) -> dict:
    t = load_layer(layer, model, site, side=("k" if site == "qk" and side is None else side))
    row = unit if pole > 0 else len(t) // len(site_signs(model, site)) + unit
    return {k: v[0] for k, v in t.slice(row, 1).to_pydict().items()}


def load_experts(model: str = MODEL) -> pa.Table:
    """A sparse model's expert tables side by side, one row per (layer, expert)."""
    cols = {}
    for t in TABLES:
        path = expert_table(t, model)
        if path.exists():
            tab = pq.read_table(path)
            for name in tab.column_names:
                cols.setdefault(name, tab.column(name))
    return pa.table(cols)


def expert_entry(layer: int, expert: int, model: str = MODEL) -> dict:
    t = load_experts(model)
    row = next(i for i, (l, e) in enumerate(zip(t.column("layer").to_pylist(), t.column("unit").to_pylist()))
               if (l, e) == (layer, expert))
    return {k: v[0] for k, v in t.slice(row, 1).to_pydict().items()}


def head_entry(layer: int, head: int, model: str = MODEL) -> dict:
    t = load_heads(model)
    row = next(i for i, (l, h) in enumerate(zip(t.column("layer").to_pylist(), t.column("unit").to_pylist()))
               if (l, h) == (layer, head))
    return {k: v[0] for k, v in t.slice(row, 1).to_pydict().items()}


def show(e: dict, *, site: str | None = None, model: str = MODEL) -> None:
    skip_prefix = ("top_", "src_pos", "src_share", "match_pos", "match_head", "match_share", "mean_c")
    for k, v in e.items():
        if k.endswith(("_ids", "_val")) or k.startswith(skip_prefix):
            continue
        if k == "contexts" and ("src_contexts" in e or "match_contexts" in e):
            continue
        if k in ("contexts", "src_contexts", "match_contexts"):
            for c in (v or ()):
                if c:
                    print(f"  {'context':14s} {c}")
        else:
            print(f"  {k:14s} {v:.4g}" if isinstance(v, float) else f"  {k:14s} {v}")
    if site is not None:
        from neuron_lens.data import graph

        layer = int(e["layer"])
        unit = int(e["unit"])
        pole = int(e.get("pole", 0))
        g = graph.for_unit(site, layer, unit, pole, model=model)
        sections = (
            ("in", "weight", "in weight"),
            ("out", "weight", "out weight"),
            ("in", "bilinear_M", "pairs (in M)"),
            ("out", "bilinear_M", "pairs (out M)"),
            ("in", "context_driven", "driven by"),
            ("out", "context_driven", "drives"),
            ("in", "context_through", "reads through"),
            ("out", "context_through", "read by OV"),
            ("in", "context_feed", "fed by"),
            ("out", "context_feed", "feeds"),
            ("in", "context_match", "matched by"),
            ("out", "context_match", "matches"),
            ("in", "context_with", "fires with"),
            ("out", "context_with", "co-fires with"),
        )
        for direction, mech, label in sections:
            tab = g[direction]
            if tab.num_rows == 0:
                continue
            sub = tab.filter(pc.equal(tab.column("mechanism"), mech))
            if sub.num_rows == 0:
                continue
            pcol = "src_site" if direction == "in" else "dst_site"
            groups = sorted(set(zip(sub.column("channel").to_pylist(), sub.column(pcol).to_pylist())))
            for ch, psite in groups:
                g_tab = sub.filter(pc.and_(pc.equal(sub.column("channel"), ch), pc.equal(sub.column(pcol), psite)))
                tag = f"{label} ({psite})" if ch in ("read", "self", "pair", "through") else f"{label} ({ch}:{psite})"
                print(f"  {tag:22s} {graph.format_edges(g_tab, direction, model=model)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("show", "head", "expert", "search"))
    ap.add_argument("args", nargs="*")
    ap.add_argument("--layers", default=None, help="a-b or a,b,c")
    ap.add_argument("--column", default="write_R_str")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--site", default="mlp", choices=tuple(SITES), help="mlp, ov, qk, k, q")
    args = ap.parse_args()
    unit_mark = UNIT[args.site]
    from neuron_lens.models import geometry

    if args.what == "show":
        layer, u = int(args.args[0]), int(args.args[1])
        for pole in site_signs(MODEL, args.site) if len(args.args) < 3 else [1 if args.args[2] == "+" else -1]:
            if args.site == "qk":
                for sd in ("k", "q"):
                    print(f"\nL{layer} {unit_mark}{u} {'+' if pole > 0 else '−'} [{sd}]")
                    show(entry(layer, u, pole, site="qk", side=sd), site="qk" if sd == "q" else None)
            else:
                print(f"\nL{layer} {unit_mark}{u} {'+' if pole > 0 else '−'}")
                show(entry(layer, u, pole, site=args.site), site=args.site)
    elif args.what == "head":
        layer, head = int(args.args[0]), int(args.args[1])
        print(f"\n{geometry.head_id(MODEL, layer, head)}")
        show(head_entry(layer, head), site="head")
    elif args.what == "expert":
        layer, expert = int(args.args[0]), int(args.args[1])
        print(f"\n{geometry.expert_id(layer, expert)}")
        show(expert_entry(layer, expert), site="expert")
    else:
        pattern = re.compile(args.args[0])
        if args.layers is None:
            layers = sorted(int(p.stem[1:]) for p in (catalog_dir() / SITES[args.site] / "reads").glob("L*.parquet"))
        elif "-" in args.layers:
            a, b = args.layers.split("-")
            layers = range(int(a), int(b) + 1)
        else:
            layers = [int(x) for x in args.layers.split(",")]
        hits = 0
        for layer in layers:
            tab = load_layer(layer, site=args.site)
            col = tab.column(args.column).to_pylist()
            us = tab.column("unit").to_pylist()
            ps = tab.column("pole").to_pylist()
            sds = tab.column("side").to_pylist() if "side" in tab.column_names else [None] * len(col)
            for u, p, sd, s in zip(us, ps, sds, col):
                if s and pattern.search(s):
                    sd_tag = f" [{sd}]" if sd else ""
                    print(f"L{layer} {unit_mark}{u} {'+' if p > 0 else '−'}{sd_tag}  {s}")
                    hits += 1
                    if hits >= args.limit:
                        return


if __name__ == "__main__":
    main()
