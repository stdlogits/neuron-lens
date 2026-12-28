"""Corpora: JSONL rows (``text`` fields), read as Drowse's ``lens fit --corpus`` reads them."""
import hashlib
import json
from pathlib import Path

from neuron_lens.paths import CORPUS_DIR

DOC_CHARS = 4000  # Drowse's per-document character cap
LENS_SEQ_LENS = (128, 256, 384)  # default stratified document lengths for text lens fits (all multiples of DeltaNet's CHUNK=32)
BATCH_MULTIPLE = 64  # a batch's length is rounded up to this (``batch``)
ACT_SLICES = ("dclm", "zh", "code", "chat")  # 05_act_corpus.py's slices, in the activation files' order
DAUGHTER_SLICES = ("free", "prompted", "dialogue")  # Daughter's Chinese poetry slices


def act_slices(model: str | None = None) -> tuple[str, ...]:
    """The activation corpus slices for ``model``: Daughter's poetry slices, else ``ACT_SLICES``."""
    from neuron_lens.models import registry
    from neuron_lens.data.catalog import MODEL
    return DAUGHTER_SLICES if registry.is_daughter(model or MODEL) else ACT_SLICES


def batch(docs) -> tuple:
    """Documents (token tensors or lists) as one right-padded batch, ``(ids, mask)`` ``[B, T]`` on the CPU. ``T`` is the
    longest document's length rounded up to ``BATCH_MULTIPLE``: the DeltaNet kernels autotune on the length, so a
    pass whose batches each have their own length (sorted by length, or in corpus order) would tune once a batch; on
    the right, the padding is after every real position, which a causal model never reads, and the mask leaves it out."""
    import torch
    lens = [len(d) for d in docs]
    T = -(-max(lens) // BATCH_MULTIPLE) * BATCH_MULTIPLE
    ids, mask = torch.zeros(len(docs), T, dtype=torch.long), torch.zeros(len(docs), T, dtype=torch.long)
    for j, d in enumerate(docs):
        ids[j, :lens[j]] = torch.as_tensor(d, dtype=torch.long)
        mask[j, :lens[j]] = 1
    return ids, mask


def _rows(path: Path, tok, seq_len: int):
    chars = max(DOC_CHARS, 8 * seq_len)  # long documents keep enough text for seq_len tokens
    batched = hasattr(tok, "batch_encode_plus") or hasattr(tok, "batch_decode")
    buf: list[str] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            text = (json.loads(line)["text"] if line.startswith("{") else line)[:chars]
            if not batched:
                yield tok(text)["input_ids"][:seq_len]
                continue
            buf.append(text)
            if len(buf) >= 2048:
                for ids in tok(buf)["input_ids"]:
                    yield ids[:seq_len]
                buf.clear()
    if buf:
        for ids in tok(buf)["input_ids"]:
            yield ids[:seq_len]


def lens_docs(path: Path, tok, n: int, seq_len: int | tuple[int, ...] | list[int], min_len: int,
              full: bool = False) -> list[list[int]]:
    """Token rows of the first ``n`` documents of ``path``, each cut to ``DOC_CHARS``
    characters (more for ``seq_len`` past 500) and ``seq_len`` tokens; rows shorter than
    ``min_len`` tokens are dropped. ``full``: the first ``n`` documents that fill ``seq_len``
    tokens, all of one length (one compiled shape).

    When ``seq_len`` is a sequence of bucket lengths (e.g. ``(128, 256, 384)``), documents are
    assigned to those exact lengths in pair-balanced round-robin order (``(i // 2) % len(buckets)``,
    so even and odd halves carry matching length distributions and every prefix is independent of
    ``n`` for resuming); documents shorter than the current bucket but at least ``min(buckets)``
    are held in order for the next bucket they fit, keeping the compiled shape count fixed at
    ``len(buckets)``."""
    if not isinstance(seq_len, int):
        buckets = tuple(seq_len)
        if len(buckets) > 1:
            lo, hi = min(buckets), max(buckets)
            if lo < min_len:
                raise ValueError(f"shortest bucket {lo} is below min_len {min_len}")
            out, pending = [], []
            it = iter(_rows(path, tok, hi))
            while len(out) < n:
                target = buckets[(len(out) // 2) % len(buckets)]
                picked = None
                for idx, r in enumerate(pending):
                    if len(r) >= target:
                        picked = pending.pop(idx)[:target]
                        break
                if picked is None:
                    for r in it:
                        if len(r) >= target:
                            picked = r[:target]
                            break
                        if len(r) >= lo:
                            pending.append(r)
                if picked is None:
                    break
                out.append(picked)
            return out
        seq_len = buckets[0]
    rows = []
    for r in _rows(path, tok, seq_len):
        if full and len(r) < seq_len:
            continue
        rows.append(r)
        if len(rows) == n:
            break
    return [r for r in rows if len(r) >= min_len]


def act_file(name: str, model: str | None = None) -> Path:
    """An activation slice's JSONL (``05_act_corpus.py``). The chat slice is rendered for its model
    (in the chat template, or as plain turns), so each model has its own:
    ``act-chat-<model>.jsonl``. Daughter's slices live at ``act-daughter-<name>.jsonl``."""
    from neuron_lens.models import registry
    from neuron_lens.data.catalog import MODEL
    model = model or MODEL
    if registry.is_daughter(model):
        return CORPUS_DIR / f"act-daughter-{name}.jsonl"
    if name == "chat":
        return CORPUS_DIR / f"act-chat-{model.split('/')[-1].lower()}.jsonl"
    return CORPUS_DIR / f"act-{name}.jsonl"


def act_docs(tok, seq_len: int, min_len: int, n: int | None = None, model: str | None = None) -> list[tuple[int, int, list[int]]]:
    """Every document of the activation slices (``act_file``), cut as
    ``lens_docs`` cuts them: ``(slice index, line in the slice's file, token row)``, the first ``n``
    lines of each slice, rows shorter than ``min_len`` dropped. The provenance records
    (``act-<slice>.provenance.json``) give each line's source dataset, revision and row id."""
    out = []
    for si, name in enumerate(act_slices(model)):
        for line, r in enumerate(_rows(act_file(name, model), tok, seq_len)):
            if n is not None and line == n:
                break
            if len(r) >= min_len:
                out.append((si, line, r))
    return out


def rows_sha256(rows: list[list[int]]) -> str:
    """Drowse's ``token_ids_v1`` corpus hash."""
    return hashlib.sha256(repr([list(r) for r in rows]).encode("utf-8")).hexdigest()
