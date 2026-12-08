"""Lens loading and export: this project's fits (``data/fits/``, the authoritative format),
R-lenses in Drowse homes, Neuronpedia J-lenses, merging. Drowse (the ``drowse`` extra) is
imported only where a Drowse lens is read or written."""
import contextlib
import hashlib
import os
import re
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download

from neuron_lens.paths import FITS, LENS_HOMES
from neuron_lens.transport import SKIP_FIRST, Accumulator

NEURONPEDIA_REPO = "neuronpedia/jacobian-lens"
NEURONPEDIA_FILES = {
    "Qwen/Qwen3-8B": "qwen3-8b/jlens/Salesforce-wikitext/Qwen3-8B_jacobian_lens.pt",
}


@contextlib.contextmanager
def drowse_home(path: Path | None):
    """Point Drowse at ``path`` for the duration; ``None`` keeps the user's default home."""
    old = os.environ.get("DROWSE_HOME")
    if path is not None:
        os.environ["DROWSE_HOME"] = str(path)
    try:
        yield
    finally:
        if path is not None:
            if old is None:
                os.environ.pop("DROWSE_HOME", None)
            else:
                os.environ["DROWSE_HOME"] = old


def load_r_lens(model_id: str, fit: str | None):
    """The R-lens of ``data/lenses/<fit>/`` (``None``: the default Drowse home's)."""
    from drowse.lens.store import load_local_lens

    with drowse_home(None if fit is None else LENS_HOMES / fit):
        loaded = load_local_lens(model_id, "r")
    if loaded is None:
        raise FileNotFoundError(f"no R-lens for {model_id} in fit {fit!r}")
    return loaded


def merge(lenses: list):
    """Prompt-weighted mean of lenses over the same sites and layers: exactly the lens a single
    fit over the union of their (disjoint) corpora would give, since the estimator is a mean
    of per-prompt Jacobians. The lenses must be the same kind; the merge keeps it."""
    from drowse.lens.jlens import JacobianLens

    key = lenses[0].key
    if any(lens.key != key for lens in lenses):
        raise ValueError("lenses are of different kinds: " + ", ".join(sorted({lens.key.label for lens in lenses})))
    layers = {site: lenses[0].layers(site) for site in lenses[0].sites}
    if any({site: lens.layers(site) for site in lens.sites} != layers for lens in lenses):
        raise ValueError("lenses cover different sites or layers")
    total = sum(lens.n_prompts for lens in lenses)
    jac = {site: {l: sum(lens.matrix(l, site) * (lens.n_prompts / total) for lens in lenses) for l in ls}
           for site, ls in layers.items()}
    return JacobianLens(jac.get("out"), mid=jac.get("mid"), n_prompts=total, d_model=lenses[0].d_model, key=key)


def load_lens(spec: str, model_id: str) -> dict | None:
    """A lens spec's Jacobians by layer: ``logit`` (``None``, the identity), ``J`` (Neuronpedia's
    J-lens), ``R`` (the default Drowse home's R-lens), ``R:<fit>`` (``data/lenses/<fit>``),
    ``R:<fit1>+<fit2>`` (their prompt-weighted merge) or ``fit:<stem>[@mid][#even|#odd]`` (an R-lens fit file
    ``data/fits/<stem>.pt`` itself, both halves or with ``#even`` / ``#odd`` one half of its documents, for a
    split-half comparison: its ``out`` target, from each layer's output, or with ``@mid`` from each layer's MLP
    input, keyed by that layer) or ``hub[@mid]`` (the 2.x release's R-lens, ``arch.RELEASE_2X``, the whole model:
    from each layer's output, the last layer the identity, or from each MLP input) or ``home[@mid]`` (the R-lens of record
    in the model's 3.0 home, ``arch.homes``: to the penultimate layer's output) or ``record[@mid][#even|#odd]`` (the
    R-lens of record, ``arch.fits``: the local fit when it is here, else ``home``, which holds no halves). ``logit``,
    ``J``, ``fit:``, ``hub``, ``home`` and ``record`` need no Drowse."""
    if spec == "logit":
        return None
    base = re.split("[@#]", spec)[0]
    if base == "record":
        from neuron_lens.arch import fits
        r = fits(model_id)[0]
        return load_lens((r if r in ("home", "hub") else f"fit:{r}") + spec.removeprefix("record"), model_id)
    if base in ("hub", "home"):
        if "#" in spec:
            raise ValueError("a released R-lens holds no halves: fit it (02_fit.py) for a split-half comparison")
        from neuron_lens.arch import RELEASE_2X, homes, stem
        repo, _, rev = (homes("Qwen/Qwen3-8B")[0], None, RELEASE_2X) if base == "hub" else homes(model_id)
        f = "r-lens/mid.pt" if spec.endswith("@mid") else "r-lens/lens.pt"
        return torch.load(hf_hub_download(repo, f"{stem(model_id)}/{f}", revision=rev), map_location="cpu",
                          weights_only=True, mmap=True)["J"]
    if spec == "J":
        payload = torch.load(hf_hub_download(NEURONPEDIA_REPO, NEURONPEDIA_FILES[model_id]),
                             map_location="cpu", weights_only=True)
        return payload["J"]
    if spec.startswith("fit:"):
        spec, _, half = spec.removeprefix("fit:").partition("#")
        stem, _, target = spec.partition("@")
        metas, acc = load_fits([FITS / f"{stem}.pt"], "R", model_id)
        J = means(acc, metas[0], target or "out", HALVES[half])
        return {l: J[l] for l in range(J.shape[0])}
    if spec == "R":
        return load_r_lens(model_id, None)[0].jacobians
    return merge([load_r_lens(model_id, f)[0] for f in spec.removeprefix("R:").split("+")]).jacobians


def load_fits(paths: list[Path], lens: str, model_id: str | None = None) -> tuple[list[dict], Accumulator]:
    """Fits of one lens (``02_fit.py`` files, e.g. shards or corpora), summed. Their metas
    must agree except for corpus, shard and ``dim_batch``. Each must be a ``lens`` fit (``R`` or
    ``S``: both are ``[layers, d, d]``, so one would load silently as the other) of ``model_id``; an
    S fit of every layer (an R fit of fewer layers is fitted to a lower target, ``means``)."""
    metas, acc = [], None
    for path in paths:
        saved = torch.load(path, weights_only=False, map_location="cpu")
        meta = saved["meta"]
        if meta["lens"] != lens or (lens == "S" and meta["layers"] != meta["model_layers"]) \
                or model_id not in (None, meta["model"]):
            raise ValueError(f"{path} is a {meta['lens']} fit of {meta['layers']}/{meta['model_layers']} layers of "
                             f"{meta['model']}, not a {lens} fit of {model_id or 'its model'}")
        metas.append(meta)
        part = Accumulator.from_state(saved["state"])
        if acc is None:
            acc = part
        else:
            acc.merge(part)
    skip = {"corpus", "corpus_spec", "rows_sha256", "docs", "shard", "dim_batch"}
    if len({repr({k: v for k, v in m.items() if k not in skip}) for m in metas}) > 1:
        raise ValueError("fits disagree on more than corpus and shard")
    return metas, acc


HALVES = {"": None, "even": 0, "odd": 1}


def means(acc: Accumulator, meta: dict, target: str, half: int | None = None) -> torch.Tensor:
    """A fit's mean at ``target`` (``acc.mean``, of one half of its documents if ``half``) by the model's layers,
    with the layers a lens moved in from its fixed end doesn't reach read through the identity: past an R-lens's
    lower target (``02_fit.py --layers``, the penultimate lens) the logit lens, up to the residual that follows;
    below an S-lens's later source (``--source``) the embeddings. A whole fit is its mean."""
    J = acc.mean(target, half)
    eye = torch.eye(J.shape[1], J.shape[2])
    want = meta["model_layers"] - (target == "out") if meta["lens"] == "R" else len(J)
    if len(J) < want:
        J = torch.cat([J, eye.expand(want - len(J), -1, -1)])
    J[:meta.get("source", 0)] = eye
    return J


def save_drowse_lens(metas: list[dict], acc: Accumulator, home: Path, half: int | None = None) -> Path:
    """Write an R-lens fit as a Drowse lens (``local/r``) under the Drowse home ``home``, at each
    site the fit holds (Drowse's ``out`` and ``mid`` are its targets): all its documents, with
    their split-half difference, or one half of them (0 even, 1 odd) for a split-half comparison."""
    from drowse.lens.jlens import JacobianLens
    from drowse.lens.key import LensKey
    from drowse.lens.store import LensProvenance, save_lens

    meta = metas[0]
    if meta["lens"] != "R" or meta["layers"] != meta["model_layers"]:
        raise ValueError("Drowse holds R-lenses of the whole model only")
    sites = [site for site in ("out", "mid") if (site, 0) in acc.sums]
    jac = {site: dict(enumerate(acc.mean(site, half))) for site in sites}
    n = sum(acc.n_docs) if half is None else acc.n_docs[half]
    d = jac[sites[0]][0].shape[-1]
    lens = JacobianLens(jac.get("out"), mid=jac.get("mid"), n_prompts=n, d_model=d, key=LensKey("R"))
    split_half = ({site: dict(enumerate(acc.split_half(site))) for site in sites}
                  if half is None and all(acc.n_docs) else None)
    corpora = sorted({(m["corpus_spec"], m["rows_sha256"]) for m in metas})
    sha = corpora[0][1] if len(corpora) == 1 else hashlib.sha256(repr(corpora).encode()).hexdigest()
    provenance = LensProvenance(
        corpus_spec="+".join(c for c, _ in corpora), corpus_sha256=sha, corpus_hash_kind="token_ids_v1",
        seq_len=meta["seq_len"], dim_batch=meta["dim_batch"], skip_first=SKIP_FIRST,
        usable_prompt_count=n, model_layer_count=meta["model_layers"])
    with drowse_home(home):
        return save_lens(lens, meta["model"], provenance, split_half=split_half)
