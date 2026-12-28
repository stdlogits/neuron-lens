"""Optimised image and audio reads of Gemma 4 12B's best-labelled MLP neuron poles: the patch or sound
that most raises each, found by gradient ascent through the model (the S-lens read is the start).

The S-lens read alone moves a pole's read projection but raises its activation only in the first
layers (images; audio not at all), while reads optimised from it raise their pole through L23
(``checks/media_lens.py``). So, per modality and layer L0-L35, the ``--per-layer`` poles with the
strongest reliable exemplar label (``13_media_activations.py``: past the shuffled-label null and in
the top 5 of both halves; by the label's z) get one: a single slot pattern, the same in all 64 slots,
added at ``ε`` (images: 0.08 of the pixel range at its peak, clipped to [0, 1]; audio: 0.3 of each
frame's RMS), ``--steps`` steps of Adam (lr 0.1) on the pole's mean activation over the slots of
``--fit`` documents, two a step, from the S-lens read (``14_media_tables.py``'s ``read_S_basis``
through the embedder), as ``checks/media_lens.py`` part C.

Each is then scored on ``--test`` held-out documents: the pole's mean activation over the slots
with the read added, minus without (``gain``), and the same for the S-lens read it started from
(``gain_lens``). Images: COCO 2014 val past the image S-lens's 1,000 (``media.images``), the fit
documents first, then the test ones. Sounds: ESC-50 (``media.sounds(…, "esc")``), the fit clips
first, then the test ones; the audio S-lens was fitted on all of ESC-50's clips, so the test clips
are new to the optimisation but not to the lens.

One file per modality, ``mlp_neurons/<modality>_optimised.parquet``: ``site``, ``layer``, ``unit``, ``pole``,
``label``, ``label_z``, ``gain``, ``gain_lens``, ``act_base`` (the mean activation without), and
``opt_png`` (images: the 48 × 48 patch, as ``read_png``) or ``opt_wave`` (audio: 640 samples, fp16,
in units of a frame's RMS).

    NEURON_LENS_MODEL=google/gemma-4-12B python scripts/pipeline/media/optimised.py --modality image [--per-layer 48]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from transformers import AutoModelForCausalLM, AutoProcessor

from relp.adapters import decoder_stack

from neuron_lens import device as dev_util
from neuron_lens.data import metadata
from neuron_lens.models import plans, registry
from neuron_lens.data.catalog import MODEL, catalog_dir, with_hf_image_metadata, write_table
from neuron_lens.data.media import images, processed, slot_token, sounds
from neuron_lens.paths import SUMMARY

SLOTS = 64
EPS = {"image": 0.08, "audio": 0.3}
LAYERS = range(36)  # where optimised reads still raise their pole (L0-L35)
FIT_OFFSET = 1000  # the image S-lens was fitted on COCO val's first 1,000: optimise and test past them


def summarize(modality: str, path=None) -> None:
    """The release card's numbers for one modality, by depth band (``plans.bands``, through the last optimised layer), into
    ``data/summary/media_optimised_<model>.json``: poles, the median held-out gain of the optimised
    read and of the S-lens read, and the shares raising the pole and beating the S-lens read."""
    import pandas as pd
    t = pd.read_parquet(path or catalog_dir() / "mlp_neurons" / f"{modality}_optimised.parquet", columns=["layer", "gain", "gain_lens"])
    out_path = SUMMARY / f"media_optimised_{registry.stem(MODEL)}.json"
    out = json.loads(out_path.read_text()) if out_path.exists() else {}
    last = int(t.layer.max())
    out[modality] = {f"L{lo}-L{min(hi, last)}": {"poles": len(d), "gain": float(d["gain"].median()), "gain_lens": float(d["gain_lens"].median()),
                                                 "raises": float((d["gain"] > 0).mean()), "beats_lens": float((d["gain"] > d["gain_lens"]).mean())}
                     for lo, hi in plans.bands(MODEL) if lo <= last for d in [t[(t.layer >= lo) & (t.layer <= hi)]]}
    out_path.write_text(json.dumps(out, indent=1) + "\n")


def select_poles(t, per_layer: int):
    """Per-layer selection of the ``per_layer`` poles with strongest reliable labels by ``|label_z|``."""
    return t[t["sig"] & t["stable"]].sort_values("label_z", key=lambda s: s.abs(), ascending=False).head(per_layer)


def perturb(x: torch.Tensor, r: torch.Tensor, modality: str) -> torch.Tensor:
    """Add one slot pattern ``r`` (``[B, D]``) to every slot of ``x`` (``[B, slots(+pad), D]``) at scale ``EPS``."""
    r = r[:, None]
    if modality == "image":
        y = x.clone()
        y[:, :SLOTS] = (x[:, :SLOTS] + EPS["image"] * r / r.abs().amax(-1, keepdim=True).clamp_min(1e-12)).clamp(0, 1)
        return y
    rms = x.pow(2).mean(-1, keepdim=True).sqrt()
    return x + EPS["audio"] * rms * r / r.pow(2).mean(-1, keepdim=True).clamp_min(1e-24).sqrt().clamp_min(1e-12)


def init_w(r0: torch.Tensor, modality: str) -> tuple[torch.Tensor, float]:
    """Initialize unconstrained optimisation parameter ``w`` from S-lens start ``r0``."""
    scale = (r0.abs().amax(-1, keepdim=True) if modality == "image"
             else r0.pow(2).mean(-1, keepdim=True).sqrt()).clamp_min(1e-12)
    k = 1.0 if modality == "image" else 3.0
    return (r0 / scale / k).clamp(-0.95, 0.95).atanh().clone().requires_grad_(True), k


def normalize_wave(opt: torch.Tensor) -> torch.Tensor:
    """Normalize audio waveform rows by per-row RMS with a zero-safe floor."""
    return opt / opt.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)


class _Stop(Exception):
    """Sentinel raised after capturing the deepest active layer's ``mlp.down_proj`` input."""


class GroupCapture:
    """Hooks only the active group's decoder layers and early-stops the decoder immediately after
    capturing the deepest active layer's ``mlp.down_proj`` input."""

    def __init__(self, layers_mod, group_poles: list[tuple[int, int, int]], dev: str | torch.device):
        if not group_poles:
            raise ValueError("group_poles must be non-empty")
        self.layers_mod = layers_mod
        self.dev = dev
        self.by_layer: dict[int, list[int]] = {}
        for k_idx, (L, _n, _p) in enumerate(group_poles):
            self.by_layer.setdefault(L, []).append(k_idx)
        self.active_layers = sorted(self.by_layer)
        self.max_L = self.active_layers[-1]
        self.idx = {L: torch.tensor([group_poles[i][1] for i in ix], device=dev) for L, ix in self.by_layer.items()}
        order = torch.tensor([i for L in self.active_layers for i in self.by_layer[L]], device=dev)
        self.inv = torch.empty_like(order)
        self.inv[order] = torch.arange(len(group_poles), device=dev)
        self.sign = torch.tensor([p for _, _, p in group_poles], dtype=torch.float32, device=dev)
        self.caught: dict[int, torch.Tensor] = {}
        self._hooks: list = []

    def __enter__(self):
        try:
            for L in self.active_layers:
                stop = (L == self.max_L)

                def _hook(_m, a, L=L, stop=stop):
                    self.caught[L] = a[0][..., self.idx[L]]
                    if stop:
                        raise _Stop

                self._hooks.append(self.layers_mod[L].mlp.down_proj.register_forward_pre_hook(_hook))
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def __exit__(self, *_exc):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()
        self.caught.clear()

    def run(self, forward_fn, slot_mask: torch.Tensor) -> torch.Tensor:
        self.caught.clear()
        try:
            forward_fn()
        except _Stop:
            pass
        m = slot_mask.float()
        m = m / m.sum(1, keepdim=True)
        a = torch.cat([self.caught[L].float() for L in self.active_layers], -1)[..., self.inv]
        self.caught.clear()
        return (self.sign * a * m[..., None]).sum(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modality", required=True, choices=("image", "audio"))
    ap.add_argument("--per-layer", type=int, default=48)
    ap.add_argument("--fit", type=int, default=128)
    ap.add_argument("--test", type=int, default=8)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--group", type=int, default=None, help="poles optimised together (auto-sized by VRAM if omitted)")
    ap.add_argument("--device", default=dev_util.default())
    ap.add_argument("--layers", default=None, help="a-b (default L0-L35)")
    ap.add_argument("--out", default=None, help="output file (default mlp_neurons/<modality>_optimised.parquet)")
    args = ap.parse_args()
    layers = LAYERS if args.layers is None else range(int(args.layers.split("-")[0]), int(args.layers.split("-")[1]) + 1)
    dev, modality = args.device, args.modality
    dev_util.enable_tf32(dev)
    t0 = time.perf_counter()
    import importlib.util
    spec = importlib.util.spec_from_file_location("media_tables", str(Path(__file__).with_name("tables.py")))
    mt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mt)
    to_media = mt.embedder(modality)

    # The poles: per layer, the strongest reliable labels, with their S-lens reads.
    poles, start = [], []
    for L in layers:
        t = pq.read_table(catalog_dir() / "mlp_neurons" / modality / f"L{L:02d}.parquet",
                          columns=["layer", "unit", "pole", "label", "label_z", "sig", "stable", "read_S_basis"]).to_pandas()
        t = select_poles(t, args.per_layer)
        poles += [(int(r.layer), int(r.unit), int(r.pole), r.label, float(r.label_z)) for r in t.itertuples()]
        start.append(torch.tensor(np.stack(t["read_S_basis"].to_numpy())).float())
    basis = mt.released(f"{modality}/s-lens", "mid.pt")["basis"].float()
    r_lens = to_media(torch.cat(start) @ basis).reshape(len(poles), -1)  # [P, D]: each pole's S-lens read
    P = len(poles)
    print(f"{modality}: {P} poles over {len(layers)} layers [{time.perf_counter() - t0:.0f}s]", flush=True)

    lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(dev).eval()
    lm.requires_grad_(False)
    vram_gb = (dev_util.total_memory(dev) or 0) / 2**30
    G = args.group if args.group is not None else (16 if (vram_gb == 0 or vram_gb >= 70) else 8 if vram_gb >= 56 else 4)
    use_ckpt = 0 < vram_gb <= 50 and hasattr(lm, "gradient_checkpointing_enable")
    if use_ckpt:
        lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = decoder_stack(lm)
    proc = AutoProcessor.from_pretrained(MODEL)
    items = images(args.fit + args.test, offset=FIT_OFFSET) if modality == "image" else sounds(args.fit + args.test, "esc")
    docs = [processed(proc, modality, x) for x in items]
    fit, test = docs[:args.fit], docs[args.fit:]
    sid, key = slot_token(proc, modality), ("pixel_values" if modality == "image" else "input_features")

    def stack(batch):
        return {k: torch.cat([b[k] for b in batch]).to(dev) for k in batch[0]}

    def run(cap: GroupCapture, batch, r=None):
        inp = stack(batch)
        x = inp[key].float()
        inp[key] = (perturb(x, r, modality) if r is not None else x).to(torch.bfloat16)
        return cap.run(lambda: lm.model(**inp, use_cache=False), inp["input_ids"] == sid)

    opt = torch.zeros_like(r_lens)
    if use_ckpt:
        lm.train()  # GradientCheckpointingLayer only checkpoints when training=True (Gemma 4 dropout=0)
    try:
        for g0 in range(0, P, G):
            ps = list(range(g0, min(P, g0 + G)))
            group_poles = [(poles[i][0], poles[i][1], poles[i][2]) for i in ps]
            g = len(ps)
            r0 = r_lens[ps].to(dev)
            w, k = init_w(r0, modality)
            adam = torch.optim.Adam([w], lr=0.1)
            own = torch.arange(g, device=dev).repeat(2)
            rows = torch.arange(2 * g, device=dev)
            with GroupCapture(model.layers, group_poles, dev) as cap:
                for step in range(args.steps):
                    pick = np.random.default_rng(step + g0).choice(len(fit), 2, replace=False)
                    batch = [fit[j] for j in pick for _ in ps]
                    with torch.enable_grad():
                        m = run(cap, batch, (k * torch.tanh(w)).repeat(2, 1))  # [2·g, g]
                        loss = -m[rows, own].mean()
                        adam.zero_grad()
                        loss.backward()
                    adam.step()
            opt[ps] = (k * torch.tanh(w)).detach().cpu()
            if g0 // G % 10 == 0:
                print(f"{time.strftime('%H:%M:%S')} {modality}: optimised {g0 + len(ps)}/{P} [{time.perf_counter() - t0:.0f}s]", flush=True)
    finally:
        lm.eval()

    # Held out: each pole's gain from its optimised read and from its S-lens read.
    gain, gain_lens, base = (torch.zeros(P) for _ in range(3))
    with torch.no_grad():
        if P > 0:
            all_poles = [(L, n, p) for L, n, p, _, _ in poles]
            with GroupCapture(model.layers, all_poles, dev) as cap:
                for d in test:
                    base += run(cap, [d])[0].cpu() / len(test)
        for g0 in range(0, P, 32):
            ps = list(range(g0, min(P, g0 + 32)))
            group_poles = [(poles[i][0], poles[i][1], poles[i][2]) for i in ps]
            diag = torch.arange(len(ps), device=dev)
            with GroupCapture(model.layers, group_poles, dev) as cap:
                for d in test:
                    for r_all, out in ((opt, gain), (r_lens, gain_lens)):
                        m = run(cap, [d] * len(ps), r_all[ps].to(dev))
                        out[ps] += m[diag, diag].cpu() / len(test)
    gain, gain_lens = gain - base, gain_lens - base
    cols = {"site": pa.array(["mlp"] * P, pa.string()),
            "layer": pa.array([p[0] for p in poles], pa.int16()),
            "unit": pa.array([p[1] for p in poles], pa.int32()),
            "pole": pa.array([p[2] for p in poles], pa.int8()),
            "label": pa.array([p[3] for p in poles], pa.string()),
            "label_z": pa.array([p[4] for p in poles], pa.float32()),
            "gain": pa.array(gain.numpy(), pa.float32()),
            "gain_lens": pa.array(gain_lens.numpy(), pa.float32()),
            "act_base": pa.array(base.numpy(), pa.float32())}
    if modality == "image":
        cols["opt_png"] = pa.array(mt.pngs(opt.reshape(P, mt.SIDE, mt.SIDE, 3)), pa.struct([("bytes", pa.binary()), ("path", pa.string())]))
    else:
        o = normalize_wave(opt)
        cols["opt_wave"] = pa.FixedSizeListArray.from_arrays(pa.array(o.half().flatten().numpy()), o.shape[1])
    tab = pa.table(cols)
    if modality == "image":
        tab = with_hf_image_metadata(tab, ("opt_png",))
    write_table(tab, Path(args.out) if args.out else catalog_dir() / "mlp_neurons" / f"{modality}_optimised.parquet")
    if args.out is None:
        if args.layers is None:
            summarize(modality)
        metadata.write_manifest(MODEL)
    print(f"{modality}: {P} optimised reads; held-out gain median {gain.median():.3g} (S-lens read {gain_lens.median():.3g}), "
          f"past the S-lens read for {(gain > gain_lens).float().mean():.0%}, positive for {(gain > 0).float().mean():.0%} "
          f"[{time.perf_counter() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
