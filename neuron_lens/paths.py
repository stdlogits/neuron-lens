"""Project paths and tiny runtime helpers shared across pipeline stages.

Runtime artifacts live under ``data/`` (ignored except ``data/summary``), or under
``NEURON_LENS_DATA`` when set: a directory of links into ``data/`` that keeps one run's outputs apart
(a stage run with other lenses, ``arch.fits``)."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("NEURON_LENS_DATA", ROOT / "data"))
CORPUS_DIR = DATA / "corpus"
# One DROWSE_HOME per fitted lens: Drowse always writes an R-lens to ``local/r``, so
# separate homes keep each fit (and Drowse's default home) apart.
LENS_HOMES = DATA / "lenses"
SUMMARY = DATA / "summary"
FITS = DATA / "fits"  # 02_fit.py's lens fits, the authoritative format
LOGS = ROOT / "logs"
# Local copy of the Neuron Persona Library's Qwen data (neuronpersonas.com/data/qwen/: library, combos, combos3)
LIBRARY = DATA / "external" / "qwen_neuron_library" / "library.json"


def atomic_save(obj, path: Path) -> None:
    """Save a torch checkpoint atomically via a sibling ``.tmp`` file."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def detach(script: str, log_name: str) -> None:
    """Re-exec ``script`` detached (under ``caffeinate -i`` on macOS), stripping ``--detach``."""
    LOGS.mkdir(exist_ok=True)
    log = LOGS / log_name
    cmd = [sys.executable, script, *[a for a in sys.argv[1:] if a != "--detach"]]
    if sys.platform == "darwin":
        cmd = ["caffeinate", "-i", *cmd]
    with open(log, "a") as out:  # the child keeps its own descriptor
        p = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                             start_new_session=True, env={**os.environ, "PYTHONUNBUFFERED": "1"})
    print(f"detached: pid {p.pid}, log {log}")
