#!/usr/bin/env python3
"""Resolve the newest stable PyTorch wheel and newest supported CUDA index.

Queries PyPI (for the latest stable PyTorch version as an early-stop hint) and
PyTorch's wheel index (https://download.pytorch.org/whl/) to select:
  1. the newest stable PyTorch release with a wheel for this Python/arch, and
  2. for that PyTorch release, the newest CUDA cuXYZ index <= the driver's
     maximum supported CUDA version.

Needed because ``uv --torch-backend auto`` only knows CUDA indexes up to its
compiled-in table (e.g. cu132), missing newer indexes like cu135.

Prints ``<version> <backend> <driver_cuda>`` (e.g. ``2.16.0+cu135 cu135 13.5``).
"""
from __future__ import annotations

import argparse
import ctypes
import json
import platform
import re
import subprocess
import sys
import sysconfig
import urllib.parse
import urllib.request
from typing import Callable

PYPI_TORCH_JSON = "https://pypi.org/pypi/torch/json"
PYTORCH_WHL_ROOT = "https://download.pytorch.org/whl/"
USER_AGENT = "neuron-lens-ops/1.0"
MAX_CU_DIRS = 5

STABLE_VER_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:\.post(\d+))?$")
CU_DIR_RE = re.compile(r'href="(?:https?://[^/]+)?/?(?:whl/)?(cu(\d+))/?"')
NVIDIA_SMI_CUDA_RE = re.compile(r"CUDA(?:\s+UMD)?\s+Version:\s*(\d+)\.(\d+)")


def parse_stable_version(ver: str) -> tuple[int, int, int, int] | None:
    m = STABLE_VER_RE.match(ver)
    if not m:
        return None
    major, minor, patch, post = m.groups()
    return (int(major), int(minor), int(patch), int(post) if post is not None else -1)


def parse_cu_tag(tag: str) -> tuple[int, int] | None:
    m = re.fullmatch(r"cu(\d+)", tag)
    if not m:
        return None
    n = int(m.group(1))
    return None if n < 10 else divmod(n, 10)


def parse_cuda_version(s: str) -> tuple[int, int]:
    m = re.fullmatch(r"(\d+)\.(\d+)", s.strip())
    if not m:
        raise ValueError(f"invalid CUDA version: {s!r}")
    return (int(m.group(1)), int(m.group(2)))


def detect_driver_cuda() -> tuple[int, int] | None:
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        ver = ctypes.c_int()
        if libcuda.cuDriverGetVersion(ctypes.byref(ver)) == 0 and ver.value > 0:
            return (ver.value // 1000, (ver.value % 1000) // 10)
    except OSError:
        pass
    try:
        out = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.DEVNULL)
        m = NVIDIA_SMI_CUDA_RE.search(out)
        if m:
            return (int(m.group(1)), int(m.group(2)))
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def default_python_tag() -> tuple[str, int, bool]:
    major, minor = sys.version_info[:2]
    free_threaded = bool(sysconfig.get_config_var("Py_GIL_DISABLED"))
    abi = f"cp{major}{minor}{'t' if free_threaded else ''}"
    return (f"cp{major}{minor}-{abi}", minor, free_threaded)


def fetch_text(url: str, timeout: float = 15.0) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def parse_cu_dirs(root_html: str) -> list[tuple[tuple[int, int], str]]:
    seen: dict[str, tuple[int, int]] = {}
    for tag, _digits in CU_DIR_RE.findall(root_html):
        parsed = parse_cu_tag(tag)
        if parsed is not None:
            seen[tag] = parsed
    return sorted(((ver, tag) for tag, ver in seen.items()), reverse=True)


def highest_torch_in_index(
    html: str,
    cu_tag: str,
    py_tag: str,
    arch: str,
    *,
    py_minor: int | None = None,
    free_threaded: bool = False,
) -> tuple[tuple[int, int, int, int], str] | None:
    unquoted = urllib.parse.unquote(html)
    wheel_re = re.compile(
        r"torch-([0-9]+\.[0-9]+\.[0-9]+(?:\.post[0-9]+)?)\+"
        + re.escape(cu_tag)
        + r"(?:-[0-9][0-9a-zA-Z._]*)?-(cp3(\d+)-(?:cp3\d+t?|abi3))-[^\"'<> /\s]*(?:manylinux[^\"'<> /\s]*|linux)_"
        + re.escape(arch)
        + r"\.whl"
    )
    best: tuple[tuple[int, int, int, int], str] | None = None
    for base_ver, tag_pair, tag_minor_s in wheel_re.findall(unquoted):
        if tag_pair != py_tag:
            if free_threaded or not tag_pair.endswith("-abi3"):
                continue
            if py_minor is not None and int(tag_minor_s) > py_minor:
                continue
        key = parse_stable_version(base_ver)
        if key is None:
            continue
        full_ver = f"{base_ver}+{cu_tag}"
        if best is None or key > best[0]:
            best = (key, full_ver)
    return best


def fetch_pypi_latest_torch(fetcher: Callable[[str], str]) -> tuple[int, int, int, int] | None:
    try:
        data = json.loads(fetcher(PYPI_TORCH_JSON))
    except Exception:
        return None
    best = parse_stable_version(str(data.get("info", {}).get("version", "")))
    if best is not None:
        return best
    for ver in data.get("releases", ()):
        key = parse_stable_version(ver)
        if key is not None and (best is None or key > best):
            best = key
    return best


def resolve_target(
    *,
    driver_cuda: tuple[int, int],
    py_tag: str,
    py_minor: int | None,
    free_threaded: bool,
    arch: str,
    fetcher: Callable[[str], str] = fetch_text,
    max_cu_dirs: int = MAX_CU_DIRS,
) -> tuple[str, str]:
    pypi_latest = fetch_pypi_latest_torch(fetcher)
    root_html = fetcher(PYTORCH_WHL_ROOT)
    eligible = [(ver, tag) for ver, tag in parse_cu_dirs(root_html) if ver <= driver_cuda]
    if not eligible:
        raise RuntimeError(f"no PyTorch cu* index found for driver CUDA <= {driver_cuda[0]}.{driver_cuda[1]}")

    best: tuple[tuple[int, int, int, int], tuple[int, int], str, str] | None = None
    for cu_ver, cu_tag in eligible[:max_cu_dirs]:
        try:
            index_html = fetcher(f"{PYTORCH_WHL_ROOT}{cu_tag}/torch/")
        except Exception:
            continue
        found = highest_torch_in_index(
            index_html, cu_tag, py_tag, arch, py_minor=py_minor, free_threaded=free_threaded,
        )
        if found is None:
            continue
        ver_key, full_ver = found
        candidate = (ver_key, cu_ver, full_ver, cu_tag)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
        if pypi_latest is not None and ver_key >= pypi_latest:
            break

    if best is None:
        raise RuntimeError(
            f"no stable PyTorch wheel for {py_tag} {arch} with CUDA <= {driver_cuda[0]}.{driver_cuda[1]}"
        )
    return (best[2], best[3])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--driver-cuda", help="Override driver CUDA version (e.g. 13.5)")
    parser.add_argument("--python-tag", help="Override wheel python-abi tag (e.g. cp313-cp313)")
    parser.add_argument("--arch", help="Override architecture (e.g. x86_64)")
    args = parser.parse_args(argv)

    if args.driver_cuda:
        driver_cuda = parse_cuda_version(args.driver_cuda)
    else:
        driver_cuda = detect_driver_cuda()
        if driver_cuda is None:
            print("cannot detect NVIDIA driver CUDA version", file=sys.stderr)
            return 1

    if args.python_tag:
        py_tag = args.python_tag
        m = re.fullmatch(r"cp3(\d+)-cp3\d+(t?)", py_tag)
        py_minor = int(m.group(1)) if m else None
        free_threaded = bool(m and m.group(2))
    else:
        py_tag, py_minor, free_threaded = default_python_tag()

    arch = args.arch or platform.machine()
    try:
        full_ver, cu_tag = resolve_target(
            driver_cuda=driver_cuda, py_tag=py_tag, py_minor=py_minor,
            free_threaded=free_threaded, arch=arch,
        )
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print(f"{full_ver} {cu_tag} {driver_cuda[0]}.{driver_cuda[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
