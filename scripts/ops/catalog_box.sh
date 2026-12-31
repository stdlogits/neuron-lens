#!/usr/bin/env bash
# The catalog passes that need a GPU, on a CUDA machine with about 96 GB of GPU memory, 300 GB of RAM
# and 420 GB of disk (for Qwen3-8B and Gemma 4 12B). MODELS lists the models (default those two); MEDIA=1 in the
# environment adds Gemma 4's media stages:
#
#   git clone https://github.com/stdlogits/neuron-lens && cd neuron-lens
#   hf auth login                   # or export HF_TOKEN: Gemma 4 is gated
#   bash scripts/ops/catalog_box.sh
#
# Installs the package with its media and fla extras and torch (uv picks the CUDA build; set TORCH_ARGS if it cannot,
# for example TORCH_ARGS="--index-url https://download.pytorch.org/whl/cu128"), builds any corpus or token count not
# already in data/ (at the revisions in data/corpus/*.provenance.json; each model's chat slice and counts), and starts
# scripts/ops/catalog_queue.sh detached for the models, which downloads each at its turn; SETUP_ONLY=1 stops before the
# queue (then start one queue per GPU, as its header says). Progress is in logs/catalog_queue.log, each stage's output
# in logs/<stage>_<model>.log. A rerun of the queue skips finished stages and resumes the long ones from their
# checkpoints.
#
# When the queue is done, copy the results to the machine that keeps the catalog and destroy the box:
#
#   rsync -av --include='*/' --include='*.parquet' --include='*.json' --include='*.pt' --exclude='*' box:neuron-lens/data/catalog/ data/catalog/
#   rsync -av box:neuron-lens/data/acts/ data/acts/
#   rsync -av box:neuron-lens/data/causal/ data/causal/
#   rsync -av box:neuron-lens/data/summary/ data/summary/
#   rsync -av box:neuron-lens/logs/ logs/box/
set -euo pipefail
cd "$(dirname "$0")/../.."
_priv=()
[ "$(id -u)" -ne 0 ] && command -v sudo > /dev/null && _priv=(sudo)
# Disable preinstalled Vast.ai web portals, quick-tunnels, and Jupyter (leaves sshd alone).
if [ -d /opt/portal-aio ] || [ -f /etc/supervisor/conf.d/instance_portal.conf ]; then
    _svcs=(instance_portal tunnel_manager caddy jupyter syncthing tensorboard)
    command -v supervisorctl > /dev/null && "${_priv[@]}" supervisorctl stop "${_svcs[@]}" > /dev/null 2>&1 || true
    for _s in "${_svcs[@]}"; do
        if [ -f "/etc/supervisor/conf.d/${_s}.conf" ]; then
            "${_priv[@]}" mkdir -p /etc/supervisor/conf.d.disabled
            "${_priv[@]}" mv -f "/etc/supervisor/conf.d/${_s}.conf" "/etc/supervisor/conf.d.disabled/${_s}.conf" || true
        fi
    done
    command -v supervisorctl > /dev/null && { "${_priv[@]}" supervisorctl reread > /dev/null 2>&1 || true; "${_priv[@]}" supervisorctl update > /dev/null 2>&1 || true; }
    "${_priv[@]}" pkill -TERM -f '/opt/[p]ortal-aio/|[j]upyter-(notebook|lab)|[i]pykernel_launcher' 2>/dev/null || true
    sleep 1
    "${_priv[@]}" pkill -KILL -f '/opt/[p]ortal-aio/tunnel_manager/cloudflared|[j]upyter-(notebook|lab)|[i]pykernel_launcher' 2>/dev/null || true
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # plain HTTP to the Hub: xet's client stalled at ~100 KB/s on GPU boxes where HTTP ran at 20+ MB/s

if [ "${MEDIA:-0}" = 1 ]; then  # the synthetic images are drawn in these
    "${_priv[@]}" apt-get update -qq || true
    "${_priv[@]}" apt-get install -y -qq fonts-noto-core fonts-noto-cjk fonts-noto-extra
fi

command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
UV=uv
[ -d .venv ] || $UV venv --python 3.13 .venv
source .venv/bin/activate
_pkg='.'
[ "${MEDIA:-0}" = 1 ] && _pkg='.[media]'
# Resolve newest stable CUDA torch <= driver CUDA directly from download.pytorch.org/whl/
# (uv --torch-backend auto caps at its compiled-in table and misses newer indexes like cu135).
TORCH_INDEX_ARGS=()
TORCH_SPEC=()
TORCH_VER=""
TORCH_BACKEND=""
CONSTRAINT_ARGS=()
if [ -n "${TORCH_ARGS:-}" ]; then
    read -ra TORCH_INDEX_ARGS <<< "$TORCH_ARGS"
elif _resolved="$(python scripts/ops/torch_target.py 2>/dev/null)"; then
    read -r TORCH_VER TORCH_BACKEND _drv_cuda <<< "$_resolved"
    echo "torch: resolved torch==$TORCH_VER ($TORCH_BACKEND, driver CUDA $_drv_cuda)"
    TORCH_INDEX_ARGS=(
        --index https://pypi.org/simple
        --default-index "https://download.pytorch.org/whl/$TORCH_BACKEND"
        --index-strategy unsafe-first-match
    )
    TORCH_SPEC=("torch==$TORCH_VER")
    printf 'torch==%s\n' "$TORCH_VER" > .venv/constraints.txt
    CONSTRAINT_ARGS=(-c .venv/constraints.txt)
else
    TORCH_INDEX_ARGS=(--torch-backend auto)
fi
$UV pip install --quiet "${TORCH_INDEX_ARGS[@]}" "${TORCH_SPEC[@]}" -e "$_pkg" ninja setuptools wheel
if [ -z "$TORCH_VER" ]; then
    TORCH_VER="$(python -c 'import torch; print(torch.__version__)' 2>/dev/null || true)"
    if [[ "$TORCH_VER" == *+cu* ]]; then
        TORCH_BACKEND="${TORCH_VER##*+}"
        printf 'torch==%s\n' "$TORCH_VER" > .venv/constraints.txt
        CONSTRAINT_ARGS=(-c .venv/constraints.txt)
        TORCH_INDEX_ARGS=(
            --index https://pypi.org/simple
            --default-index "https://download.pytorch.org/whl/$TORCH_BACKEND"
            --index-strategy unsafe-first-match
        )
    fi
fi
hf auth whoami > /dev/null || { echo "log in first (hf auth login, or export HF_TOKEN): Gemma 4 is gated"; exit 1; }

mkdir -p logs
# Stream the 4 shared corpora in parallel while fla + causal-conv1d install/compile (neither imports fla).
_corpus_pids=()
_build_shared() {
    local name="$1" n="$2" file="$3"
    [ -s "$file" ] && [ "$(wc -l < "$file")" -ge "$n" ] || \
        NEURON_LENS_MODEL=Qwen/Qwen3-8B python scripts/pipeline/act_corpus.py --docs "$name=$n" >> "logs/corpus_$name.log" 2>&1
}
(
    if [ ! -s data/corpus/dclm.jsonl ] || [ "$(wc -l < data/corpus/dclm.jsonl)" -lt 1000 ]; then
        python scripts/pipeline/lens_corpus.py --docs 1000 >> logs/corpus_lens.log 2>&1
    fi
) &
_corpus_pids+=($!)
if [ -s data/corpus/dclm.provenance.json ]; then
    _build_shared dclm 40000 data/corpus/act-dclm.jsonl &
    _corpus_pids+=($!)
fi
_build_shared zh 8000 data/corpus/act-zh.jsonl &
_corpus_pids+=($!)
_build_shared code 8000 data/corpus/act-code.jsonl &
_corpus_pids+=($!)

# The fla extra: HF's forward passes through Gated DeltaNet (Qwen3.5, Olmo Hybrid, Olmicro) take flash-linear-attention's
# kernels and causal-conv1d's convolution when they are installed, torch's slower paths otherwise (the fits run
# relp/kernels/cuda.py either way). Upstream causal-conv1d wheels stop at torch 2.10 and setup.py hardcodes 9 SM arches;
# build a single-SM wheel against the exact cuda-toolkit wheel matching installed torch (no system nvcc required/mismatched).
if [ -z "${MAX_JOBS:-}" ]; then
    _nproc="$(nproc 2>/dev/null || echo 8)"
    _ram_gb="$(awk '/MemTotal:/ {printf "%d", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo 64)"
    _ram_jobs=$(( _ram_gb / 4 ))
    [ "$_ram_jobs" -lt 4 ] && _ram_jobs=4
    export MAX_JOBS=$(( _nproc < _ram_jobs ? _nproc : _ram_jobs ))
fi
FLA_REF="${FLA_REF:-patches}"
FLA_PKG=""
for _url in ${FLA_REPO:+"$FLA_REPO"} \
    "https://github.com/stdlogits/flash-linear-attention.git" \
    "ssh://git@github.com/stdlogits/flash-linear-attention.git"; do
    if GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes}" \
        git ls-remote --exit-code "$_url" "refs/heads/$FLA_REF" > /dev/null 2>&1; then
        FLA_PKG="git+${_url}@${FLA_REF}"
        break
    fi
done
build_causal_conv1d_wheel() {  # builds single-SM causal-conv1d wheel into $1
    local out_dir="$1" cap toolkit url tmp src cuda rc
    cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n1 | tr -dc '0-9' || true)"
    [ -n "$cap" ] || return 1
    toolkit="$(python -c 'from importlib.metadata import version; print(version("cuda-toolkit"))' 2>/dev/null || true)"
    url="$(python - "${CAUSAL_CONV1D:-}" <<'EOF'
import json, sys, urllib.request
ver = sys.argv[1]
ep = f"https://pypi.org/pypi/causal-conv1d/{ver}/json" if ver else "https://pypi.org/pypi/causal-conv1d/json"
with urllib.request.urlopen(ep, timeout=15) as r:
    d = json.load(r)
print(next(u["url"] for u in d["urls"] if u["packagetype"] == "sdist"))
EOF
)" || return 1
    mkdir -p "$HOME/.cache" "$out_dir" || return 1
    tmp="$(mktemp -d "$HOME/.cache/causal-conv1d.XXXXXX")" || return 1
    # Explicit `|| exit` throughout (bash ignores `set -e` when a function is called inside `if`).
    (
        curl -fsSL --retry 2 "$url" -o "$tmp/sdist.tar.gz" || exit
        tar -xzf "$tmp/sdist.tar.gz" -C "$tmp" || exit
        src="$(echo "$tmp"/causal_conv1d-*)"
        [ -d "$src" ] || exit 1
        python - "$src/setup.py" "$cap" <<'EOF' || exit
import re, sys
path, cap = sys.argv[1:]
text = open(path).read()
text, n = re.subn(r'cc_flag\.append\("(-gencode|arch=compute_\d+,code=sm_\d+)"\)', "pass", text)
text, m = re.subn(r"cc_flag = \[\]", f'cc_flag = ["-gencode", "arch=compute_{cap},code=sm_{cap}"]', text)
if n and m == 1:
    open(path, "w").write(text)
EOF
        if [ -n "$toolkit" ] && [ -n "$TORCH_VER" ] && [ -n "$TORCH_BACKEND" ]; then
            # Throwaway build venv on ~/.cache (hardlinks torch from uv cache) with exact matching nvcc from cuda-toolkit.
            $UV venv -q -p "$(command -v python)" "$tmp/venv" || exit
            $UV pip install -q -p "$tmp/venv" "${TORCH_INDEX_ARGS[@]}" \
                "torch==$TORCH_VER" "cuda-toolkit[crt,nvcc,nvvm]==$toolkit" \
                setuptools wheel ninja packaging numpy || exit
            cuda="$(echo "$tmp"/venv/lib/python3.*/site-packages/nvidia/cu[0-9]*)"
            [ -x "$cuda/bin/nvcc" ] || { echo "no nvcc in cuda-toolkit $toolkit wheels" >&2; exit 1; }
            ln -sf "$(basename "$cuda"/lib/libcudart.so.*)" "$cuda/lib/libcudart.so" || exit
            [ -e "$cuda/lib64" ] || ln -s lib "$cuda/lib64" || exit
            CUDA_HOME="$cuda" PATH="$tmp/venv/bin:$PATH" CAUSAL_CONV1D_FORCE_BUILD=TRUE \
                $UV build -q --wheel --no-build-isolation -p "$tmp/venv/bin/python" --out-dir "$out_dir" "$src" || exit
        else
            CAUSAL_CONV1D_FORCE_BUILD=TRUE \
                $UV build -q --wheel --no-build-isolation -p "$(command -v python)" --out-dir "$out_dir" "$src" || exit
        fi
    )
    rc=$?
    rm -rf "$tmp"
    return "$rc"
}

_cc1d_pkgs=()
_cc1d_dir=""
if ! python -c 'import torch, causal_conv1d_cuda' > /dev/null 2>&1; then
    _cc1d_dir="$(mktemp -d "${TMPDIR:-/tmp}/cc1d-wheel.XXXXXX")"
    echo "causal-conv1d: building single-SM wheel (MAX_JOBS=$MAX_JOBS)"
    if build_causal_conv1d_wheel "$_cc1d_dir"; then
        _cc1d_whl="$(ls "$_cc1d_dir"/causal_conv1d-*.whl 2>/dev/null | head -n1 || true)"
        if [ -n "$_cc1d_whl" ]; then
            _cc1d_pkgs=("$_cc1d_whl")
        else
            _cc1d_pkgs=("causal-conv1d>=1.5.0")
        fi
    else
        echo "causal-conv1d: single-SM helper failed, falling back to uv pip build"
        _cc1d_pkgs=("causal-conv1d>=1.5.0")
    fi
fi
if [ -n "$FLA_PKG" ]; then
    echo "fla: installing $FLA_PKG"
    $UV pip install --quiet "${CONSTRAINT_ARGS[@]}" "${TORCH_INDEX_ARGS[@]}" \
        --no-build-isolation-package causal-conv1d "$FLA_PKG" "${_cc1d_pkgs[@]}"
else
    echo "fla: fork unreachable, installing upstream"
    $UV pip install --quiet "${CONSTRAINT_ARGS[@]}" "${TORCH_INDEX_ARGS[@]}" \
        --no-build-isolation-package causal-conv1d "flash-linear-attention>=0.6.0" "${_cc1d_pkgs[@]}"
fi
[ -n "$_cc1d_dir" ] && rm -rf "$_cc1d_dir"
$UV cache clean > /dev/null 2>&1 || true
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_properties(0).total_memory >> 30, 'GiB')"

_corpus_ok=1
for _pid in "${_corpus_pids[@]}"; do
    wait "$_pid" || _corpus_ok=0
done
[ "$_corpus_ok" = 1 ] || { echo "FAILED shared corpus build: see logs/corpus_*.log" >&2; exit 1; }
_build_shared dclm 40000 data/corpus/act-dclm.jsonl

if [ -z "${MODELS+x}" ]; then
    if [ "${SETUP_ONLY:-0}" = 1 ]; then
        MODELS=""
    else
        MODELS="Qwen/Qwen3-8B google/gemma-4-12B"
    fi
fi
if [ -n "$MODELS" ]; then
    _prep_jobs="${PREP_JOBS:-12}"
    printf '%s\n' $MODELS | xargs -P "$_prep_jobs" -I{} bash -c '
        m="$1"
        s="$(tr "[:upper:]" "[:lower:]" <<< "${m##*/}")"
        if [[ "$s" != *daughter* ]]; then
            f="data/corpus/act-chat-$s.jsonl"
            { [ -s "$f" ] && [ "$(wc -l < "$f")" -ge 8000 ]; } || \
                NEURON_LENS_MODEL="$m" python scripts/pipeline/act_corpus.py --docs chat=8000 >> "logs/inputs_$s.log" 2>&1 || \
                { echo "FAILED inputs (chat) $m: see logs/inputs_$s.log" >&2; exit 1; }
        fi
        [ -s "data/token_counts-$s.pt" ] || \
            NEURON_LENS_MODEL="$m" python scripts/pipeline/token_counts.py >> "logs/inputs_$s.log" 2>&1 || \
            { echo "FAILED inputs (counts) $m: see logs/inputs_$s.log" >&2; exit 1; }
    ' _ {}
fi

[ "${SETUP_ONLY:-0}" = 1 ] && { echo "setup done"; exit 0; }
setsid nohup bash scripts/ops/catalog_queue.sh $MODELS >> logs/catalog_queue.log 2>&1 < /dev/null &
echo "queue started: tail -f logs/catalog_queue.log"
