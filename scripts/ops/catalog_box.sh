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
$UV pip install --quiet ${TORCH_ARGS:---torch-backend auto} -e '.[media]' ninja setuptools wheel
# The fla extra: HF's forward passes through Gated DeltaNet (Qwen3.5's catalog stages) take flash-linear-attention's
# kernels and causal-conv1d's convolution when they are installed, torch's slower paths otherwise (the fits run
# neuron_lens/estimator/kernels/cuda.py either way). causal-conv1d compiles against the torch above, so it builds unisolated, with nvcc.
# Prefer a9lim/flash-linear-attention (patches) when git credentials reach it, else fall back to upstream PyPI.
FLA_REF="${FLA_REF:-patches}"
FLA_PKG=""
for _url in ${FLA_REPO:+"$FLA_REPO"} \
    "https://github.com/a9lim/flash-linear-attention.git" \
    "ssh://git@github.com/a9lim/flash-linear-attention.git"; do
    if GIT_TERMINAL_PROMPT=0 GIT_SSH_COMMAND="${GIT_SSH_COMMAND:-ssh -o BatchMode=yes}" \
        git ls-remote --exit-code "$_url" "refs/heads/$FLA_REF" > /dev/null 2>&1; then
        FLA_PKG="git+${_url}@${FLA_REF}"
        break
    fi
done
if [ -n "$FLA_PKG" ]; then
    echo "fla: installing $FLA_PKG"
    $UV pip install --quiet --no-build-isolation-package causal-conv1d "$FLA_PKG" "causal-conv1d>=1.5.0"
else
    echo "fla: fork unreachable, installing upstream"
    $UV pip install --quiet --no-build-isolation-package causal-conv1d -e '.[media,fla]'
fi
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_properties(0).total_memory >> 30, 'GiB')"
hf auth whoami > /dev/null || { echo "log in first (hf auth login, or export HF_TOKEN): Gemma 4 is gated"; exit 1; }

MODELS="${MODELS:-Qwen/Qwen3-8B google/gemma-4-12B}"
mkdir -p logs
# Lens fitting corpus (1000 DCLM docs, stratified 128/256/384): required whenever FIT is set.
[ -s data/corpus/dclm.jsonl ] && [ "$(wc -l < data/corpus/dclm.jsonl)" -ge 1000 ] || \
    python scripts/pipeline/lens_corpus.py --docs 1000
build() {  # a slice's file, unless it is already complete
    local model="$1" name="$2" n="$3" file="$4"
    [ -s "$file" ] && [ "$(wc -l < "$file")" -ge "$n" ] || NEURON_LENS_MODEL="$model" python scripts/pipeline/act_corpus.py --docs "$name=$n"
}
build Qwen/Qwen3-8B dclm 40000 data/corpus/act-dclm.jsonl  # the shared slices (the model renders only the chat slice)
build Qwen/Qwen3-8B zh 8000 data/corpus/act-zh.jsonl
build Qwen/Qwen3-8B code 8000 data/corpus/act-code.jsonl
for model in $MODELS; do
    stem="$(tr '[:upper:]' '[:lower:]' <<< "${model##*/}")"
    build "$model" chat 8000 "data/corpus/act-chat-$stem.jsonl"
    [ -s "data/token_counts-$stem.pt" ] || NEURON_LENS_MODEL="$model" python scripts/pipeline/token_counts.py
done

[ "${SETUP_ONLY:-0}" = 1 ] && { echo "setup done"; exit 0; }
setsid nohup bash scripts/ops/catalog_queue.sh $MODELS >> logs/catalog_queue.log 2>&1 < /dev/null &
echo "queue started: tail -f logs/catalog_queue.log"
