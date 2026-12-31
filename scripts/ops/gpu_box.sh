#!/usr/bin/env bash
# First steps on a CUDA machine, from a fresh checkout of this repo:
#
#   git clone https://github.com/stdlogits/neuron-lens && cd neuron-lens
#   DOCS=1000 bash scripts/ops/gpu_box.sh
#   DOCS=1000 MODEL=google/gemma-4-12B bash scripts/ops/gpu_box.sh   # Gemma 4 12B (gemma4_unified)
#   DOCS=1000 MODEL=Qwen/Qwen3.5-35B-A3B bash scripts/ops/gpu_box.sh
#   DOCS=1000 MODEL=EleutherAI/pythia-1.4b bash scripts/ops/gpu_box.sh            # Pythia (GPT-NeoX)
#
# Qwen3.5-35B-A3B's decoder stack (68 GB in bf16) leaves ~15 GiB of an 80 GB H100, enough for a dim batch of 128 with
# the sums on the GPU.
#
# Installs the package (no Drowse needed; uv picks the torch build that matches the CUDA
# driver), downloads the models, exports the lens corpus unless data/corpus/ came along, runs
# the estimator tests and benchmarks one document per lens. Then fit, R first, then S, on one
# GPU (about 3 hours per lens for 1,000 Qwen3-8B documents on an H100; Gemma 4 12B about 4.5):
#
#   python scripts/pipeline/fit_lenses.py --lens R --model "$MODEL" --docs "$DOCS" --detach
#
# or one lens per GPU (CUDA_VISIBLE_DEVICES=0 ... --lens R, CUDA_VISIBLE_DEVICES=1 ... --lens S),
# or a list of models with scripts/ops/fit_queue.sh, and copy data/fits/ off the box before destroying it.
set -euo pipefail
cd "$(dirname "$0")/../.."
# Disable preinstalled Vast.ai web portals, quick-tunnels, and Jupyter (leaves sshd alone).
if [ -d /opt/portal-aio ] || [ -f /etc/supervisor/conf.d/instance_portal.conf ]; then
    _priv=()
    [ "$(id -u)" -ne 0 ] && command -v sudo > /dev/null && _priv=(sudo)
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
DOCS="${DOCS:-1000}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
# weights in formats the stages don't load (Pythia's repos hold each model twice)
SKIP=(--exclude '*.bin' --exclude '*.pt' --exclude '*.pth' --exclude '*.h5' --exclude '*.msgpack' --exclude '*.onnx' --exclude '*.gguf' --exclude 'original/*')
case "$MODEL" in
    Qwen/Qwen3.5*|Qwen/Qwen3.6*) QWEN35=1 ;;
    *) QWEN35=0 ;;
esac
# Large machines have up to ~200 cores; torch's CPU ops on small tensors then spend their time
# in thread spin-waits (the tests took minutes per case, and a CPU-side step stalled the GPU).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # plain HTTP to the Hub: xet's client stalled at ~100 KB/s on GPU boxes where HTTP ran at 20+ MB/s

command -v uv > /dev/null || python3 -m pip install --user --quiet uv
UV="$(command -v uv || echo "python3 -m uv")"
$UV venv --python 3.13 .venv
source .venv/bin/activate
if [ -n "${TORCH_ARGS:-}" ]; then
    read -ra _torch_idx <<< "$TORCH_ARGS"
    _torch_spec=()
elif _resolved="$(python scripts/ops/torch_target.py 2>/dev/null)"; then
    read -r _tver _tback _dcu <<< "$_resolved"
    echo "torch: resolved torch==$_tver ($_tback, driver CUDA $_dcu)"
    _torch_idx=(--index https://pypi.org/simple --default-index "https://download.pytorch.org/whl/$_tback" --index-strategy unsafe-first-match)
    _torch_spec=("torch==$_tver")
else
    _torch_idx=(--torch-backend auto)
    _torch_spec=()
fi
$UV pip install --quiet "${_torch_idx[@]}" "${_torch_spec[@]}" -e . pytest
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16); print('torch', torch.__version__, 'cuda', torch.version.cuda, (x @ x).float().norm().item() > 0)"

hf download Qwen/Qwen3-0.6B "${SKIP[@]}" > /dev/null
if [[ "$MODEL" == stdlogits/sprout-1.1-* ]]; then
    python -c "import sys; from sprout.hf import download_checkpoint, load_tokenizer; download_checkpoint(sys.argv[1]); load_tokenizer(sys.argv[1])" "$MODEL"
else
    hf download "$MODEL" "${SKIP[@]}" > /dev/null
fi
rows=$( [ -f data/corpus/dclm.jsonl ] && wc -l < data/corpus/dclm.jsonl || echo 0 )
[ "$rows" -ge "$DOCS" ] || python scripts/pipeline/lens_corpus.py --docs "$DOCS"

python -m pytest -q tests/test_transport.py tests/test_gemma4.py tests/test_qwen35.py tests/test_pythia.py tests/test_olmo.py tests/test_kernels.py
if [ "$QWEN35" = 1 ]; then
    # Each component's time, then one document per lens; scripts/checks/perf_sweep.py's
    # docstring has the rest.
    python scripts/checks/perf_sweep.py --model "$MODEL" --parts --dim-batch 128
    python scripts/checks/perf_sweep.py --model "$MODEL" --dim-batch 128
else
    python scripts/checks/fit_bench.py --device cuda --models Qwen/Qwen3-0.6B,"$MODEL" \
        --dim-batch 128,256,512 --compare-fp32
fi
