#!/usr/bin/env bash
# First steps on a CUDA machine, from a fresh checkout of this repo:
#
#   git clone https://github.com/stdlogits/neuron-lens && cd neuron-lens
#   DOCS=1000 bash scripts/gpu_box.sh
#   DOCS=1000 MODEL=google/gemma-4-12B bash scripts/gpu_box.sh   # Gemma 4 12B (gemma4_unified)
#   DOCS=1000 MODEL=Qwen/Qwen3.5-35B-A3B SEQ_LEN=512 bash scripts/gpu_box.sh
#   DOCS=1000 MODEL=EleutherAI/pythia-1.4b bash scripts/gpu_box.sh            # Pythia (GPT-NeoX)
#
# Qwen3.5 fits documents of exactly SEQ_LEN tokens (--full-length), so its DeltaNet memories
# fill: about 63% of DCLM rows reach 512 of its tokens and 33% reach 1,024, so the corpus is
# exported to CORPUS_ROWS rows (default 4,000 for Qwen3.5; the first 1,000 stay the same, so
# other models' fits are unchanged). Its decoder stack (68 GB in bf16) leaves ~15 GiB of an 80 GB H100,
# enough for a dim batch of 32 with the sums on the GPU (~19 s per document and lens on an H100).
#
# Installs the package (no Drowse needed; uv picks the torch build that matches the CUDA
# driver), downloads the models, exports the lens corpus unless data/corpus/ came along, runs
# the estimator tests and benchmarks one document per lens. Then fit, R first, then S, on one
# GPU (about 3 hours per lens for 1,000 Qwen3-8B documents on an H100; Gemma 4 12B about 4.5):
#
#   python scripts/02_fit.py --lens R --model "$MODEL" --docs "$DOCS" --detach
#
# or one lens per GPU (CUDA_VISIBLE_DEVICES=0 ... --lens R, CUDA_VISIBLE_DEVICES=1 ... --lens S),
# or a list of models with scripts/fit_queue.sh, and copy data/fits/ off the box before destroying it.
set -euo pipefail
cd "$(dirname "$0")/.."
DOCS="${DOCS:-1000}"
MODEL="${MODEL:-Qwen/Qwen3-8B}"
# weights in formats the stages don't load (Pythia's repos hold each model twice)
SKIP=(--exclude '*.bin' --exclude '*.pt' --exclude '*.pth' --exclude '*.h5' --exclude '*.msgpack' --exclude '*.onnx' --exclude '*.gguf' --exclude 'original/*')
SEQ_LEN="${SEQ_LEN:-128}"
case "$MODEL" in
    Qwen/Qwen3.5*|Qwen/Qwen3.6*) QWEN35=1; CORPUS_ROWS="${CORPUS_ROWS:-4000}" ;;
    *) QWEN35=0; CORPUS_ROWS="${CORPUS_ROWS:-$DOCS}" ;;
esac
# Large machines have up to ~200 cores; torch's CPU ops on small tensors then spend their time
# in thread spin-waits (the tests took minutes per case, and a CPU-side step stalled the GPU).
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # plain HTTP to the Hub: xet's client stalled at ~100 KB/s on GPU boxes where HTTP ran at 20+ MB/s

command -v uv > /dev/null || python3 -m pip install --user --quiet uv
UV="$(command -v uv || echo "python3 -m uv")"
$UV venv --python 3.13 .venv
source .venv/bin/activate
$UV pip install --quiet --torch-backend auto -e . pytest
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; x = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16); print('torch', torch.__version__, 'cuda', torch.version.cuda, (x @ x).float().norm().item() > 0)"

hf download Qwen/Qwen3-0.6B "${SKIP[@]}" > /dev/null
hf download "$MODEL" "${SKIP[@]}" > /dev/null
rows=$( [ -f data/corpus/dclm.jsonl ] && wc -l < data/corpus/dclm.jsonl || echo 0 )
[ "$rows" -ge "$CORPUS_ROWS" ] || python scripts/01_lens_corpus.py --docs "$CORPUS_ROWS"

python -m pytest -q tests/test_transport.py tests/test_gemma4.py tests/test_qwen35.py tests/test_pythia.py tests/test_olmo.py tests/test_kernels.py
if [ "$QWEN35" = 1 ]; then
    # Each component's time, then one document per lens; scripts/checks/perf_sweep.py's
    # docstring has the rest.
    python scripts/checks/perf_sweep.py --model "$MODEL" --seq-len "$SEQ_LEN" --parts --dim-batch 32
    python scripts/checks/perf_sweep.py --model "$MODEL" --seq-len "$SEQ_LEN" --dim-batch 32
else
    python scripts/checks/fit_bench.py --device cuda --models Qwen/Qwen3-0.6B,"$MODEL" \
        --dim-batch 128,256,512 --compare-fp32
fi
