#!/usr/bin/env bash
# Dynamic LPT (longest-processing-time-first) multi-GPU work-stealing queue across all GPUs on a box.
# Sorts models largest-first (MoEs -> 12B/14B -> 7B/9B -> medium -> small) so big models start immediately
# and small models backfill the tail, keeping every GPU busy right to the end.
#
# Usage:
#   FIT="cov R S" FRESH=1 UPLOAD=1 DROP=1 bash scripts/ops/multi_gpu_queue.sh --all
#   FIT="cov R S" FRESH=1 GPUS="0 1 2 3" bash scripts/ops/multi_gpu_queue.sh Qwen/Qwen3-8B google/gemma-4-12B ...
#
# Each worker pops one model at a time from logs/work_queue.txt under flock and runs scripts/ops/catalog_queue.sh
# with CUDA_VISIBLE_DEVICES=$gpu, NGPU=1, and SKIP_GPU_FREE=1. Resume after interruption by re-running; already-done
# stages are skipped via logs/*.done.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
mkdir -p logs

QUEUE="logs/work_queue.txt"
LOCK="logs/work_queue.lock"

if [ "${1:-}" = "--all" ]; then
    shift
    specs=()
    while IFS= read -r _line; do
        [ -n "$_line" ] && specs+=("$_line")
    done < <(python - <<'EOF'
import glob, json
rows = []
for p in sorted(glob.glob("data/summary/release_*.json")):
    d = json.load(open(p))
    m = d["model"]
    # Estimate relative cost: layers * (d_model^2) * MoE factor
    L = int(d.get("layers") or 12)
    dm = int(d.get("d_model") or 2048)
    mlp = int(d.get("mlp_neurons") or 0)
    is_moe = "a3b" in m.lower() or "experts" in d
    score = (1 if is_moe else 0, L * (dm ** 2) + mlp * 10)
    spec = f"{m}:--dim-batch 128" if "35b-a3b" in m.lower() else m
    rows.append((score, spec))
for _, spec in sorted(rows, key=lambda x: x[0], reverse=True):
    print(spec)
EOF
)
elif [ $# -gt 0 ]; then
    specs=("$@")
else
    echo "usage: $0 --all | <model[:fit_flags]> ..." >&2
    exit 1
fi

if [ -n "${GPUS:-}" ]; then
    read -ra gpu_list <<< "$GPUS"
else
    ngpu="$(nvidia-smi -L | wc -l)"
    gpu_list=()
    for ((g = 0; g < ngpu; g++)); do gpu_list+=("$g"); done
fi

printf '%s\n' "${specs[@]}" > "$QUEUE"
echo "$(date '+%F %T') queued ${#specs[@]} models across ${#gpu_list[@]} GPUs (${gpu_list[*]}): head=${specs[0]}"

worker() {
    local gpu="$1"
    while true; do
        local spec=""
        exec 8> "$LOCK"
        flock 8
        if [ -s "$QUEUE" ]; then
            IFS= read -r spec < "$QUEUE" || true
            tail -n +2 "$QUEUE" > "${QUEUE}.tmp" && mv "${QUEUE}.tmp" "$QUEUE"
        fi
        flock -u 8
        exec 8>&-
        [ -n "$spec" ] || break
        echo "$(date '+%F %T') [GPU $gpu] claimed $spec"
        CUDA_VISIBLE_DEVICES="$gpu" NGPU=1 SKIP_GPU_FREE=1 \
            bash scripts/ops/catalog_queue.sh "$spec" >> "logs/worker_gpu${gpu}.log" 2>&1 || \
            echo "$(date '+%F %T') [GPU $gpu] FAILED $spec (see logs/worker_gpu${gpu}.log)"
    done
    echo "$(date '+%F %T') [GPU $gpu] finished"
}

pids=()
for g in "${gpu_list[@]}"; do
    worker "$g" &
    pids+=($!)
done
for p in "${pids[@]}"; do
    wait "$p"
done
echo "$(date '+%F %T') ALL WORKERS DONE"
