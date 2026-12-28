#!/usr/bin/env bash
# Dynamic LPT (longest-processing-time-first) multi-GPU work-stealing queue across all GPUs on a box.
# Sorts models largest-first (MoEs -> 12B/14B -> 7B/9B -> medium -> small) so big models start immediately
# and small models backfill the tail, keeping every GPU busy right to the end.
# Note: Sauers/daughter-eim1 (CPU-only custom/daughter/reads.py flow, ~1 min) and the two large dense models
# (Qwen/Qwen3-32B, Qwen/Qwen3.5-27B) are excluded from --all; pass them explicitly if needed.
#
# Usage:
#   FIT="cov R S" FRESH=1 UPLOAD=1 DROP=1 bash scripts/ops/multi_gpu_queue.sh --all
#   FIT="cov R S" FRESH=1 GPUS="0 1 2 3" bash scripts/ops/multi_gpu_queue.sh Qwen/Qwen3-8B google/gemma-4-12B ...
#
# Before launching GPU workers, ensures data/corpus/dclm.jsonl (when FIT is set) and every queued model's chat slice
# and token counts are built (preventing concurrent tokenizer cache races when DROP=1 deletes weights).
# Each worker pops one model at a time from logs/work_queue.txt under flock and runs scripts/ops/catalog_queue.sh
# with CUDA_VISIBLE_DEVICES=$gpu, NGPU=1, SKIP_GPU_FREE=1, and NO_WAIT_UPLOADS=1 (so GPUs immediately claim the next
# model while Hub uploads finish in the background). A lightweight background prefetcher keeps the next queued model's
# weights warm on disk. Resume after interruption by re-running; already-done stages and uploaded models are skipped.
set -euo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
_USER_OMP="${OMP_NUM_THREADS-}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"
mkdir -p logs logs/upload_active

QUEUE="logs/work_queue.txt"
LOCK="logs/work_queue.lock"
SKIP=(--exclude '*.bin' --exclude '*.pt' --exclude '*.pth' --exclude '*.h5' --exclude '*.msgpack' --exclude '*.onnx' --exclude '*.gguf' --exclude 'original/*')
stem() { tr '[:upper:]' '[:lower:]' <<< "${1##*/}"; }
_nv_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || true)"
VRAM_GB="${VRAM_GB:-$(( ${_nv_mib:-81920} / 1024 ))}"

if [ "${1:-}" = "--all" ]; then
    shift
    specs=()
    while IFS= read -r _line; do
        [ -n "$_line" ] && specs+=("$_line")
    done < <(VRAM_GB="$VRAM_GB" python - <<'EOF'
import json, os, torch
from pathlib import Path
from neuron_lens.models import registry
from scripts.release.facts import FAMILY_MODELS

vram_gb = int(os.environ.get("VRAM_GB", "80"))

def compute_offload(vram_gb: int, L: int, dm: int, mlp: int, vocab: int, tied: bool, work_gb: float, bpe: int = 2,
                    ple_v: int = 0, ple_d: int = 0) -> int | None:
    if vram_gb <= 0 or L <= 1:
        return None
    layer_gb = L * (3 * dm * mlp + 4 * dm * dm) * bpe / (1 << 30)
    non_layer_gb = (vocab * dm * (1 if tied else 2) + ple_v * ple_d * L) * bpe / (1 << 30)
    total_gb = layer_gb + non_layer_gb
    if layer_gb <= 0 or (total_gb + work_gb) <= vram_gb:
        return None
    avail = max(0.0, vram_gb - work_gb - non_layer_gb)
    per_layer_gb = layer_gb / L
    return max(0, min(L - 1, int(avail / per_layer_gb)))

EXCLUDED_ALL = {"Qwen/Qwen3-32B", "Qwen/Qwen3.5-27B"}
rows = []
for fam, models in FAMILY_MODELS.items():
    if fam == "daughter":
        continue
    for m in models:
        if "daughter" in m.lower() or m in EXCLUDED_ALL:
            continue
        p = Path(f"data/summary/release_{registry.stem(m)}.json")
        d = json.loads(p.read_text()) if p.exists() else {}
        vocab = 151936
        tied = False
        bpe = 2
        par_mult = 1
        t_bytes = 2
        ple_v = 0
        ple_d = 0
        ml = m.lower()
        if "layers" in d and "d_model" in d:
            L = int(d["layers"])
            dm = int(d["d_model"])
            mlp = int(d.get("mlp_neurons") or 0)
            is_moe = "a3b" in ml or "experts" in d
            if "gemma-4" in ml:
                vocab, tied = 262144, True
                if "e2b" in ml or "e4b" in ml:
                    ple_v, ple_d = 262144, 256
            elif "qwen3.5" in ml:
                vocab = 248320
            elif "pythia" in ml:
                par_mult, t_bytes = 2, 4
        else:
            cfg = registry.text_config(m)
            L = int(cfg.num_hidden_layers)
            dm = int(cfg.hidden_size)
            n_exp = int(getattr(cfg, "num_experts", 0) or 0)
            exp_w = int(getattr(cfg, "moe_intermediate_size", 0) or 0)
            sh_w = int(getattr(cfg, "shared_expert_intermediate_size", 0) or 0)
            mlp = (n_exp * exp_w + sh_w) if n_exp else int(getattr(cfg, "intermediate_size", 0) or 0)
            vocab = int(getattr(cfg, "vocab_size", 151936) or 151936)
            tied = bool(getattr(cfg, "tie_word_embeddings", False))
            hd_dt = registry.half_dtype(cfg)
            bpe = 2 if hd_dt in (torch.float16, torch.bfloat16) else 4
            par_mult = 2 if getattr(cfg, "use_parallel_residual", False) else 1
            t_bytes = 4 if hd_dt != torch.bfloat16 else 2
            ple_v = int(getattr(cfg, "vocab_size_per_layer_input", 0) or 0)
            ple_d = int(getattr(cfg, "hidden_size_per_layer_input", 0) or 0)
            is_moe = "a3b" in ml or n_exp > 0
        is_sprout = "sprout" in ml
        is_hybrid = any(x in ml for x in ("qwen3.5", "hybrid", "olmicro"))
        cost = L * (dm * dm + (3 * dm * mlp) // 4) * (2.6 if is_sprout else 1.8 if is_hybrid else 1.0)
        score = (1 if is_moe else 0, cost)
        extra = []
        work_gb = ((par_mult * 367.0 + 96.0) * t_bytes * dm * dm) / (1 << 30) + 8.0
        keep = compute_offload(vram_gb, L, dm, mlp, vocab, tied, work_gb, bpe, ple_v, ple_d)
        if keep is not None:
            extra.append(f"--offload {keep}")
        if "35b-a3b" in ml or "30b-a3b" in ml:
            extra.append("--dim-batch 128")
        spec = f"{m}:{' '.join(extra)}" if extra else m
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

UPLOAD="${UPLOAD:-0}"
# Clean stale upload markers from any previously killed run before launching workers.
for _f in logs/upload_active/*; do
    [ -e "$_f" ] || continue
    _pid="$(cat "$_f" 2>/dev/null || true)"
    if [ -z "$_pid" ] || [ "$_pid" = "pending" ] || ! kill -0 "$_pid" 2>/dev/null; then
        rm -f "$_f"
    fi
done

# Drop models already fully uploaded (when UPLOAD=1 and APPEND is unset) before queuing.
todo=()
for spec in "${specs[@]}"; do
    m="${spec%%:*}"
    s="$(stem "$m")"
    if [ "$UPLOAD" = 1 ] && [ -z "${APPEND:-}" ] && [ -e "logs/upload_all_$s.done" ] && \
       { [ -z "${FIT:-}" ] || [ -e "logs/upload_lenses_$s.done" ]; } && \
       { [ ! -e "logs/kq_basis_$s.done" ] || [ -e "logs/upload_kq_basis_$s.done" ]; }; then
        echo "$(date '+%F %T') skipping $m (already uploaded)"
        continue
    fi
    todo+=("$spec")
done
if [ "${#todo[@]}" -eq 0 ]; then
    echo "$(date '+%F %T') nothing to do (all models already uploaded)"
    exit 0
fi
specs=("${todo[@]}")

# Ensure lens corpus exists before workers start FIT.
if [ -n "${FIT:-}" ]; then
    if [ ! -s data/corpus/dclm.jsonl ] || [ "$(wc -l < data/corpus/dclm.jsonl)" -lt 1000 ]; then
        echo "$(date '+%F %T') building data/corpus/dclm.jsonl (1000 docs)"
        python scripts/pipeline/lens_corpus.py --docs 1000
    fi
fi

# Pre-build missing shared slices, chat slices, and token counts in parallel on CPU before GPU workers start
# (avoids concurrent tokenizer cache races when DROP=1 removes weights of a base/chat sibling).
if [ "${PREBUILD_INPUTS:-1}" = 1 ]; then
    build_shared() {
        local name="$1" n="$2" file="$3"
        [ -s "$file" ] && [ "$(wc -l < "$file")" -ge "$n" ] || \
            NEURON_LENS_MODEL=Qwen/Qwen3-8B python scripts/pipeline/act_corpus.py --docs "$name=$n"
    }
    build_shared dclm 40000 data/corpus/act-dclm.jsonl
    build_shared zh 8000 data/corpus/act-zh.jsonl
    build_shared code 8000 data/corpus/act-code.jsonl
    prep_jobs="${PREP_JOBS:-8}"
    echo "$(date '+%F %T') checking chat slices & token counts for ${#specs[@]} models (jobs=$prep_jobs)"
    printf '%s\n' "${specs[@]}" | cut -d: -f1 | xargs -P "$prep_jobs" -I{} bash -c '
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

if [ -n "${GPUS:-}" ]; then
    read -ra gpu_list <<< "$GPUS"
else
    ngpu="$(nvidia-smi -L | wc -l)"
    gpu_list=()
    for ((g = 0; g < ngpu; g++)); do gpu_list+=("$g"); done
fi

if [ -n "$_USER_OMP" ]; then
    export OMP_NUM_THREADS="$_USER_OMP"
else
    _nproc="$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 8)"
    _ngpu="${#gpu_list[@]}"
    _omp=$(( _nproc / (_ngpu > 0 ? _ngpu : 1) ))
    [ "$_omp" -lt 1 ] && _omp=1
    export OMP_NUM_THREADS="$_omp"
fi
if [ -z "${HOST_RAM_PER_GPU_GB:-}" ]; then
    _total_ram_gb="$(awk '/MemTotal:/ {printf "%d", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )))"
    _ngpu_ram="${#gpu_list[@]}"
    [ "$_ngpu_ram" -gt 0 ] || _ngpu_ram=1
    HOST_RAM_PER_GPU_GB=$(( _total_ram_gb / _ngpu_ram ))
fi
export HOST_RAM_PER_GPU_GB
MAX_STAGING_GB="${MAX_STAGING_GB:-500}"

staging_gb() {
    local dirs=() kb=0
    [ -d data/fits ] && dirs+=(data/fits)
    [ -d data/release/upload ] && dirs+=(data/release/upload)
    if [ "${#dirs[@]}" -gt 0 ]; then
        kb="$({ du -sk "${dirs[@]}" 2>/dev/null || true; } | awk '{s+=$1} END {printf "%d", s+0}')"
    fi
    echo $(( kb / 1048576 ))
}

has_active_uploads() {
    local f pid
    for f in logs/upload_active/*; do
        [ -e "$f" ] || continue
        pid="$(cat "$f" 2>/dev/null || true)"
        if [ -z "$pid" ] || [ "$pid" = "pending" ] || kill -0 "$pid" 2>/dev/null; then
            return 0
        else
            rm -f "$f"
        fi
    done
    return 1
}

wait_disk_backpressure() {
    local gpu="$1"
    [ "${DROP:-0}" = 1 ] && [ "$MAX_STAGING_GB" -gt 0 ] || return 0
    local logged=0 cur_gb
    while true; do
        cur_gb="$(staging_gb)"
        [ "$cur_gb" -lt "$MAX_STAGING_GB" ] && break
        if ! has_active_uploads; then
            break
        fi
        if [ "$logged" = 0 ]; then
            echo "$(date '+%F %T') [GPU $gpu] disk backpressure: staging=${cur_gb}GB >= ${MAX_STAGING_GB}GB, waiting for in-flight uploads to drain..."
            logged=1
        fi
        sleep 15
    done
    if [ "$logged" = 1 ]; then
        echo "$(date '+%F %T') [GPU $gpu] disk backpressure cleared (staging=$(staging_gb)GB)"
    fi
}

printf '%s\n' "${specs[@]}" > "$QUEUE"
echo "$(date '+%F %T') queued ${#specs[@]} models across ${#gpu_list[@]} GPUs (${gpu_list[*]}, OMP_NUM_THREADS=$OMP_NUM_THREADS, HOST_RAM_PER_GPU_GB=$HOST_RAM_PER_GPU_GB): head=${specs[0]}"

# Background weight prefetcher: keeps the next queued model's weights warm while GPUs are busy.
prefetch_loop() {
    local last=""
    while true; do
        local nxt=""
        exec 7> "$LOCK"
        flock 7
        if [ -s "$QUEUE" ]; then
            IFS= read -r nxt < "$QUEUE" || true
        fi
        flock -u 7
        exec 7>&-
        [ -n "$nxt" ] || break
        local m="${nxt%%:*}"
        if [ "$m" != "$last" ]; then
            last="$m"
            if [[ "$m" == stdlogits/sprout-1.1-* ]]; then
                python -c "import sys; from sprout.hf import download_checkpoint, load_tokenizer; download_checkpoint(sys.argv[1]); load_tokenizer(sys.argv[1])" "$m" > /dev/null 2>&1 || true
            else
                hf download "$m" "${SKIP[@]}" > /dev/null 2>&1 || true
            fi
        else
            sleep 5
        fi
    done
}
prefetch_loop &
prefetch_pid=$!

worker() {
    local gpu="$1" w_fail=0
    while true; do
        wait_disk_backpressure "$gpu"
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
        local default_tw=$(( OMP_NUM_THREADS < 16 ? OMP_NUM_THREADS : 16 ))
        [ "$default_tw" -lt 1 ] && default_tw=1
        if ! CUDA_VISIBLE_DEVICES="$gpu" NGPU=1 SKIP_GPU_FREE=1 NO_WAIT_UPLOADS=1 \
            TABLE_WORKERS="${TABLE_WORKERS:-$default_tw}" FIRINGS_SAVE_MINUTES="${FIRINGS_SAVE_MINUTES:-0}" \
            bash scripts/ops/catalog_queue.sh "$spec" >> "logs/worker_gpu${gpu}.log" 2>&1; then
            echo "$(date '+%F %T') [GPU $gpu] FAILED $spec (see logs/worker_gpu${gpu}.log)"
            w_fail=1
        fi
    done
    echo "$(date '+%F %T') [GPU $gpu] finished"
    return $w_fail
}

pids=()
for g in "${gpu_list[@]}"; do
    worker "$g" &
    pids+=($!)
done
failed=0
for p in "${pids[@]}"; do
    wait "$p" || failed=1
done
kill "$prefetch_pid" 2>/dev/null || true
wait "$prefetch_pid" 2>/dev/null || true

# Drain any background Hub uploads launched with NO_WAIT_UPLOADS=1.
echo "$(date '+%F %T') waiting for background uploads to finish..."
while true; do
    active=0
    for f in logs/upload_active/*; do
        [ -e "$f" ] || continue
        pid="$(cat "$f" 2>/dev/null || true)"
        if [ -z "$pid" ] || [ "$pid" = "pending" ] || kill -0 "$pid" 2>/dev/null; then
            active=1
        else
            rm -f "$f"
        fi
    done
    [ "$active" = 0 ] && break
    sleep 5
done
# Verify every queued model's background uploads succeeded (otherwise fail non-zero so the box isn't torn down).
if [ "$UPLOAD" = 1 ] && [ -z "${APPEND:-}" ]; then
    for spec in "${specs[@]}"; do
        m="${spec%%:*}"
        s="$(stem "$m")"
        if [ ! -e "logs/upload_all_$s.done" ]; then
            echo "$(date '+%F %T') FAILED upload_all_$s (see logs/upload_all_$s.log)"
            failed=1
        fi
        if [ -n "${FIT:-}" ] && [ ! -e "logs/upload_lenses_$s.done" ]; then
            echo "$(date '+%F %T') FAILED upload_lenses_$s (see logs/upload_lenses_$s.log)"
            failed=1
        fi
        if [ -e "logs/kq_basis_$s.done" ] && [ ! -e "logs/upload_kq_basis_$s.done" ]; then
            echo "$(date '+%F %T') FAILED upload_kq_basis_$s (see logs/upload_kq_basis_$s.log)"
            failed=1
        fi
    done
fi
echo "$(date '+%F %T') ALL WORKERS AND UPLOADS DONE$([ $failed = 0 ] || echo ', with failures')"
exit $failed
