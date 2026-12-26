#!/usr/bin/env bash
# The text lenses of a list of models on a machine with one or two GPUs, at the lenses of record's settings (DOCS
# documents of data/corpus/dclm.jsonl, stratified across 128/256/384 tokens): per model the scale, then the R-lens, on GPU 0, and the S-lens
# on GPU 1 (with one GPU, NGPU=1 or one found, all three in turn on GPU 0). Each model downloads when its turn comes and, past DROP_GB of weights, is deleted from the cache after its
# fits (the catalog stages download it again). Fits save every 10 minutes and resume when rerun; a finished one leaves
# logs/fit_<lens>_<model>.done and is skipped. A failed fit is logged, keeps its model, and the queue moves on.
# UPLOAD=1 sends each model's fitted lenses to its 3.0 home on the Hub as soon as its fits are done (12_release.py --lenses,
# its homes), one upload at a time in the background. Under catalog_queue.sh, which uploads a model's lenses itself after
# its fits, leave it off.
# The next model downloads while the current one fits. Progress in logs/fit_queue.log, each fit's output in logs/fit_<lens>_<model>.log. After scripts/gpu_box.sh:
#
#   UPLOAD=1 setsid nohup bash scripts/fit_queue.sh Qwen/Qwen3-0.6B Qwen/Qwen3-0.6B-Base ... > logs/fit_queue.log 2>&1 &
#
# A model may carry flags for its R and S fits after a colon, as one argument: "Qwen/Qwen3-32B:--offload 20". A training
# checkpoint is the model at a revision, "EleutherAI/pythia-1.4b@step1000": all three fits take it, and its stem
# (pythia-1.4b-step1000) names its fits and logs. Checkpoints are not uploaded (the release has no place for them yet).
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # plain HTTP to the Hub: xet's client stalled at ~100 KB/s on GPU boxes where HTTP ran at 20+ MB/s
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # large models fill the GPU
DOCS="${DOCS:-512}"
LENSES="${LENSES:-scale R S}"  # which fits to run (a model whose other lenses are released: LENSES=R)
DROP_GB="${DROP_GB:-10}"
NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
UPLOAD="${UPLOAD:-0}"
# weights in formats the stages don't load (Pythia's repos hold each model twice)
SKIP=(--exclude '*.bin' --exclude '*.pt' --exclude '*.pth' --exclude '*.h5' --exclude '*.msgpack' --exclude '*.onnx' --exclude '*.gguf' --exclude 'original/*')
mkdir -p logs
fit() {  # fit <gpu> <lens> <model> <stem> [02_fit.py flags]
    local gpu="$1" lens="$2" model="$3" name="fit_${2,,}_$4"; shift 4
    [[ " $LENSES " == *" $lens "* ]] || return 0
    [ -e "logs/$name.done" ] && return 0
    echo "$(date '+%F %T') start $name"
    if CUDA_VISIBLE_DEVICES="$gpu" python scripts/02_fit.py --lens "$lens" --model "$model" --docs "$DOCS" \
            --device cuda "$@" >> "logs/$name.log" 2>&1; then
        touch "logs/$name.done"
        echo "$(date '+%F %T') done $name"
    else
        echo "$(date '+%F %T') FAILED $name: see logs/$name.log"
        return 1
    fi
}
upload() {  # upload <model> <stem>: in the background, after any upload still running
    [ "$UPLOAD" = 1 ] && [ ! -e "logs/upload_$2.done" ] || return 0
    (
        flock 9
        echo "$(date '+%F %T') start upload_$2"
        if NEURON_LENS_MODEL="$1" python scripts/12_release.py --lenses "$(tr 'A-Z ' 'a-z,' <<< "$LENSES")" \
                >> "logs/upload_$2.log" 2>&1; then
            touch "logs/upload_$2.done"
            echo "$(date '+%F %T') done upload_$2"
        else
            echo "$(date '+%F %T') FAILED upload_$2: see logs/upload_$2.log"
        fi
    ) 9> logs/upload.lock &
}
fetch() {  # fetch <spec>: the model's weights at its revision
    local head="${1%%:*}" model rev=main
    model="${head%%@*}"
    [ "$head" != "$model" ] && rev="${head#*@}"
    hf download "$model" --revision "$rev" "${SKIP[@]}" > /dev/null
}
failed=0
fetch_pid=
specs=("$@")
for i in "${!specs[@]}"; do
    spec="${specs[$i]}"
    head="${spec%%:*}"
    flags=()
    [ "$spec" != "$head" ] && read -ra flags <<< "${spec#*:}"
    model="${head%%@*}"
    rev=main
    [ "$head" != "$model" ] && rev="${head#*@}"
    stem="$(tr '[:upper:]' '[:lower:]' <<< "${model##*/}")"
    [ "$rev" != main ] && stem="$stem-$rev"
    echo "$(date '+%F %T') model $model at $rev ${flags[*]}"
    todo=0
    for lens in $LENSES; do [ -e "logs/fit_${lens,,}_$stem.done" ] || todo=1; done
    if [ $todo = 0 ]; then
        [ "$rev" = main ] && upload "$model" "$stem"
        continue
    fi
    if [ -n "$fetch_pid" ]; then
        wait "$fetch_pid" || true
        fetch_pid=
    fi
    if ! fetch "$spec"; then
        echo "$(date '+%F %T') FAILED download $model at $rev"
        failed=1
        continue
    fi
    # the next model downloads while this one fits (a slow link would otherwise leave the GPU idle)
    if [ $((i + 1)) -lt ${#specs[@]} ]; then
        fetch "${specs[$((i + 1))]}" > /dev/null 2>&1 &
        fetch_pid=$!
    fi
    if [ "$NGPU" -ge 2 ]; then
        { fit 0 scale "$model" "$stem" --revision "$rev" && fit 0 R "$model" "$stem" --revision "$rev" "${flags[@]}"; } &
        r=$!
        fit 1 S "$model" "$stem" --revision "$rev" "${flags[@]}" &
        s=$!
        wait $r; ok_r=$?
        wait $s; ok_s=$?
    else
        fit 0 scale "$model" "$stem" --revision "$rev" && fit 0 R "$model" "$stem" --revision "$rev" "${flags[@]}"
        ok_r=$?
        fit 0 S "$model" "$stem" --revision "$rev" "${flags[@]}"
        ok_s=$?
    fi
    if [ $ok_r != 0 ] || [ $ok_s != 0 ]; then
        failed=1
        continue
    fi
    [ "$rev" = main ] && upload "$model" "$stem"
    gb=$(python - "$model" <<'EOF'
import sys
from huggingface_hub import scan_cache_dir
print(sum(r.size_on_disk for r in scan_cache_dir().repos if r.repo_type == "model" and r.repo_id == sys.argv[1]) >> 30)
EOF
)
    next_model=
    if [ $((i + 1)) -lt ${#specs[@]} ]; then
        next_head="${specs[$((i + 1))]%%:*}"
        next_model="${next_head%%@*}"
    fi
    if [ "$model" != "$next_model" ] && [ "$gb" -gt "$DROP_GB" ] && hf cache rm -y "model/$model" > /dev/null; then
        echo "$(date '+%F %T') dropped $model from the cache"
    fi
done
wait  # the uploads
echo "$(date '+%F %T') QUEUE DONE$([ $failed = 0 ] || echo ', with failures')"
exit $failed
