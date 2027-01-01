#!/usr/bin/env bash
# The text lenses of a list of models on a machine with one or two GPUs, at the lenses of record's settings (DOCS
# documents of data/corpus/dclm.jsonl, stratified across 128/256/384 tokens): per model the scale, then the R-lens, on GPU 0, and the S-lens
# on GPU 1 (with one GPU, NGPU=1 or one found, all three in turn on GPU 0). Each model downloads when its turn comes and, past DROP_GB of weights, is deleted from the cache after its
# fits (the catalog stages download it again). Fits save every 10 minutes and resume when rerun; a finished one leaves
# logs/fit_<lens>_<model>.done and is skipped. A failed fit is logged, keeps its model, and the queue moves on.
# UPLOAD=1 sends each model's fitted lenses to its 4.0 home on the Hub as soon as its fits are done (publish.py --lenses,
# its homes), one upload at a time in the background. Under catalog_queue.sh, which uploads a model's lenses itself after
# its fits, leave it off.
# The next model downloads while the current one fits. Progress in logs/fit_queue.log, each fit's output in logs/fit_<lens>_<model>.log. After scripts/ops/gpu_box.sh:
#
#   UPLOAD=1 setsid nohup bash scripts/ops/fit_queue.sh Qwen/Qwen3-0.6B Qwen/Qwen3-0.6B-Base ... > logs/fit_queue.log 2>&1 &
#
# A model may carry flags for its R and S fits after a colon, as one argument: "Qwen/Qwen3-32B:--offload 20". A training
# checkpoint is the model at a revision, "EleutherAI/pythia-1.4b@step1000": all three fits take it, and its stem
# (pythia-1.4b-step1000) names its fits and logs. Checkpoints are not uploaded (the release has no place for them yet).
set -uo pipefail
cd "$(dirname "$0")/../.."
if [ -d .venv ]; then
    source .venv/bin/activate
elif [ -z "${VIRTUAL_ENV:-}" ] && [ -d "$HOME/.venv" ]; then
    source "$HOME/.venv/bin/activate"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTHONUNBUFFERED=1 HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # plain HTTP to the Hub: xet's client stalled at ~100 KB/s on GPU boxes where HTTP ran at 20+ MB/s
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # large models fill the GPU
DOCS="${DOCS:-512}"
LENSES="${LENSES:-cov R S}"  # which fits to run (a model whose other lenses are released: LENSES=R)
DROP_GB="${DROP_GB:-10}"
FIT_SAVE_MINUTES="${FIT_SAVE_MINUTES:-30}"
_nv_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | tr -dc '0-9' || true)"
VRAM_GB="${VRAM_GB:-$(( ${_nv_mib:-81920} / 1024 ))}"
if [ -z "${HOST_RAM_PER_GPU_GB:-}" ]; then
    _total_ram_gb="$(awk '/MemTotal:/ {printf "%d", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )))"
    _box_gpus="$(nvidia-smi -L 2>/dev/null | wc -l | tr -dc '0-9')"
    [ -n "$_box_gpus" ] && [ "$_box_gpus" -gt 0 ] || _box_gpus=1
    HOST_RAM_PER_GPU_GB=$(( _total_ram_gb / _box_gpus ))
fi
_GPU_DEVS=()
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then
    IFS=',' read -ra _GPU_DEVS <<< "$CUDA_VISIBLE_DEVICES"
    NGPU="${NGPU:-${#_GPU_DEVS[@]}}"
else
    NGPU="${NGPU:-$(nvidia-smi -L | wc -l)}"
fi
UPLOAD="${UPLOAD:-0}"
# Auto-enable stochastic-rounded FP8 on Hopper+ (CC >= 8.9) for bf16 models (override with DTYPE=auto|bf16|fp8).
DTYPE="${DTYPE:-auto}"
HAS_FP8="$(python -c 'import torch; print(int(torch.cuda.is_available() and torch.cuda.get_device_capability(0) >= (8, 9)))' 2>/dev/null || echo 0)"
# weights in formats the stages don't load (Pythia's repos hold each model twice)
SKIP=(--exclude '*.bin' --exclude '*.pt' --exclude '*.pth' --exclude '*.h5' --exclude '*.msgpack' --exclude '*.onnx' --exclude '*.gguf' --exclude 'original/*')
mkdir -p logs
model_dtype_flag() {  # prints "--dtype fp8" for bf16 models on CC>=8.9 when DTYPE=auto (or explicit DTYPE)
    local model="$1" rev="$2"
    if [ "$DTYPE" != "auto" ]; then
        echo "--dtype $DTYPE"
        return
    fi
    if [ "$HAS_FP8" = 1 ]; then
        local is_bf16
        is_bf16="$(python - "$model" "$rev" <<'EOF'
import sys, torch
from transformers import AutoConfig
from neuron_lens.models import registry
m, rev = sys.argv[1], sys.argv[2]
tc = registry.text_config(m) if rev == "main" else AutoConfig.from_pretrained(m, revision=rev).get_text_config()
print(int(registry.half_dtype(tc) == torch.bfloat16))
EOF
)"
        [ "$is_bf16" = 1 ] && echo "--dtype fp8"
    fi
}
model_shape() {  # model_shape <model> <rev> [vram_gb]: prints "<L> <d> <est_fit_ram_gb>"
    python - "$1" "$2" "${3:-0}" <<'EOF'
import sys, torch
from transformers import AutoConfig
from neuron_lens.models import registry
m, rev, vram_gb = sys.argv[1], sys.argv[2], int(sys.argv[3] or 0)
tc = registry.text_config(m) if rev == "main" else AutoConfig.from_pretrained(m, revision=rev).get_text_config()
L = int(tc.num_hidden_layers)
d = int(tc.hidden_size)
n_exp = int(getattr(tc, "num_experts", 0) or 0)
exp_w = int(getattr(tc, "moe_intermediate_size", 0) or 0)
sh_w = int(getattr(tc, "shared_expert_intermediate_size", 0) or 0)
mlp = (n_exp * exp_w + sh_w) if n_exp else int(getattr(tc, "intermediate_size", 0) or 0)
vocab = int(getattr(tc, "vocab_size", 0) or 0)
tied = bool(getattr(tc, "tie_word_embeddings", False))
hd_dt = registry.half_dtype(tc)
bpe = 2 if hd_dt in (torch.float16, torch.bfloat16) else 4
rbs = int(getattr(tc, "routing_block_size", 0) or 0)
is_bar = bool(rbs)
par_mult = ((L + rbs - 1) // rbs + 3) if is_bar else (2 if getattr(tc, "use_parallel_residual", False) else 1)
t_bytes = 2 if hd_dt in (torch.bfloat16, torch.float16) else 4
ple_v = int(getattr(tc, "vocab_size_per_layer_input", 0) or 0)
ple_d = int(getattr(tc, "hidden_size_per_layer_input", 0) or 0)
mlp_mult = 2 if getattr(tc, "model_type", "") in ("gpt_neox", "daughter") else 3
layer_gb = L * (mlp_mult * d * mlp + 4 * d * d) * bpe / (1 << 30)
non_layer_gb = (vocab * d * (1 if tied else 2) + ple_v * ple_d * L) * bpe / (1 << 30)
w_gb = layer_gb + non_layer_gb
sweep_gb = (par_mult * 367.0 * t_bytes * d * d) / (1 << 30)
work_gb = ((par_mult * 367.0 + 96.0) * t_bytes * d * d) / (1 << 30) + 8.0
if vram_gb > 0 and L > 1 and layer_gb > 0 and (w_gb + work_gb) > vram_gb:
    avail = max(0.0, vram_gb - work_gb - non_layer_gb)
    keep = max(0, min(L - 1, int(avail / (layer_gb / L))))
    gpu_w = layer_gb * keep / L + non_layer_gb
    offload_gb = layer_gb * (L - keep) / L
else:
    gpu_w = w_gb if vram_gb > 0 else 0.0
    offload_gb = 0.0 if vram_gb > 0 else w_gb
budget = max(0.0, 0.72 * vram_gb - gpu_w - work_gb - sweep_gb) if vram_gb > 0 else 0.0
r_targets = 4 if is_bar else 2
r_layers = L if is_bar else max(1, L - 1)
accs = [
    8 * r_targets * r_layers * d * d / (1 << 30),
    16 * L * d * d / (1 << 30),
    16 * r_targets * r_layers * d * d / (1 << 30),
    32 * L * d * d / (1 << 30),
]
cpu_acc = gpu_max = 0.0
for a in accs:
    if a <= budget:
        budget -= a
        gpu_max = max(gpu_max, a)
    else:
        cpu_acc += a
est_ram_gb = int(round(6.0 + offload_gb + cpu_acc + gpu_max))
print(L, d, est_ram_gb)
EOF
}
compute_offload() {  # compute_offload <model> <rev> <vram_gb> [work_gb]: prints keep-layers count when offloading is needed, else empty
    local model="$1" rev="$2" vram_gb="$3" work_gb="${4:-}"
    [ "$vram_gb" -gt 0 ] || return 0
    python - "$model" "$rev" "$vram_gb" "$work_gb" <<'EOF'
import sys, torch
from transformers import AutoConfig
from neuron_lens.models import registry
m, rev = sys.argv[1], sys.argv[2]
tc = registry.text_config(m) if rev == "main" else AutoConfig.from_pretrained(m, revision=rev).get_text_config()
vram_gb = int(sys.argv[3])
L = int(tc.num_hidden_layers)
d = int(tc.hidden_size)
hd_dt = registry.half_dtype(tc)
bpe = 2 if hd_dt in (torch.float16, torch.bfloat16) else 4
rbs = int(getattr(tc, "routing_block_size", 0) or 0)
par_mult = ((L + rbs - 1) // rbs + 3) if rbs else (2 if getattr(tc, "use_parallel_residual", False) else 1)
t_bytes = 2 if hd_dt in (torch.bfloat16, torch.float16) else 4
work_gb = float(sys.argv[4]) if sys.argv[4] else (((par_mult * 367.0 + 96.0) * t_bytes * d * d) / (1 << 30) + 8.0)
n_exp = int(getattr(tc, "num_experts", 0) or 0)
exp_w = int(getattr(tc, "moe_intermediate_size", 0) or 0)
sh_w = int(getattr(tc, "shared_expert_intermediate_size", 0) or 0)
mlp = (n_exp * exp_w + sh_w) if n_exp else int(getattr(tc, "intermediate_size", 0) or 0)
vocab = int(getattr(tc, "vocab_size", 0) or 0)
tied = bool(getattr(tc, "tie_word_embeddings", False))
ple_v = int(getattr(tc, "vocab_size_per_layer_input", 0) or 0)
ple_d = int(getattr(tc, "hidden_size_per_layer_input", 0) or 0)
mlp_mult = 2 if getattr(tc, "model_type", "") in ("gpt_neox", "daughter") else 3
layer_gb = L * (mlp_mult * d * mlp + 4 * d * d) * bpe / (1 << 30)
non_layer_gb = (vocab * d * (1 if tied else 2) + ple_v * ple_d * L) * bpe / (1 << 30)
total_gb = layer_gb + non_layer_gb
if L > 1 and layer_gb > 0 and (total_gb + work_gb) > vram_gb:
    avail = max(0.0, vram_gb - work_gb - non_layer_gb)
    per_layer_gb = layer_gb / L
    keep = max(0, min(L - 1, int(avail / per_layer_gb)))
    print(keep)
EOF
}
fit() {  # fit <gpu> <lenses_csv> <model> <stem> [fit_lenses.py flags]
    local gpu="$1" spec="$2" model="$3" stem="$4"; shift 4
    local want=() l
    IFS=',' read -ra _req <<< "$spec"
    for l in "${_req[@]}"; do
        [[ " $LENSES " == *" $l "* ]] || continue
        [ -e "logs/fit_${l,,}_$stem.done" ] || want+=("$l")
    done
    [ "${#want[@]}" -gt 0 ] || return 0
    local csv tag
    csv="$(IFS=,; echo "${want[*]}")"
    tag="fit_$(tr 'A-Z,' 'a-z_' <<< "$csv")_$stem"
    echo "$(date '+%F %T') start $tag"
    local env_prefix=()
    if [ "${#_GPU_DEVS[@]}" -gt 0 ]; then
        if [ "$NGPU" -ge 2 ] && [ "$gpu" -lt "${#_GPU_DEVS[@]}" ]; then
            env_prefix=(env "CUDA_VISIBLE_DEVICES=${_GPU_DEVS[$gpu]}")
        fi
    elif [ "$NGPU" -ge 2 ] || [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
        env_prefix=(env "CUDA_VISIBLE_DEVICES=$gpu")
    fi
    if "${env_prefix[@]}" python scripts/pipeline/fit_lenses.py --lens "$csv" --model "$model" --docs "$DOCS" \
            --save-minutes "$FIT_SAVE_MINUTES" --device cuda "$@" >> "logs/$tag.log" 2>&1; then
        for l in "${want[@]}"; do touch "logs/fit_${l,,}_$stem.done"; done
        echo "$(date '+%F %T') done $tag"
    else
        echo "$(date '+%F %T') FAILED $tag: see logs/$tag.log"
        return 1
    fi
}
upload() {  # upload <model> <stem>: in the background, after any upload still running
    [ "$UPLOAD" = 1 ] && [ ! -e "logs/upload_$2.done" ] || return 0
    (
        export CUDA_VISIBLE_DEVICES=""
        flock 9
        echo "$(date '+%F %T') start upload_$2"
        if NEURON_LENS_MODEL="$1" python scripts/release/publish.py --lenses "$(tr -s ' ' <<< "$LENSES" | sed 's/^ //;s/ $//' | tr 'A-Z ' 'a-z,')" \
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
    if [[ "$model" == stdlogits/sprout-1.1-* ]]; then
        python -c "import sys; from sprout.hf import download_checkpoint, load_tokenizer; download_checkpoint(sys.argv[1]); load_tokenizer(sys.argv[1])" "$model"
    else
        hf download "$model" --revision "$rev" "${SKIP[@]}" > /dev/null
    fi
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
    read -r model_L model_d est_fit_ram_gb <<< "$(model_shape "$model" "$rev" "$VRAM_GB")"
    if [ -z "${model_L:-}" ] || [ -z "${model_d:-}" ]; then
        echo "$(date '+%F %T') FAILED config $model at $rev"
        failed=1
        continue
    fi
    if [[ " ${flags[*]} " != *" --offload "* ]]; then
        auto_offload="$(compute_offload "$model" "$rev" "$VRAM_GB")"
        if [ -n "$auto_offload" ]; then
            flags+=(--offload "$auto_offload")
            echo "$(date '+%F %T') auto-offload $model: --offload $auto_offload (vram=${VRAM_GB}GB)"
        fi
    fi
    dt_flags=()
    read -ra dt_flags <<< "$(model_dtype_flag "$model" "$rev")"
    if [ "$NGPU" -ge 2 ]; then
        fit 0 cov,R "$model" "$stem" --revision "$rev" "${dt_flags[@]}" "${flags[@]}" &
        r=$!
        fit 1 S "$model" "$stem" --revision "$rev" "${dt_flags[@]}" "${flags[@]}" &
        s=$!
        wait $r; ok_r=$?
        wait $s; ok_s=$?
    else
        split_fit="${SPLIT_FIT:-0}"
        if { [ "$model_d" -ge 5120 ] && [ "$model_L" -ge 60 ]; } || \
           { [ "$HOST_RAM_PER_GPU_GB" -gt 0 ] && [ $(( est_fit_ram_gb * 100 )) -gt $(( 55 * HOST_RAM_PER_GPU_GB )) ]; }; then
            split_fit=1
        fi
        if [ "$split_fit" = 1 ]; then
            echo "$(date '+%F %T') sequential fit $model (L=$model_L d=$model_d est_ram=${est_fit_ram_gb}GB host_ram_per_gpu=${HOST_RAM_PER_GPU_GB}GB): cov,R then S"
            fit 0 cov,R "$model" "$stem" --revision "$rev" "${dt_flags[@]}" "${flags[@]}"
            ok_r=$?
            if [ $ok_r = 0 ]; then
                fit 0 S "$model" "$stem" --revision "$rev" "${dt_flags[@]}" "${flags[@]}"
                ok_s=$?
            else
                ok_s=1
            fi
        else
            fit 0 cov,R,S "$model" "$stem" --revision "$rev" "${dt_flags[@]}" "${flags[@]}"
            ok_r=$?
            ok_s=$ok_r
        fi
    fi
    if [ $ok_r != 0 ] || [ $ok_s != 0 ]; then
        failed=1
        continue
    fi
    [ "$rev" = main ] && upload "$model" "$stem"
    if [ "$DROP_GB" -lt 10000 ]; then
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
        if [[ "$model" != stdlogits/sprout-1.1-* ]] && [ "$model" != "$next_model" ] && [ "$gb" -gt "$DROP_GB" ] && hf cache rm -y "model/$model" > /dev/null; then
            echo "$(date '+%F %T') dropped $model from the cache"
        fi
    fi
done
wait  # the uploads
echo "$(date '+%F %T') QUEUE DONE$([ $failed = 0 ] || echo ', with failures')"
exit $failed
