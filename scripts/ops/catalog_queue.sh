#!/usr/bin/env bash
# The catalog's stages for each model given (default Qwen/Qwen3-8B and google/gemma-4-12B; scripts/ops/catalog_box.sh starts
# this), model by model, on one GPU. FIT names lenses to fit first (scripts/ops/fit_queue.sh's LENSES, e.g. FIT=R for the
# R-lens of record alone; unset: none), and a model may carry fit_queue.sh's flags after a colon, as one argument
# ("Qwen/Qwen3.5-35B-A3B:--dim-batch 128"). The next model's weights and released tables download while this
# one runs.
#
# A model whose catalog is released (its home, publish.py's homes) keeps the
# tables no lens touches (acts, drivers, edges, labels, lineage; the documents and the causal sample) and fetches them; its stages are the
# ones that read the lenses: 06's heads pass (--layers 0-0: the heads' statistics 08 reads, and the head tables), 17,
# 08, the reads-at-firings check, 18 (tokens) and the steering check's score. A new model runs every stage: 06, 17, 07,
# 08, the reads-at-firings check, 18, 16, the edges check (checks/edges_in_context.py: measure, then score) and the
# steering check (checks/causal_lens.py measure, score). A gated mixer's model adds its OV neurons (06 --site ov,
# 17 --parts ov, 07's heads group, 16 --site ov), a Gated DeltaNet's its QK neurons (06 --site qk, 17 --parts qk, 07's
# heads group, 08's qk part, 16 --site qk), a sparse model its experts (06's and 07's heads groups, 17 --parts experts,
# 16 --site experts). A table missing from a release (drivers, edges, the causal sample) is made here. APPEND=qk adds
# QK neurons to a released catalog and runs nothing else: 06 --site qk, 17 --parts qk, 17 --parts ov_through (OV neurons'
# sources gain driven_qk_*, the rest of each table as released), 07 --only qk, 08 --parts qk and 16 --site qk (MLP
# neurons' and OV neurons' edges gain the k_out_qk_* and q_out_qk_* columns), with the released OV neurons' acts,
# sources and edges fetched beside the tables it keeps.
# A sparse model runs 06, 07 and 17's MLP neurons in layer groups of a quarter of its layers (17's of FIRINGS_LAYERS layers,
# if set): 17's sources hold a firing's candidate sources in host memory until its pole's last top firing is in
# (sources.Held), which at Qwen3.5-35B-A3B's size is gigabytes a layer. 17 and the edges check keep OFFLOAD (default 24)
# layers on the GPU; 17's OV neurons keep OV_OFFLOAD (default OFFLOAD) and split their sources SOURCE_BATCH
# documents at a time (default 8): Qwen3.5-35B-A3B's ran at 0.9 documents a second with 24 and 8 (before its expert
# weights upcast on the GPU), 3.6 with 24 and 16, 5.2 with 30 and 16 (73.7 of 80 GB at peak). 07 holds the whole model
# and its prefix's cache repeated over DRIVERS_BATCH tokens in each of 8 documents; a DeltaNet layer's state is the same
# size at any length (2 MiB a sequence in Qwen3.5-35B-A3B, 0.47 GB a token of the batch over its 30), so the 35B takes
# DRIVERS_BATCH=16 beside its 65 GB of weights (128 asked 60 GB more; 16 runs at 43 tokens a second, 79 of 80 GB).
# A model's chat slice and token counts are built where this machine lacks them.
#
# A failed GPU pass skips the rest of its model; after those, a failure is logged and the queue carries on. Rerun to
# resume: a finished stage leaves logs/<stage>_<model>.done and is skipped. MEDIA=1 also reruns Gemma 4's media stages
# (media/activations, media/tables), which need about 220 GB of RAM. UPLOAD=1 sends each model's files to its 3.0 home (publish.py's homes:
# its family's repos) in the background, one upload at a time: its lenses after
# its fit, each table after its stage, and at the end its whole catalog (for a family other than Qwen3, the released
# tables it fetched too). DROP=1 deletes the model's weights after its stages, and after that last upload its catalog,
# states and causal sample here. FIRINGS_SAVE_MINUTES=0 keeps 17's state in memory only, where its checkpoints (the
# lists in flight, tens of GB at a large model's size) crowd the disk. FIRINGS_BATCH (default 32) is 17's documents per batch: Gemma 4 12B takes 16 on an
# 80 GB GPU, where a batch rich in top firings outgrows it at 32. The queue's first GPU stage waits for the GPU to be free of other processes (a
# machine may be shared).
#
#   FIT=R setsid nohup bash scripts/ops/catalog_queue.sh Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B >> logs/catalog_queue.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
source .venv/bin/activate
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # plain HTTP to the Hub: xet's client stalled at ~100 KB/s on GPU boxes where HTTP ran at 20+ MB/s
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # large models fill the GPU
mkdir -p logs
run() {
    local name="$1" model="$2"; shift 2
    [ -e "logs/$name.done" ] && return 0
    echo "$(date '+%F %T') start $name"
    if NEURON_LENS_MODEL="$model" "$@" >> "logs/$name.log" 2>&1; then
        touch "logs/$name.done"
        echo "$(date '+%F %T') done $name"
    else
        echo "$(date '+%F %T') FAILED $name: see logs/$name.log"
        return 1
    fi
}
UPLOAD="${UPLOAD-}"
FRESH="${FRESH:-0}"  # FRESH=1 ignores released Hub tables so 06 (with n-grams), 07, 16, causal rerun from scratch
# weights in formats the stages don't load (Pythia's repos hold each model twice)
SKIP=(--exclude '*.bin' --exclude '*.pt' --exclude '*.pth' --exclude '*.h5' --exclude '*.msgpack' --exclude '*.onnx' --exclude '*.gguf' --exclude 'original/*')
FIT="${FIT-}"
VRAM_GB="$(python -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 2**30) if torch.cuda.is_available() else 0)' 2>/dev/null || echo 0)"
ACTS_BATCH_USER="${ACTS_BATCH-}"
DRIVERS_BATCH="${DRIVERS_BATCH:-$([ "$VRAM_GB" -ge 48 ] && echo 128 || echo 64)}"
FIRINGS_BATCH="${FIRINGS_BATCH:-32}"
up() {  # up <stage> <model> <publish.py's flags>: in the background, after any upload still running
    [ -n "$UPLOAD" ] || return 0
    local name="$1" model="$2"; shift 2
    ( flock 9; run "upload_$name" "$model" python scripts/release/publish.py "$@" ) 9> logs/upload.lock &
}
stem() { tr '[:upper:]' '[:lower:]' <<< "${1##*/}"; }
# the released catalog's tables that no lens touches, its causal sample and token counts, where this machine lacks them
fetch() {  # fetch <model>; prints "released" when the Hub holds the model's catalog (its home's)
    local m="$1" s
    s="$(stem "$1")"
    python - "$m" "$s" <<'EOF'
import os, shutil, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError
from neuron_lens.models import arch
model, s = sys.argv[1:]
keep = ("mlp_neurons/acts/", "mlp_neurons/drivers/", "mlp_neurons/edges/", "mlp_neurons/labels/", "mlp_neurons/lineage/",
        "heads/drivers.", "heads/edges.", "heads/labels.", "experts/", "causal/causal.pt", "token_counts.pt", "docs.parquet")
if os.environ.get("APPEND"):  # what an append's passes read or extend: the OV neurons' plan, sources and edges
    keep += ("ov_neurons/acts/", "ov_neurons/sources/", "ov_neurons/edges/")
for repo, rev in (arch.homes(model)[1:],):
    try:
        files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset", revision=rev) if f.startswith(f"{s}/")]
    except (RepositoryNotFoundError, RevisionNotFoundError):
        continue
    except Exception as e:
        sys.exit(f"listing {repo}: {e}")
    if any(f.startswith(f"{s}/mlp_neurons/acts/") for f in files):
        break
else:
    sys.exit(0)
def get(f):  # one at a time is bound by each file's latency (1 MB/s); eight at once fill the link
    rel = f[len(s) + 1:]
    dest = {"causal/causal.pt": Path(f"data/causal/{s}-causal.pt"), "token_counts.pt": Path(f"data/token_counts-{s}.pt")}.get(
        rel, Path(f"data/catalog/{s}") / rel)
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(hf_hub_download(repo, f, repo_type="dataset", revision=rev, local_dir="data/hub"), dest)
with ThreadPoolExecutor(8) as ex:
    list(ex.map(get, [f for f in files if f[len(s) + 1:].startswith(keep)]))
print("released")
EOF
}
inputs() {  # inputs <model>: its chat slice (act_corpus.py; a provenance record in place fixes the rows) and token
    # counts (token_counts.py), where this machine lacks them; the shared slices are built by catalog_box.sh
    local f="data/corpus/act-chat-$(stem "$1").jsonl"
    { [ -s "$f" ] && [ "$(wc -l < "$f")" -ge 8000 ]; } ||
        NEURON_LENS_MODEL="$1" python scripts/pipeline/act_corpus.py --docs chat=8000 >> "logs/inputs_$(stem "$1").log" 2>&1 || return 1
    [ -s "data/token_counts-$(stem "$1").pt" ] ||
        NEURON_LENS_MODEL="$1" python scripts/pipeline/token_counts.py >> "logs/inputs_$(stem "$1").log" 2>&1
}
props() {  # props <model>: "<sparse> <gated> <ungated_attn> <qk> <kq> <layers> <hidden>"
    python - "$1" <<'EOF'
import sys
from neuron_lens.models import anatomy, arch
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
m = sys.argv[1]
geo = arch.layout(m)
n = len(geo)
d = arch.text_config(m).hidden_size
ungated_attn = int(any(not g.gated and not g.deltanet for g in geo))
print(int(any(anatomy.layer_parts(m, l).sparse for l in range(n))), int(bool(ov_neurons.layers(m))),
      ungated_attn, int(bool(qk_neurons.layers(m))), int(bool(kq_neurons.layers(m))), n, d)
EOF
}
groups_of() {  # groups_of <layers> <size>: layer groups of <size> layers, a-b each
    local n="$1" q="$2" a out=()
    for ((a = 0; a < n; a += q)); do out+=("$a-$(( a + q - 1 < n - 1 ? a + q - 1 : n - 1 ))"); done
    echo "${out[@]}"
}
prefetch() {  # prefetch <spec>: weights and released tables, in the background
    local m="${1%%:*}"
    { hf download "$m" "${SKIP[@]}" > /dev/null 2>&1; fetch "$m" > /dev/null 2>&1; inputs "$m"; } &
}
gpu_free() {  # once, before the queue's first GPU stage: another job's GPU isn't ours to share
    [ -n "${GPU_FREE-}" ] || [ "${SKIP_GPU_FREE:-0}" = 1 ] && return 0
    local nv_args=()
    [ -n "${CUDA_VISIBLE_DEVICES:-}" ] && nv_args=(-i "${CUDA_VISIBLE_DEVICES%%,*}")
    while nvidia-smi "${nv_args[@]}" --query-compute-apps=pid --format=csv,noheader 2> /dev/null | grep -q .; do
        echo "$(date '+%F %T') waiting for the GPU"
        sleep 300
    done
    GPU_FREE=1
}

[ $# -gt 0 ] || set -- Qwen/Qwen3-8B google/gemma-4-12B
specs=("$@")
for i in "${!specs[@]}"; do
    spec="${specs[$i]}"
    m="${spec%%:*}"
    s="$(stem "$m")"
    hf download "$m" "${SKIP[@]}" > /dev/null || { echo "$(date '+%F %T') FAILED download $m"; continue; }
    if [ "$FRESH" = 1 ]; then
        released=""
    else
        released="$(fetch "$m")" || { echo "$(date '+%F %T') FAILED fetch $m"; continue; }
    fi
    inputs "$m" || { echo "$(date '+%F %T') FAILED inputs $m: see logs/inputs_$s.log"; continue; }
    [ $((i + 1)) -lt ${#specs[@]} ] && prefetch "${specs[$((i + 1))]}"
    gpu_free
    if [ -n "$FIT" ]; then
        NGPU=1 UPLOAD=0 LENSES="$FIT" DROP_GB=100000 bash scripts/ops/fit_queue.sh "$spec" >> "logs/fit_queue_$s.log" 2>&1 ||
            { echo "$(date '+%F %T') FAILED fit $m: see logs/fit_queue_$s.log"; continue; }
        up "lenses_$s" "$m" --lenses "$(tr 'A-Z ' 'a-z,' <<< "$FIT")"
    fi
    read -r sparse gated ungated_attn qk kq n d <<< "$(props "$m")"
    if [ -n "$ACTS_BATCH_USER" ]; then
        ACTS_BATCH="$ACTS_BATCH_USER"
    elif [ "$VRAM_GB" -ge 70 ] && [ "$sparse" = 0 ] && [ "$d" -le 2560 ]; then
        ACTS_BATCH=128
    elif [ "$VRAM_GB" -ge 48 ]; then
        ACTS_BATCH=64
    else
        ACTS_BATCH=32
    fi
    echo "$(date '+%F %T') model $m (acts batch $ACTS_BATCH, drivers batch $DRIVERS_BATCH)"
    has_ov=0
    { [ "$gated" = 1 ] || [ "$ungated_attn" = 1 ]; } && has_ov=1
    have() { [ "$(ls "data/catalog/$s/mlp_neurons/$1"/L*.parquet 2> /dev/null | wc -l)" -ge "$n" ]; }  # every layer's table
    groups=("0-$((n - 1))")
    [ "$sparse" = 1 ] && read -ra groups <<< "$(groups_of "$n" $(( (n + 3) / 4 )))"
    fgroups=("${groups[@]}")
    [ -n "${FIRINGS_LAYERS:-}" ] && read -ra fgroups <<< "$(groups_of "$n" "$FIRINGS_LAYERS")"
    offload=()
    [ "$sparse" = 1 ] && offload=(--offload "${OFFLOAD:-24}")
    ov_offload=()
    [ "$sparse" = 1 ] && ov_offload=(--offload "${OV_OFFLOAD:-${OFFLOAD:-24}}")
    if [ -n "${SOURCE_BATCH:-}" ]; then
        src_batch="$SOURCE_BATCH"
    elif [ "$VRAM_GB" -ge 70 ] && [ "$sparse" = 0 ] && [ "$d" -le 2048 ]; then
        src_batch=64
    elif [ "$VRAM_GB" -ge 48 ]; then
        src_batch=$([ "$sparse" = 1 ] && echo 16 || echo 32)
    else
        src_batch=8
    fi
    if [ "${APPEND-}" = qk ]; then  # QK neurons into a released catalog, and the tables that gain their columns
        { [ "$released" = released ] && [ "$qk" = 1 ]; } ||
            { echo "$(date '+%F %T') SKIPPED $m: APPEND=qk takes a released catalog with QK neurons"; continue; }
        run "acts_qk_$s" "$m" python scripts/pipeline/activations.py --site qk --batch-docs "$ACTS_BATCH" || continue
        up "acts_qk_$s" "$m" --tables acts
        run "firings_qk_$s" "$m" python scripts/pipeline/firings.py --parts qk --batch-docs "$FIRINGS_BATCH" \
            --source-batch "$src_batch" "${ov_offload[@]}" || continue
        run "firings_ov_through_$s" "$m" python scripts/pipeline/firings.py --parts ov_through \
            --batch-docs "$FIRINGS_BATCH" "${ov_offload[@]}" || continue
        up "firings_qk_$s" "$m" --tables firings,sources
        run "drivers_qk_$s" "$m" python scripts/pipeline/drivers.py --batch "$DRIVERS_BATCH" --only qk &&
            up "drivers_qk_$s" "$m" --tables drivers
        run "reads_qk_$s" "$m" python scripts/pipeline/reads.py --parts qk && up "reads_qk_$s" "$m" --tables reads
        run "edges_qk_$s" "$m" python scripts/pipeline/edges.py --site qk && up "edges_qk_$s" "$m" --tables edges
        if [ "${DROP:-0}" = 1 ] && hf cache rm -y "model/$m" > /dev/null; then
            echo "$(date '+%F %T') dropped $m from the cache"
        fi
        continue
    fi
    if [ "${APPEND-}" = kq ]; then  # K and Q neurons (and synthetic OV when ungated) into a released catalog
        { [ "$released" = released ] && { [ "$kq" = 1 ] || [ "$ungated_attn" = 1 ]; }; } ||
            { echo "$(date '+%F %T') SKIPPED $m: APPEND=kq takes a released catalog with softmax attention"; continue; }
        basis_sides=()
        [ "$kq" = 1 ] && basis_sides+=(k q)
        [ "$ungated_attn" = 1 ] && basis_sides+=(ov)
        sides_csv="$(IFS=,; echo "${basis_sides[*]}")"
        run "kq_basis_$s" "$m" python scripts/pipeline/fit_bases.py --sides "$sides_csv" --batch-docs "$ACTS_BATCH" || continue
        up "kq_basis_$s" "$m" --lenses "$([ "$kq" = 1 ] && echo kq || echo ov)"
        sites_list=()
        [ "$kq" = 1 ] && sites_list+=(k q)
        [ "$ungated_attn" = 1 ] && sites_list+=(ov)
        sites_csv="$(IFS=,; echo "${sites_list[*]}")"
        run "acts_kq_$s" "$m" python scripts/pipeline/activations.py --site "$sites_csv" --batch-docs "$ACTS_BATCH" || continue
        up "acts_kq_$s" "$m" --tables acts
        if [ "$ungated_attn" = 1 ] && [ "$kq" = 1 ]; then
            run "firings_ov_kq_$s" "$m" python scripts/pipeline/firings.py --parts ov,kq --batch-docs "$FIRINGS_BATCH" \
                --source-batch "$src_batch" "${ov_offload[@]}" || continue
        else
            [ "$ungated_attn" = 1 ] && { run "firings_ov_$s" "$m" python scripts/pipeline/firings.py --parts ov --batch-docs "$FIRINGS_BATCH" \
                --source-batch "$src_batch" "${ov_offload[@]}" || continue; }
            [ "$kq" = 1 ] && { run "firings_kq_$s" "$m" python scripts/pipeline/firings.py --parts kq --batch-docs "$FIRINGS_BATCH" \
                --source-batch "$src_batch" "${ov_offload[@]}" || continue; }
        fi
        [ "$gated" = 1 ] && [ "$kq" = 1 ] && [ "$ungated_attn" = 0 ] && { run "firings_ov_through_$s" "$m" python scripts/pipeline/firings.py --parts ov_through \
            --batch-docs "$FIRINGS_BATCH" "${ov_offload[@]}" || continue; }
        up "firings_kq_$s" "$m" --tables firings,sources
        only_drv="$(if [ "$kq" = 1 ] && [ "$ungated_attn" = 1 ]; then echo synthetic; elif [ "$kq" = 1 ]; then echo kq; else echo ov; fi)"
        run "drivers_kq_$s" "$m" python scripts/pipeline/drivers.py --batch "$DRIVERS_BATCH" --only "$only_drv" &&
            up "drivers_kq_$s" "$m" --tables drivers
        run "reads_kq_$s" "$m" python scripts/pipeline/reads.py --parts "$sites_csv" && up "reads_kq_$s" "$m" --tables reads
        [ "$ungated_attn" = 1 ] && { run "edges_ov_$s" "$m" python scripts/pipeline/edges.py --site ov && up "edges_ov_$s" "$m" --tables edges; }
        [ "$kq" = 1 ] && { run "edges_kq_$s" "$m" python scripts/pipeline/edges.py --site kq && up "edges_kq_$s" "$m" --tables edges; }
        if [ "${DROP:-0}" = 1 ] && hf cache rm -y "model/$m" > /dev/null; then
            echo "$(date '+%F %T') dropped $m from the cache"
        fi
        continue
    fi
    # 19 before 06: fitting the synthetic K/Q/OV bases first lets 06 collect mlp + heads + ov/qk/k/q in ONE pass!
    basis_sides=()
    [ "$kq" = 1 ] && basis_sides+=(k q)
    [ "$ungated_attn" = 1 ] && basis_sides+=(ov)
    if [ "${#basis_sides[@]}" -gt 0 ]; then
        sides_csv="$(IFS=,; echo "${basis_sides[*]}")"
        run "kq_basis_$s" "$m" python scripts/pipeline/fit_bases.py --sides "$sides_csv" --batch-docs "$ACTS_BATCH" || continue
        up "kq_basis_$s" "$m" --lenses "$([ "$kq" = 1 ] && echo kq || echo ov)"
    fi
    extra_sites=()
    [ "$has_ov" = 1 ] && extra_sites+=(ov)
    [ "$qk" = 1 ] && extra_sites+=(qk)
    [ "$kq" = 1 ] && extra_sites+=(k q)
    # 06: the heads' statistics (a released catalog's MLP neurons stay), or every unit fused into one forward pass
    if [ "$released" = released ]; then
        [ -e "data/acts/$s.pt" ] || { run "acts_heads_$s" "$m" python scripts/pipeline/activations.py --batch-docs "$ACTS_BATCH" --layers 0-0 &&
            up "acts_heads_$s" "$m" --tables acts; } || continue
        if [ "${#extra_sites[@]}" -gt 0 ]; then
            sites_csv="$(IFS=,; echo "${extra_sites[*]}")"
            sites_tag="$(IFS=_; echo "${extra_sites[*]}")"
            run "acts_${sites_tag}_$s" "$m" python scripts/pipeline/activations.py --site "$sites_csv" --batch-docs "$ACTS_BATCH" || continue
            up "acts_${sites_tag}_$s" "$m" --tables acts
        fi
    elif [ "$sparse" = 1 ]; then
        ok=1
        for g in "${groups[@]}"; do
            run "acts_${s}_L$g" "$m" python scripts/pipeline/activations.py --batch-docs "$ACTS_BATCH" --layers "$g" || { ok=0; break; }
        done
        [ $ok = 1 ] || continue
        up "acts_$s" "$m" --tables acts,docs
        if [ "${#extra_sites[@]}" -gt 0 ]; then
            sites_csv="$(IFS=,; echo "${extra_sites[*]}")"
            sites_tag="$(IFS=_; echo "${extra_sites[*]}")"
            run "acts_${sites_tag}_$s" "$m" python scripts/pipeline/activations.py --site "$sites_csv" --batch-docs "$ACTS_BATCH" || continue
            up "acts_${sites_tag}_$s" "$m" --tables acts
        fi
    else
        all_sites=(mlp "${extra_sites[@]}")
        sites_csv="$(IFS=,; echo "${all_sites[*]}")"
        run "acts_$s" "$m" python scripts/pipeline/activations.py --site "$sites_csv" --batch-docs "$ACTS_BATCH" || continue
        up "acts_$s" "$m" --tables acts,docs
    fi
    # 17: MLP firings/sources, then ONE fused pass for heads + ov + qk + kq (sharing forward, attend, and unrolled)
    ok=1
    if [ "$sparse" = 1 ]; then
        for g in "${fgroups[@]}"; do
            run "firings_${s}_L$g" "$m" python scripts/pipeline/firings.py --parts mlp --layers "$g" --batch-docs "$FIRINGS_BATCH" \
                --save-minutes 0 "${offload[@]}" || { ok=0; break; }
        done
        [ $ok = 1 ] && run "firings_${s}_experts" "$m" python scripts/pipeline/firings.py --parts experts --batch-docs "$FIRINGS_BATCH" \
            --save-minutes 0 "${offload[@]}" || ok=0
    else
        run "firings_mlp_$s" "$m" python scripts/pipeline/firings.py --parts mlp --batch-docs "$FIRINGS_BATCH" \
            --save-minutes "${FIRINGS_SAVE_MINUTES:-30}" || ok=0
    fi
    fused_parts=(heads)
    [ "$has_ov" = 1 ] && fused_parts+=(ov)
    [ "$qk" = 1 ] && fused_parts+=(qk)
    [ "$kq" = 1 ] && fused_parts+=(kq)
    fused_csv="$(IFS=,; echo "${fused_parts[*]}")"
    [ $ok = 1 ] && { run "firings_fused_$s" "$m" python scripts/pipeline/firings.py --parts "$fused_csv" \
        --batch-docs "$FIRINGS_BATCH" --source-batch "$src_batch" "${ov_offload[@]}" || ok=0; }
    [ $ok = 1 ] || continue
    up "firings_$s" "$m" --tables firings,sources
    # 07: exact drivers (lens-free: a released catalog's stay; a gated or synthetic-OV model's OV neurons and a sparse
    # model's experts ride the heads group)
    ok=1
    if have drivers; then
        { [ "$has_ov" = 1 ] || [ "$sparse" = 1 ] || [ "$kq" = 1 ]; } &&
            { run "drivers_heads_$s" "$m" python scripts/pipeline/drivers.py --batch "$DRIVERS_BATCH" --layers 0-0 || ok=0; }
    else
        for g in "${groups[@]}"; do
            tag="drivers_$s"; [ "$sparse" = 1 ] && tag="drivers_${s}_L$g"
            run "$tag" "$m" python scripts/pipeline/drivers.py --batch "$DRIVERS_BATCH" --layers "$g" || { ok=0; break; }
        done
    fi
    [ $ok = 1 ] || continue
    up "drivers_$s" "$m" --tables drivers
    run "reads_$s" "$m" python scripts/pipeline/reads.py && up "reads_$s" "$m" --tables reads
    run "reads_at_firings_$s" "$m" python scripts/checks/reads_at_firings.py
    run "tokens_$s" "$m" python scripts/pipeline/tokens.py && up "tokens_$s" "$m" --tables tokens
    if ! have edges; then
        run "edges_$s" "$m" python scripts/pipeline/edges.py && up "edges_$s" "$m" --tables edges
        run "edges_context_$s" "$m" python scripts/checks/edges_in_context.py measure "${offload[@]}" &&
            run "edges_context_score_$s" "$m" python scripts/checks/edges_in_context.py score
    fi
    [ "$has_ov" = 1 ] && run "edges_ov_$s" "$m" python scripts/pipeline/edges.py --site ov && up "edges_ov_$s" "$m" --tables edges
    [ "$qk" = 1 ] && run "edges_qk_$s" "$m" python scripts/pipeline/edges.py --site qk && up "edges_qk_$s" "$m" --tables edges
    [ "$kq" = 1 ] && run "edges_kq_$s" "$m" python scripts/pipeline/edges.py --site kq && up "edges_kq_$s" "$m" --tables edges
    [ "$sparse" = 1 ] && run "edges_experts_$s" "$m" python scripts/pipeline/edges.py --site experts &&
        up "edges_experts_$s" "$m" --tables edges
    [ -e "data/causal/$s-causal.pt" ] || run "causal_$s" "$m" python scripts/checks/causal_lens.py measure
    run "causal_score_$s" "$m" python scripts/checks/causal_lens.py score && up "files_$s" "$m" --tables files
    if [ "${MEDIA:-0}" = 1 ] && [[ "$s" == gemma-4-12b* ]]; then
        run "media_image_$s" "$m" python scripts/pipeline/media/activations.py --device cuda --modalities image
        run "media_audio_$s" "$m" python scripts/pipeline/media/activations.py --device cuda --modalities audio
        run "media_crossmodal_$s" "$m" python scripts/checks/crossmodal.py
        run "media_tables_$s" "$m" python scripts/pipeline/media/tables.py && up "media_tables_$s" "$m" --tables image,audio,media
    fi
    if [ -n "$UPLOAD" ]; then  # the whole catalog to its home, then (DROP=1) this machine's copy gone
        ( flock 9; run "upload_all_$s" "$m" python scripts/release/publish.py --tables all && [ "${DROP:-0}" = 1 ] &&
            rm -rf "data/catalog/$s" "data/acts/$s.pt" "data/acts/$s-ov.pt" "data/acts/$s-qk.pt" "data/acts/$s-k.pt" \
                "data/acts/$s-q.pt" "data/acts/$s-firings.pt" "data/acts/$s-sources.pt" "data/acts/$s"-L[0-9]*.pt \
                "data/causal/$s-causal.pt" ) 9> logs/upload.lock &
    fi
    if [ "${DROP:-0}" = 1 ] && hf cache rm -y "model/$m" > /dev/null; then
        echo "$(date '+%F %T') dropped $m from the cache"
    fi
done
wait
echo "$(date '+%F %T') QUEUE DONE"
