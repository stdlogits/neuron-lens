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
# QK neurons to a released catalog and runs nothing else: 06 --site qk, 17 --parts qk, 17 --parts ov_through (updating
# graph/ with context_through links into OV neurons), 07 --only qk, 08 --parts qk and 16 --site qk (adding QK weight
# edges into graph/), with the released OV neurons' acts and firings fetched beside the tables it keeps.
# After edges/tokens/reads/firings finish, scripts/pipeline/index.py coalesces graph/*_L*.parquet -> graph/L*.parquet,
# builds units.parquet and tokens/units.parquet, and refreshes layers.parquet and manifest.json.
# A sparse model sizes 06 (acts_groups_plan) and 07 (drivers_groups_plan) layer groups dynamically from VRAM_GB and model
# weight/collector footprints, and 17's MLP neurons dynamically from host RAM (ram_plan; fallback 5 when host RAM is
# unknown, or FIRINGS_LAYERS). 17, edges_in_context, and causal_lens compute --offload dynamically from VRAM_GB and the
# model's weight size (or honor OFFLOAD / OV_OFFLOAD).
#
# A failed GPU pass skips the rest of its model; after those, a failure is logged and the queue carries on (exiting non-zero
# if any model failed). Rerun to resume: a finished stage leaves logs/<stage>_<model>.done and is skipped. MEDIA=1 also
# reruns Gemma 4's media stages (media/activations, media/tables), streaming via ~30-40 GB RAM and ~230 GB temp disk.
# UPLOAD=1 sends each model's files to its 4.0 home (publish.py's homes: its family's repos) in the background, serialized
# per family repo: its lenses after its fit, its bases after fit_bases, each table after its stage (under FRESH=1, skipped in
# favor of one combined --tables all upload at the end), and at the end its whole catalog. DROP=1 deletes the model's weights,
# catalog, states, fits, and causal sample here ONLY after all uploads for that model finish.
# NO_WAIT_UPLOADS=1 (set by multi_gpu_queue.sh) returns immediately after scheduling the final upload so the GPU claims the
# next model without waiting on Hub HTTP I/O.
#
#   FIT=R setsid nohup bash scripts/ops/catalog_queue.sh Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B >> logs/catalog_queue.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/../.."
if [ -d .venv ]; then
    source .venv/bin/activate
elif [ -z "${VIRTUAL_ENV:-}" ] && [ -d "$HOME/.venv" ]; then
    source "$HOME/.venv/bin/activate"
fi
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" PYTHONUNBUFFERED=1 HF_HUB_ENABLE_HF_TRANSFER=0 HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}"  # plain HTTP to the Hub: xet's client stalled at ~100 KB/s on GPU boxes where HTTP ran at 20+ MB/s
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"  # large models fill the GPU
mkdir -p logs logs/upload_active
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
UPLOAD="${UPLOAD:-0}"
FRESH="${FRESH:-0}"  # FRESH=1 ignores released Hub tables so 06 (with n-grams), 07, 16, causal rerun from scratch
NO_WAIT_UPLOADS="${NO_WAIT_UPLOADS:-0}"
TABLE_WORKERS="${TABLE_WORKERS:-8}"
# weights in formats the stages don't load (Pythia's repos hold each model twice)
SKIP=(--exclude '*.bin' --exclude '*.pt' --exclude '*.pth' --exclude '*.h5' --exclude '*.msgpack' --exclude '*.onnx' --exclude '*.gguf' --exclude 'original/*')
FIT="${FIT-}"
VRAM_GB="${VRAM_GB:-$(python -c 'import torch; print(int(torch.cuda.get_device_properties(0).total_memory // 2**30) if torch.cuda.is_available() else 0)' 2>/dev/null || echo 0)}"
if [ -z "${HOST_RAM_PER_GPU_GB:-}" ]; then
    _total_ram_gb="$(awk '/MemTotal:/ {printf "%d", $2 / 1048576}' /proc/meminfo 2>/dev/null || echo $(( $(sysctl -n hw.memsize 2>/dev/null || echo 0) / 1073741824 )))"
    _box_gpus="$(nvidia-smi -L 2>/dev/null | wc -l | tr -dc '0-9')"
    [ -n "$_box_gpus" ] && [ "$_box_gpus" -gt 0 ] || _box_gpus=1
    HOST_RAM_PER_GPU_GB=$(( _total_ram_gb / _box_gpus ))
fi
export HOST_RAM_PER_GPU_GB
ACTS_BATCH_USER="${ACTS_BATCH-}"
DRIVERS_BATCH_USER="${DRIVERS_BATCH-}"
FIRINGS_BATCH_USER="${FIRINGS_BATCH-}"
CUR_FAM="default"
LAST_UP_MARKER=""
model_up_markers=()
up() {  # up <stage> <model> <publish.py's flags>: in the background, serialized per family repo (lenses vs catalog)
    LAST_UP_MARKER=""
    [ "$UPLOAD" = 1 ] || return 0
    local name="$1" model="$2"; shift 2
    local repo_kind="catalog" arg
    for arg in "$@"; do
        [ "$arg" = "--lenses" ] && { repo_kind="lenses"; break; }
    done
    local lock="logs/upload_${repo_kind}_${CUR_FAM}.lock"
    local marker="logs/upload_active/$$_${RANDOM}_${name}"
    echo "pending" > "$marker"
    LAST_UP_MARKER="$marker"
    model_up_markers+=("$marker")
    (
        export CUDA_VISIBLE_DEVICES=""
        trap 'rm -f "$marker"' EXIT
        echo "${BASHPID:-$$}" > "$marker"
        flock 9
        run "upload_$name" "$model" python scripts/release/publish.py "$@"
    ) 9> "$lock" &
}
up_table() {  # under FRESH=1, upload_all sends the full catalog in one commit at model end
    [ "$FRESH" = 1 ] || up "$@"
}
stem() { tr '[:upper:]' '[:lower:]' <<< "${1##*/}"; }
# the released catalog's tables that no lens touches, its causal sample and token counts, where this machine lacks them
fetch() {  # fetch <model>; prints "released" when the Hub holds the model's catalog (its home's)
    local m="$1" s
    s="$(stem "$1")"
    python - "$m" "$s" <<'EOF'
import os, shutil, sys, uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import RepositoryNotFoundError, RevisionNotFoundError
from neuron_lens.models import registry
model, s = sys.argv[1:]
keep = ("mlp_neurons/acts/", "mlp_neurons/drivers/", "mlp_neurons/labels/", "mlp_neurons/lineage/",
        "ov_neurons/labels/", "ov_neurons/lineage/", "qk_neurons/labels/", "qk_neurons/lineage/",
        "k_neurons/labels/", "q_neurons/labels/",
        "heads/drivers.", "heads/labels.", "experts/", "units.parquet", "tokens/units.parquet",
        "layers.parquet", "manifest.json", "causal/causal.pt", "token_counts.pt", "docs.parquet")
if os.environ.get("APPEND"):  # preserve every existing site and table for APPEND=qk / APPEND=kq index.py rebuilds
    keep += ("mlp_neurons/reads/", "mlp_neurons/firings/", "heads/", "ov_neurons/",
             "qk_neurons/", "k_neurons/", "q_neurons/", "tokens/reads.")
def want(f):
    rel = f[len(s) + 1:]
    if rel.startswith("graph/"):  # coalesced graph/L*.parquet only (never stale context_* / weights_* shards)
        st = Path(rel).stem
        return rel.endswith(".parquet") and st.startswith("L") and st[1:].isdigit()
    return rel.startswith(keep)
for repo, rev in (registry.homes(model)[1:],):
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
        src = os.path.realpath(hf_hub_download(repo, f, repo_type="dataset", revision=rev))
        tmp = dest.parent / f".{dest.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
        try:
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copyfile(src, tmp)
            os.replace(tmp, dest)
        except Exception:
            tmp.unlink(missing_ok=True)
            raise
with ThreadPoolExecutor(8) as ex:
    list(ex.map(get, [f for f in files if want(f)]))
print("released")
EOF
}
inputs() {  # inputs <model>: its chat slice (act_corpus.py; a provenance record in place fixes the rows) and token
    # counts (token_counts.py), where this machine lacks them; the shared slices are built by catalog_box.sh
    local s="$(stem "$1")"
    if [[ "$s" != *daughter* ]]; then
        local f="data/corpus/act-chat-$s.jsonl"
        { [ -s "$f" ] && [ "$(wc -l < "$f")" -ge 8000 ]; } ||
            NEURON_LENS_MODEL="$1" python scripts/pipeline/act_corpus.py --docs chat=8000 >> "logs/inputs_$s.log" 2>&1 || return 1
    fi
    [ -s "data/token_counts-$s.pt" ] ||
        NEURON_LENS_MODEL="$1" python scripts/pipeline/token_counts.py >> "logs/inputs_$s.log" 2>&1
}
props() {  # props <model>: "<sparse> <gated> <ungated_attn> <qk> <kq> <kq_fit> <layers> <hidden> <mlp_w> <family> <layer_mb> <non_layer_mb> <has_dn> <firings_non_layer_mb> <par_mult> <t_bytes> <is_bar> <sum_ov> <sum_k> <sum_q> <sum_qk> <n_ov_layers> <n_kq_layers> <n_qk_layers> <vocab_size>"
    python - "$1" <<'EOF'
import sys, torch
from neuron_lens.models import anatomy, experts, geometry, registry
from neuron_lens.units import kq as kq_neurons, ov as ov_neurons, qk as qk_neurons
m = sys.argv[1]
geo = geometry.layout(m)
n = len(geo)
tc = registry.text_config(m)
d = tc.hidden_size
ungated_attn = int(any(not g.gated and not g.deltanet for g in geo))
has_dn = int(any(g.deltanet for g in geo))
ov_ls = [l for l, g in enumerate(geo) if g.gated or not g.deltanet]
kq_ls = kq_neurons.layers(m)
qk_ls = qk_neurons.layers(m)
sum_ov = sum(geo[l].q_heads * geo[l].head_dim for l in ov_ls)
sum_k = sum(kq_neurons.width(m, "k", l) for l in kq_ls)
sum_q = sum(kq_neurons.width(m, "q", l) for l in kq_ls)
sum_qk = sum(qk_neurons.width(m, l) for l in qk_ls)
lm, stack = anatomy.skeleton(m)
mlp_w = int(experts.stack_width(stack))
hd_dt = registry.half_dtype(tc)
bpe = 2 if hd_dt in (torch.float16, torch.bfloat16) else 4
rbs = int(getattr(tc, "routing_block_size", 0) or 0)
par_mult = ((n + rbs - 1) // rbs + 3) if rbs else (2 if getattr(tc, "use_parallel_residual", False) else 1)
t_bytes = 2 if hd_dt in (torch.bfloat16, torch.float16) else 4
layer_ids = {id(p) for lay in stack.layers for p in lay.parameters()}
layer_params = sum(p.numel() for lay in stack.layers for p in lay.parameters())
seen = set(layer_ids)
stack_non_layer_params = 0
for p in stack.parameters():
    if id(p) not in seen:
        seen.add(id(p))
        stack_non_layer_params += p.numel()
non_layer_params = stack_non_layer_params
out_emb = lm.get_output_embeddings()
if out_emb is not None:
    for p in out_emb.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            non_layer_params += p.numel()
layer_mb = (layer_params * bpe) >> 20
non_layer_mb = (non_layer_params * bpe) >> 20
firings_non_layer_mb = (stack_non_layer_params * 4) >> 20
print(int(any(anatomy.layer_parts(m, l).sparse for l in range(n))), int(bool(ov_neurons.layers(m))),
      ungated_attn, int(bool(qk_ls)), int(bool(kq_ls)),
      int(bool(kq_neurons.fitted_layers(m))), n, d, mlp_w, registry.family(m), layer_mb, non_layer_mb, has_dn,
      firings_non_layer_mb, par_mult, t_bytes, int(registry.is_bar(m)),
      sum_ov, sum_k, sum_q, sum_qk, len(ov_ls), len(kq_ls), len(qk_ls), int(getattr(tc, "vocab_size", 0) or 0))
EOF
}
ram_plan() {  # ram_plan <L> <d> <mlp_w> <sparse> <has_dn> <layer_mb> <non_layer_mb> <vram_gb> <host_ram_gb> [firings_non_layer_mb] [par_mult] [t_bytes] [is_bar] [sum_ov] [sum_k] [sum_q] [sum_qk] [n_ov_layers] [n_kq_layers] [n_qk_layers] [gated]: prints "<split_fit> <fgroups_lpg> <fused_lpg>"
    python - "$@" <<'EOF'
import sys
L, d, mlp_w, sparse, has_dn, layer_mb, non_layer_mb, vram_gb, host_ram_gb = map(int, sys.argv[1:10])
firings_non_layer_mb = int(sys.argv[10]) if len(sys.argv) > 10 else non_layer_mb
par_mult = int(sys.argv[11]) if len(sys.argv) > 11 else 1
t_bytes = int(sys.argv[12]) if len(sys.argv) > 12 else 2
is_bar = int(sys.argv[13]) if len(sys.argv) > 13 else 0
has_unit_counts = len(sys.argv) > 17
sum_ov = int(sys.argv[14]) if has_unit_counts else L * d
sum_k = int(sys.argv[15]) if has_unit_counts else L * (d // 4)
sum_q = int(sys.argv[16]) if has_unit_counts else L * d
sum_qk = int(sys.argv[17]) if has_unit_counts else (L * d if has_dn else 0)
n_ov_layers = int(sys.argv[18]) if len(sys.argv) > 18 else L
n_kq_layers = int(sys.argv[19]) if len(sys.argv) > 19 else L
n_qk_layers = int(sys.argv[20]) if len(sys.argv) > 20 else (L if has_dn else 0)
gated = int(sys.argv[21]) if len(sys.argv) > 21 else has_dn
layer_gb = layer_mb / 1024.0
non_layer_gb = non_layer_mb / 1024.0
firings_non_layer_gb = firings_non_layer_mb / 1024.0
w_gb = layer_gb + non_layer_gb
f_w_gb = layer_gb + firings_non_layer_gb
lim = 0.55 * host_ram_gb if host_ram_gb > 0 else float("inf")

def balance(n_layers: int, lpg: int) -> int:
    if lpg >= n_layers:
        return n_layers
    n_g = (n_layers + lpg - 1) // lpg
    return (n_layers + n_g - 1) // n_g

# 1. fit_lenses --lens cov,R,S host RAM estimate
sweep_gb = (par_mult * 367.0 * t_bytes * d * d) / (1 << 30)
work_gb = ((par_mult * 367.0 + 96.0) * t_bytes * d * d) / (1 << 30) + 8.0
if vram_gb > 0 and L > 1 and layer_gb > 0 and (w_gb + work_gb) > vram_gb:
    avail = max(0.0, vram_gb - work_gb - non_layer_gb)
    keep = max(0, min(L - 1, int(avail / (layer_gb / L))))
    gpu_w = layer_gb * keep / L + non_layer_gb
    fit_offload_gb = layer_gb * (L - keep) / L
else:
    gpu_w = w_gb if vram_gb > 0 else 0.0
    fit_offload_gb = 0.0 if vram_gb > 0 else w_gb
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
est_fit_ram_gb = 6.0 + fit_offload_gb + cpu_acc + gpu_max
split_fit = int((d >= 5120 and L >= 60) or (host_ram_gb > 0 and est_fit_ram_gb > lim))

# 2. firings base host RAM (offloaded layers + process overhead, using fp32 firings_non_layer_gb)
firings_work_gb = 24 if (d >= 5120 and L >= 60) else (18 if (sparse or d >= 5120) else 14)
if vram_gb > 0 and L > 1 and layer_gb > 0 and (f_w_gb + firings_work_gb) > vram_gb:
    avail = max(0.0, vram_gb - firings_work_gb - firings_non_layer_gb)
    keep = max(0, min(L - 1, int(avail / (layer_gb / L))))
    f_offload_gb = layer_gb * (L - keep) / L
else:
    f_offload_gb = 0.0
f_base_gb = 8.0 + f_offload_gb

# 3. firings --parts mlp layer group size
mlp_oh = 56000.0 if sparse else 48000.0
mlp_per_layer_gb = (24.0 * mlp_w * d + mlp_oh * mlp_w) / (1 << 30)
if sparse:
    if host_ram_gb > 0:
        fgroups_lpg = max(1, min(L, int(max(0.0, lim - f_base_gb) / max(mlp_per_layer_gb, 1e-6))))
    else:
        fgroups_lpg = min(L, 5)
    fgroups_lpg = balance(L, fgroups_lpg)
else:
    fgroups_lpg = L
    if L >= 60 and d >= 5120 and mlp_w >= 20000:
        fgroups_lpg = min(fgroups_lpg, 8)
    elif L >= 40 and d >= 3840:
        fgroups_lpg = min(fgroups_lpg, 16)
    if host_ram_gb > 0 and (f_base_gb + fgroups_lpg * mlp_per_layer_gb) > lim:
        fgroups_lpg = max(1, min(fgroups_lpg, int(max(0.0, lim - f_base_gb) / max(mlp_per_layer_gb, 1e-6))))
    fgroups_lpg = balance(L, fgroups_lpg)

# 4. firings_fused (heads + ov + qk + kq) layer group size from actual unit counts + d
# Accounts for compact sparse["with"] (4 B/entry), pruned by_k/by_q/feeds (<= RANK=256), per-layer KQSources.write,
# raw list cleanup before mixer lens loading, and heads RAM on group 0 (covering all L layers of heads + dense cap["a"]).
ov_ch_b = 40960.0 if (gated or has_dn) else 20480.0
ov_total_b = (2.0 * sum_ov) * (12.0 * d + ov_ch_b + 45056.0) if n_ov_layers > 0 else 0.0
kq_total_b = (2.0 * (sum_k + sum_q)) * (12.0 * d + 57344.0) if n_kq_layers > 0 else 0.0
qk_total_b = (4.0 * sum_qk) * (24.0 * d + 51200.0) if n_qk_layers > 0 else 0.0
fused_all_layers_gb = 1.15 * (ov_total_b + kq_total_b + qk_total_b) / (1 << 30)
fused_per_layer_gb = fused_all_layers_gb / max(1, L)
heads_gb = (L * 32.0 * (16.0 * d + 90000.0) + (0.0 if sparse else 2.0 * L * mlp_w * 2048.0)) / (1 << 30) + 1.0
est_fused_all = f_base_gb + heads_gb + fused_all_layers_gb
fused_lpg = L
if L >= 60 and d >= 5120 and mlp_w >= 20000:
    fused_lpg = 8
if host_ram_gb > 0 and est_fused_all > lim:
    avail_fused = max(0.0, lim - f_base_gb - heads_gb)
    fused_lpg = min(fused_lpg, max(1, int(avail_fused / max(fused_per_layer_gb, 1e-6))))
elif host_ram_gb <= 0 and L >= 32 and d >= 3840:
    fused_lpg = min(fused_lpg, 16)
fused_lpg = balance(L, fused_lpg)

print(split_fit, fgroups_lpg, fused_lpg)
EOF
}
compute_offload() {  # compute_offload <vram_gb> <layers> <layer_mb> <non_layer_mb> <work_gb>: prints keep-layers when offloading is needed, else empty
    local vram_gb="$1" n="$2" layer_mb="$3" non_layer_mb="$4" work_gb="$5"
    [ "$vram_gb" -gt 0 ] && [ "$n" -gt 1 ] && [ "$layer_mb" -gt 0 ] || return 0
    local vram_mb=$(( vram_gb * 1024 ))
    local work_mb=$(( work_gb * 1024 ))
    local total_mb=$(( layer_mb + non_layer_mb ))
    if [ $(( total_mb + work_mb )) -le "$vram_mb" ]; then
        return 0
    fi
    local avail_mb=$(( vram_mb - work_mb - non_layer_mb ))
    [ "$avail_mb" -lt 0 ] && avail_mb=0
    local keep=$(( n * avail_mb / layer_mb ))
    [ "$keep" -ge "$n" ] && keep=$(( n - 1 ))
    [ "$keep" -lt 0 ] && keep=0
    echo "$keep"
}
acts_groups_plan() {  # acts_groups_plan <L> <mlp_w> <sparse> <has_dn> <layer_mb> <non_layer_mb> <vram_gb> [firings_non_layer_mb] [sum_ov] [sum_k] [sum_q] [sum_qk] [gated]: prints space-separated a-b layer groups for activations.py
    python - "$@" <<'EOF'
import sys
L, mlp_w, sparse, has_dn, layer_mb, non_layer_mb, vram_gb = map(int, sys.argv[1:8])
fnl_mb = int(sys.argv[8]) if len(sys.argv) > 8 else non_layer_mb
sum_ov = int(sys.argv[9]) if len(sys.argv) > 9 else 0
sum_k = int(sys.argv[10]) if len(sys.argv) > 10 else 0
sum_q = int(sys.argv[11]) if len(sys.argv) > 11 else 0
sum_qk = int(sys.argv[12]) if len(sys.argv) > 12 else 0
gated = int(sys.argv[13]) if len(sys.argv) > 13 else has_dn
if not sparse or vram_gb <= 0 or L <= 1:
    print(f"0-{L - 1}")
    sys.exit(0)
# Model weights kept on GPU after `del lm` (layers + decoder-stack non-layer params in half precision).
embed_mb = min(non_layer_mb, fnl_mb / 2.0) if fnl_mb > 0 else float(non_layer_mb)
model_gb = (layer_mb + embed_mb) / 1024.0
# Per-MLP-layer Collector GPU buffers: seg (sum+sumsq+count=672 B) + top (val+doc+pos+gate=14*2*64=1792 B) = 2464 B/neuron.
mlp_per_l_gb = (mlp_w * 2464.0) / (1 << 30)
# gi=0 non-MLP collectors on GPU: heads/experts (recv + e_cg/e_cu + misc) + extra sites (ov, qk, k, q).
heads_exp_gb = 0.032 * L + (8.0 * L * mlp_w) / (1 << 30) + 0.30
ov_bpe = 2464.0 if gated else 1952.0
extra_gb = (sum_ov * ov_bpe + sum_qk * 4928.0 + (sum_k + sum_q) * 1952.0) / (1 << 30)
non_mlp_gb = heads_exp_gb + extra_gb
# Safety headroom matching drivers_groups_plan (6/7 GiB floor, >=10% of VRAM on larger cards) for CUDA ctx + forward pass + pending top-k.
headroom_gb = max(7.0 if has_dn else 6.0, 0.10 * vram_gb)
vram_lim = vram_gb - headroom_gb
avail = vram_lim - model_gb
avail0 = avail - non_mlp_gb
if avail <= 0:
    q = max(1, (L + 3) // 4)
    print(" ".join(f"{a}-{min(L - 1, a + q - 1)}" for a in range(0, L, q)))
    sys.exit(0)
cap0 = int(max(0.0, avail0) / max(mlp_per_l_gb, 1e-9))
cap_rest = max(1, int(avail / max(mlp_per_l_gb, 1e-9)))
if cap0 >= L:
    print(f"0-{L - 1}")
    sys.exit(0)
l0 = max(1, min(L - 1, cap0))
rem = L - l0
n_rest = (rem + cap_rest - 1) // cap_rest
n_tot = 1 + n_rest
g0 = max(1, min(cap0 if cap0 >= 1 else 1, (L + n_tot - 1) // n_tot))
if L - g0 > n_rest * cap_rest:
    g0 = max(1, L - n_rest * cap_rest)
rem = L - g0
out = [f"0-{g0 - 1}"]
base, extra = divmod(rem, n_rest)
cur = g0
for i in range(n_rest):
    sz = base + (1 if i < extra else 0)
    out.append(f"{cur}-{cur + sz - 1}")
    cur += sz
print(" ".join(out))
EOF
}
drivers_groups_plan() {  # drivers_groups_plan <layers> <mlp_w> <sparse> <has_dn> <layer_mb> <non_layer_mb> <vram_gb>: prints balanced layer group size for drivers.py
    local n="$1" mlp_w="$2" sparse="$3" has_dn="$4" layer_mb="$5" non_layer_mb="$6" vram_gb="$7"
    if [ "$sparse" != 1 ] || [ "$vram_gb" -ge 100 ] || [ "$vram_gb" -le 0 ]; then
        echo "$n"
        return
    fi
    # best + best_ids per MLP layer: 2 (at,sum) * 2 (poles) * f * 64 (TOP) * 8 B = 2048 * f bytes
    local per_l_mb=$(( (mlp_w * 2048 + 1048575) / 1048576 ))
    [ "$per_l_mb" -lt 1 ] && per_l_mb=1
    local headroom_mb=6144
    [ "$has_dn" = 1 ] && headroom_mb=7168
    local avail_mb=$(( vram_gb * 1024 - layer_mb - non_layer_mb - headroom_mb ))
    if [ "$avail_mb" -le 0 ]; then
        echo $(( (n + 3) / 4 ))
        return
    fi
    local max_lpg=$(( avail_mb / per_l_mb ))
    if [ "$max_lpg" -ge "$n" ]; then
        echo "$n"
        return
    fi
    [ "$max_lpg" -lt 1 ] && max_lpg=1
    local ng=$(( (n + max_lpg - 1) / max_lpg ))
    echo $(( (n + ng - 1) / ng ))
}
dl_model() {  # dl_model <model>: download weights (native .pt snapshot for Sprout 1.1, HF repo otherwise)
    local m="$1"
    if [[ "$m" == stdlogits/sprout-1.1-* ]]; then
        python -c "import sys; from sprout.hf import download_checkpoint, load_tokenizer; download_checkpoint(sys.argv[1]); load_tokenizer(sys.argv[1])" "$m"
    else
        hf download "$m" "${SKIP[@]}" > /dev/null
    fi
}
groups_of() {  # groups_of <layers> <size>: layer groups of <size> layers, a-b each
    local n="$1" q="$2" a out=()
    for ((a = 0; a < n; a += q)); do out+=("$a-$(( a + q - 1 < n - 1 ? a + q - 1 : n - 1 ))"); done
    echo "${out[@]}"
}
prefetch() {  # prefetch <spec>: weights and (when not FRESH) released tables, in the background
    local m="${1%%:*}"
    { dl_model "$m" > /dev/null 2>&1; [ "$FRESH" = 1 ] || fetch "$m" > /dev/null 2>&1; inputs "$m"; } &
    prefetch_pid=$!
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
wait_markers() {  # wait for background upload markers (safe across subshells; cleans stale dead PIDs)
    local _mk _pid
    for _mk in "$@"; do
        while [ -e "$_mk" ]; do
            _pid="$(cat "$_mk" 2>/dev/null || true)"
            if [ -n "$_pid" ] && [ "$_pid" != "pending" ] && ! kill -0 "$_pid" 2>/dev/null; then
                rm -f "$_mk"
                break
            fi
            sleep 1
        done
    done
}
drop_model_fits() {  # drop_model_fits <stem>
    local s="$1"
    rm -f "data/fits/cov-$s"-L[0-9]*.pt "data/fits/r-$s"-L[0-9]*.pt "data/fits/hess-r-$s"-L[0-9]*.pt "data/fits/s-$s"-L[0-9]*.pt "data/fits/hess-s-$s"-L[0-9]*.pt
}
drop_model_artifacts() {  # drop_model_artifacts <model> <stem> <had_fit> <had_basis>
    local m="$1" s="$2" had_fit="$3" had_basis="$4"
    rm -rf "data/catalog/$s" "data/acts/$s.pt" "data/acts/$s-ov.pt" "data/acts/$s-qk.pt" \
        "data/acts/$s-k.pt" "data/acts/$s-q.pt" "data/acts/$s-firings.pt" "data/acts/$s-sources.pt" \
        "data/acts/$s"-mlp_*.pt "data/acts/$s"-ov_*.pt "data/acts/$s"-qk_*.pt "data/acts/$s"-k_*.pt \
        "data/acts/$s"-L[0-9]*.pt "data/causal/$s-causal.pt" "data/causal/$s-edges.pt" \
        "data/heads/$s-token-z.pt" "data/checks/reads_at_firings-$s.pt"
    if [ "$had_fit" = 1 ] && { [ "$UPLOAD" != 1 ] || [ -e "logs/upload_lenses_$s.done" ]; }; then
        drop_model_fits "$s"
    fi
    if [ "$had_basis" = 1 ] && { [ "$UPLOAD" != 1 ] || [ -e "logs/upload_kq_basis_$s.done" ]; }; then
        rm -f "data/fits/kq_basis_$s.pt" "data/fits/ov_basis_$s.pt"
    fi
    if [[ "$m" != stdlogits/sprout-1.1-* ]] && hf cache rm -y "model/$m" > /dev/null 2>&1; then
        echo "$(date '+%F %T') dropped $m from the cache"
    fi
}

[ $# -gt 0 ] || set -- Qwen/Qwen3-8B google/gemma-4-12B
failed=0
prefetch_pid=""
specs=("$@")
for i in "${!specs[@]}"; do
    spec="${specs[$i]}"
    m="${spec%%:*}"
    s="$(stem "$m")"
    model_up_markers=()
    if [ -n "$prefetch_pid" ]; then
        wait "$prefetch_pid" || true
        prefetch_pid=""
    fi
    if [ "$UPLOAD" = 1 ] && [ -z "${APPEND-}" ] && [ -e "logs/upload_all_$s.done" ] && \
       { [ -z "$FIT" ] || [ -e "logs/upload_lenses_$s.done" ]; } && \
       { [ ! -e "logs/kq_basis_$s.done" ] || [ -e "logs/upload_kq_basis_$s.done" ]; }; then
        echo "$(date '+%F %T') skipping $m (already uploaded)"
        continue
    fi
    dl_model "$m" || { echo "$(date '+%F %T') FAILED download $m"; failed=1; continue; }
    if [ "$FRESH" = 1 ]; then
        released=""
    else
        released="$(fetch "$m")" || { echo "$(date '+%F %T') FAILED fetch $m"; failed=1; continue; }
    fi
    inputs "$m" || { echo "$(date '+%F %T') FAILED inputs $m: see logs/inputs_$s.log"; failed=1; continue; }
    [ $((i + 1)) -lt ${#specs[@]} ] && prefetch "${specs[$((i + 1))]}"
    read -r sparse gated ungated_attn qk kq kq_fit n d mlp_w fam layer_mb non_layer_mb has_dn firings_non_layer_mb par_mult t_bytes is_bar sum_ov sum_k sum_q sum_qk n_ov_layers n_kq_layers n_qk_layers vocab_size <<< "$(props "$m")"
    read -r plan_split_fit plan_fg_lpg plan_fused_lpg <<< "$(ram_plan "$n" "$d" "$mlp_w" "$sparse" "$has_dn" "$layer_mb" "$non_layer_mb" "$VRAM_GB" "$HOST_RAM_PER_GPU_GB" "$firings_non_layer_mb" "$par_mult" "$t_bytes" "$is_bar" "$sum_ov" "$sum_k" "$sum_q" "$sum_qk" "$n_ov_layers" "$n_kq_layers" "$n_qk_layers" "$gated")"
    CUR_FAM="$fam"
    gpu_free
    had_fit=0
    lenses_up_marker=""
    if [ -n "$FIT" ]; then
        had_fit=1
        split_fit="$plan_split_fit"
        NGPU=1 UPLOAD=0 LENSES="$FIT" SPLIT_FIT="$split_fit" HOST_RAM_PER_GPU_GB="$HOST_RAM_PER_GPU_GB" DROP_GB=100000 FIT_SAVE_MINUTES="${FIT_SAVE_MINUTES:-30}" bash scripts/ops/fit_queue.sh "$spec" >> "logs/fit_queue_$s.log" 2>&1 ||
            { echo "$(date '+%F %T') FAILED fit $m: see logs/fit_queue_$s.log"; failed=1; continue; }
        up "lenses_$s" "$m" --lenses "$(tr -s ' ' <<< "$FIT" | sed 's/^ //;s/ $//' | tr 'A-Z ' 'a-z,')"
        lenses_up_marker="$LAST_UP_MARKER"
    fi
    if [ -n "$ACTS_BATCH_USER" ]; then
        ACTS_BATCH="$ACTS_BATCH_USER"
    elif [ "$VRAM_GB" -le 28 ] && [ $(( layer_mb + non_layer_mb )) -ge 14336 ]; then
        ACTS_BATCH=16
    elif [ "$VRAM_GB" -lt 100 ] && [ "$n" -ge 60 ] && [ "$d" -ge 5120 ]; then
        ACTS_BATCH=16
    elif [ "$VRAM_GB" -lt 100 ] && [ "$sparse" = 1 ]; then
        ACTS_BATCH=16
    elif [ "$VRAM_GB" -ge 70 ] && [ "$sparse" = 0 ] && [ "$d" -le 2560 ]; then
        ACTS_BATCH=128
    elif [ "$VRAM_GB" -ge 48 ]; then
        ACTS_BATCH=64
    else
        ACTS_BATCH=32
    fi
    if [ -n "$DRIVERS_BATCH_USER" ]; then
        DRIVERS_BATCH="$DRIVERS_BATCH_USER"
    elif [ "$VRAM_GB" -lt 70 ] && [ "$has_dn" = 1 ] && { [ "$sparse" = 1 ] || { [ "$n" -ge 60 ] && [ "$d" -ge 5120 ]; }; }; then
        DRIVERS_BATCH=8
    elif [ "$VRAM_GB" -ge 70 ] && [ "$VRAM_GB" -lt 100 ] && [ "$sparse" = 1 ]; then
        DRIVERS_BATCH=32
    elif [ "$VRAM_GB" -lt 100 ] && { [ "$sparse" = 1 ] || { [ "$d" -ge 5120 ] && { [ "$qk" = 1 ] || [ "$n" -ge 60 ]; }; }; }; then
        DRIVERS_BATCH=16
    elif [ "$VRAM_GB" -lt 70 ] && { [ "$d" -ge 3840 ] || [ "$n" -ge 40 ]; }; then
        DRIVERS_BATCH=64
    elif [ "$VRAM_GB" -ge 70 ] && [ "$sparse" = 0 ] && [ "$d" -le 2560 ]; then
        DRIVERS_BATCH=256
    elif [ "$VRAM_GB" -ge 48 ]; then
        DRIVERS_BATCH=128
    else
        DRIVERS_BATCH=64
    fi
    if [ -n "$FIRINGS_BATCH_USER" ]; then
        FIRINGS_BATCH="$FIRINGS_BATCH_USER"
    elif [ "$VRAM_GB" -le 28 ]; then
        FIRINGS_BATCH=8
    elif [ "$VRAM_GB" -lt 100 ] && { [ "$sparse" = 1 ] || [[ "$s" == gemma-4-12b* ]] || { [ "$d" -ge 5120 ] && [ "$n" -ge 60 ]; }; }; then
        FIRINGS_BATCH=16
    elif [ "$VRAM_GB" -ge 70 ] && [ "$sparse" = 0 ] && [ "$d" -le 2048 ] && [ "$n" -le 32 ]; then
        FIRINGS_BATCH=64
    else
        FIRINGS_BATCH=32
    fi
    has_ov=0
    { [ "$gated" = 1 ] || [ "$ungated_attn" = 1 ]; } && has_ov=1
    have() {  # every layer's table, coalesced/uncoalesced graph shards for edges, or v4.0 index files
        if [ "$1" = edges ]; then
            [ "$(ls "data/catalog/$s/graph/L"[0-9]*.parquet 2> /dev/null | wc -l)" -ge "$(( n > 1 ? n - 1 : 1 ))" ] ||
                [ "$(ls "data/catalog/$s/graph/weights_mlp_L"*.parquet 2> /dev/null | wc -l)" -ge "$n" ]
        elif [ "$1" = index ]; then
            [ -s "data/catalog/$s/units.parquet" ] && [ -s "data/catalog/$s/tokens/units.parquet" ] &&
                [ -s "data/catalog/$s/layers.parquet" ] && [ -s "data/catalog/$s/manifest.json" ]
        else
            [ "$(ls "data/catalog/$s/mlp_neurons/$1"/L*.parquet 2> /dev/null | wc -l)" -ge "$n" ]
        fi
    }
    read -ra groups <<< "$(acts_groups_plan "$n" "$mlp_w" "$sparse" "$has_dn" "$layer_mb" "$non_layer_mb" "$VRAM_GB" "$firings_non_layer_mb" "$sum_ov" "$sum_k" "$sum_q" "$sum_qk" "$gated")"
    drivers_lpg="$(drivers_groups_plan "$n" "$mlp_w" "$sparse" "$has_dn" "$layer_mb" "$non_layer_mb" "$VRAM_GB")"
    drivers_groups=("0-$((n - 1))")
    [ "$drivers_lpg" -lt "$n" ] && read -ra drivers_groups <<< "$(groups_of "$n" "$drivers_lpg")"
    fgroups=("0-$((n - 1))")
    if [ -n "${FIRINGS_LAYERS:-}" ]; then
        read -ra fgroups <<< "$(groups_of "$n" "$FIRINGS_LAYERS")"
    elif [ "$plan_fg_lpg" -lt "$n" ]; then
        read -ra fgroups <<< "$(groups_of "$n" "$plan_fg_lpg")"
    fi
    fused_groups=("0-$((n - 1))")
    if [ "$plan_fused_lpg" -lt "$n" ]; then
        read -ra fused_groups <<< "$(groups_of "$n" "$plan_fused_lpg")"
    fi
    firings_offload=()
    ov_offload=()
    causal_offload=()
    if [ -n "${OFFLOAD:-}" ]; then
        if [ "$OFFLOAD" -lt "$n" ]; then
            firings_offload=(--offload "$OFFLOAD")
            causal_offload=(--offload "$OFFLOAD")
        fi
    else
        if [ "$d" -ge 5120 ] && [ "$n" -ge 60 ]; then
            firings_work_gb=24
        elif [ "$sparse" = 1 ] || [ "$d" -ge 5120 ]; then
            firings_work_gb=18
        else
            firings_work_gb=14
        fi
        auto_firings_offload="$(compute_offload "$VRAM_GB" "$n" "$layer_mb" "$firings_non_layer_mb" "$firings_work_gb")"
        auto_causal_offload="$(compute_offload "$VRAM_GB" "$n" "$layer_mb" "$non_layer_mb" 8)"
        [ -n "$auto_firings_offload" ] && firings_offload=(--offload "$auto_firings_offload")
        [ -n "$auto_causal_offload" ] && causal_offload=(--offload "$auto_causal_offload")
    fi
    if [ -n "${OV_OFFLOAD:-}" ]; then
        [ "$OV_OFFLOAD" -lt "$n" ] && ov_offload=(--offload "$OV_OFFLOAD")
    else
        ov_offload=("${firings_offload[@]}")
    fi
    if [ -n "${SOURCE_BATCH:-}" ]; then
        src_batch="$SOURCE_BATCH"
    elif [ "$VRAM_GB" -lt 100 ] && { [ "$sparse" = 1 ] || { [ "$n" -ge 60 ] && [ "$d" -ge 5120 ]; }; }; then
        src_batch=8
    elif [ "$VRAM_GB" -ge 70 ] && [ "$sparse" = 0 ] && [ "$d" -le 2048 ]; then
        src_batch=64
    elif [ "$VRAM_GB" -ge 48 ]; then
        if [ "$sparse" = 1 ] || { [ "$d" -ge 4096 ] && [ "$VRAM_GB" -lt 100 ]; }; then
            src_batch=16
        else
            src_batch=32
        fi
    else
        src_batch=8
    fi
    echo "$(date '+%F %T') model $m (fam=$fam acts=$ACTS_BATCH drivers=$DRIVERS_BATCH firings=$FIRINGS_BATCH src=$src_batch firings_offload=${firings_offload[1]:-none} causal_offload=${causal_offload[1]:-none} agroups=${#groups[@]} dgroups=${#drivers_groups[@]} fgroups=${#fgroups[@]} fused_groups=${#fused_groups[@]})"
    if [ "${APPEND-}" = qk ]; then  # QK neurons into a released catalog, and the tables that gain their columns
        { [ "$released" = released ] && [ "$qk" = 1 ]; } ||
            { echo "$(date '+%F %T') SKIPPED $m: APPEND=qk takes a released catalog with QK neurons"; continue; }
        run "acts_qk_$s" "$m" python scripts/pipeline/activations.py --site qk --batch-docs "$ACTS_BATCH" --table-workers "$TABLE_WORKERS" || { failed=1; continue; }
        up "acts_qk_$s" "$m" --tables acts
        if [ "${#fused_groups[@]}" -gt 1 ]; then
            for fg in "${fused_groups[@]}"; do
                run "firings_qk_${s}_L$fg" "$m" python scripts/pipeline/firings.py --parts qk --layers "$fg" --batch-docs "$FIRINGS_BATCH" \
                    --source-batch "$src_batch" --save-minutes 0 "${ov_offload[@]}" || { failed=1; continue 2; }
                run "firings_ov_through_${s}_L$fg" "$m" python scripts/pipeline/firings.py --parts ov_through --layers "$fg" \
                    --batch-docs "$FIRINGS_BATCH" "${ov_offload[@]}" || { failed=1; continue 2; }
            done
        else
            run "firings_qk_$s" "$m" python scripts/pipeline/firings.py --parts qk --batch-docs "$FIRINGS_BATCH" \
                --source-batch "$src_batch" "${ov_offload[@]}" || { failed=1; continue; }
            run "firings_ov_through_$s" "$m" python scripts/pipeline/firings.py --parts ov_through \
                --batch-docs "$FIRINGS_BATCH" "${ov_offload[@]}" || { failed=1; continue; }
        fi
        up "firings_qk_$s" "$m" --tables firings
        run "drivers_qk_$s" "$m" python scripts/pipeline/drivers.py --batch "$DRIVERS_BATCH" --only qk &&
            up "drivers_qk_$s" "$m" --tables drivers || failed=1
        run "reads_qk_$s" "$m" python scripts/pipeline/reads.py --parts qk && up "reads_qk_$s" "$m" --tables reads || failed=1
        run "edges_qk_$s" "$m" python scripts/pipeline/edges.py --site qk || failed=1
        if [ "$UPLOAD" = 1 ] && [ "${#model_up_markers[@]}" -gt 0 ]; then
            wait_markers "${model_up_markers[@]}"
        fi
        if run "index_qk_$s" "$m" python scripts/pipeline/index.py && have index; then
            up "index_qk_$s" "$m" --tables index
        else
            failed=1
        fi
        if [ "${DROP:-0}" = 1 ]; then
            wait_markers "${model_up_markers[@]}"
            if hf cache rm -y "model/$m" > /dev/null 2>&1; then
                echo "$(date '+%F %T') dropped $m from the cache"
            fi
        fi
        continue
    fi
    if [ "${APPEND-}" = kq ]; then  # K and Q neurons (and synthetic OV when ungated) into a released catalog
        { [ "$released" = released ] && { [ "$kq" = 1 ] || [ "$ungated_attn" = 1 ]; }; } ||
            { echo "$(date '+%F %T') SKIPPED $m: APPEND=kq takes a released catalog with softmax attention"; continue; }
        basis_sides=()
        basis_lenses=()
        [ "$kq_fit" = 1 ] && { basis_sides+=(k q); basis_lenses+=(kq); }
        [ "$ungated_attn" = 1 ] && { basis_sides+=(ov); basis_lenses+=(ov); }
        if [ "${#basis_sides[@]}" -gt 0 ]; then
            sides_csv="$(IFS=,; echo "${basis_sides[*]}")"
            lenses_csv="$(IFS=,; echo "${basis_lenses[*]}")"
            run "kq_basis_$s" "$m" python scripts/pipeline/fit_bases.py --sides "$sides_csv" --batch-docs "$ACTS_BATCH" || { failed=1; continue; }
            up "kq_basis_$s" "$m" --lenses "$lenses_csv"
        fi
        sites_list=()
        [ "$kq" = 1 ] && sites_list+=(k q)
        [ "$ungated_attn" = 1 ] && sites_list+=(ov)
        sites_csv="$(IFS=,; echo "${sites_list[*]}")"
        run "acts_kq_$s" "$m" python scripts/pipeline/activations.py --site "$sites_csv" --batch-docs "$ACTS_BATCH" --table-workers "$TABLE_WORKERS" || { failed=1; continue; }
        up "acts_kq_$s" "$m" --tables acts
        kq_fparts=()
        [ "$ungated_attn" = 1 ] && kq_fparts+=(ov)
        [ "$kq" = 1 ] && kq_fparts+=(kq)
        if [ "${#kq_fparts[@]}" -gt 0 ]; then
            kq_fparts_csv="$(IFS=,; echo "${kq_fparts[*]}")"
            kq_ftag="$(IFS=_; echo "${kq_fparts[*]}")"
            if [ "${#fused_groups[@]}" -gt 1 ]; then
                for fg in "${fused_groups[@]}"; do
                    run "firings_${kq_ftag}_${s}_L$fg" "$m" python scripts/pipeline/firings.py --parts "$kq_fparts_csv" --layers "$fg" --batch-docs "$FIRINGS_BATCH" \
                        --source-batch "$src_batch" --save-minutes 0 "${ov_offload[@]}" || { failed=1; continue 2; }
                done
            else
                run "firings_${kq_ftag}_$s" "$m" python scripts/pipeline/firings.py --parts "$kq_fparts_csv" --batch-docs "$FIRINGS_BATCH" \
                    --source-batch "$src_batch" "${ov_offload[@]}" || { failed=1; continue; }
            fi
        fi
        if [ "$gated" = 1 ] && [ "$kq" = 1 ] && [ "$ungated_attn" = 0 ]; then
            if [ "${#fused_groups[@]}" -gt 1 ]; then
                for fg in "${fused_groups[@]}"; do
                    run "firings_ov_through_${s}_L$fg" "$m" python scripts/pipeline/firings.py --parts ov_through --layers "$fg" \
                        --batch-docs "$FIRINGS_BATCH" "${ov_offload[@]}" || { failed=1; continue 2; }
                done
            else
                run "firings_ov_through_$s" "$m" python scripts/pipeline/firings.py --parts ov_through \
                    --batch-docs "$FIRINGS_BATCH" "${ov_offload[@]}" || { failed=1; continue; }
            fi
        fi
        up "firings_kq_$s" "$m" --tables firings
        only_drv="$(if [ "$kq" = 1 ] && [ "$ungated_attn" = 1 ]; then echo synthetic; elif [ "$kq" = 1 ]; then echo kq; else echo ov; fi)"
        run "drivers_kq_$s" "$m" python scripts/pipeline/drivers.py --batch "$DRIVERS_BATCH" --only "$only_drv" &&
            up "drivers_kq_$s" "$m" --tables drivers || failed=1
        run "reads_kq_$s" "$m" python scripts/pipeline/reads.py --parts "$sites_csv" && up "reads_kq_$s" "$m" --tables reads || failed=1
        edge_append=()
        [ "$ungated_attn" = 1 ] && edge_append+=(ov)
        [ "$kq" = 1 ] && edge_append+=(kq)
        if [ "${#edge_append[@]}" -gt 0 ]; then
            run "edges_kq_$s" "$m" python scripts/pipeline/edges.py --site "$(IFS=,; echo "${edge_append[*]}")" || failed=1
        fi
        if [ "$UPLOAD" = 1 ] && [ "${#model_up_markers[@]}" -gt 0 ]; then
            wait_markers "${model_up_markers[@]}"
        fi
        if run "index_kq_$s" "$m" python scripts/pipeline/index.py && have index; then
            up "index_kq_$s" "$m" --tables index
        else
            failed=1
        fi
        if [ "${DROP:-0}" = 1 ]; then
            wait_markers "${model_up_markers[@]}"
            if hf cache rm -y "model/$m" > /dev/null 2>&1; then
                echo "$(date '+%F %T') dropped $m from the cache"
            fi
        fi
        continue
    fi
    # 19 before 06: fitting the synthetic K/Q/OV bases first lets 06 collect mlp + heads + ov/qk/k/q in ONE pass!
    had_basis=0
    basis_sides=()
    basis_lenses=()
    [ "$kq_fit" = 1 ] && { basis_sides+=(k q); basis_lenses+=(kq); }
    [ "$ungated_attn" = 1 ] && { basis_sides+=(ov); basis_lenses+=(ov); }
    if [ "${#basis_sides[@]}" -gt 0 ]; then
        had_basis=1
        sides_csv="$(IFS=,; echo "${basis_sides[*]}")"
        lenses_csv="$(IFS=,; echo "${basis_lenses[*]}")"
        run "kq_basis_$s" "$m" python scripts/pipeline/fit_bases.py --sides "$sides_csv" --batch-docs "$ACTS_BATCH" || { failed=1; continue; }
        up "kq_basis_$s" "$m" --lenses "$lenses_csv"
    fi
    extra_sites=()
    [ "$has_ov" = 1 ] && extra_sites+=(ov)
    [ "$qk" = 1 ] && extra_sites+=(qk)
    [ "$kq" = 1 ] && extra_sites+=(k q)
    # 06: the heads' statistics (a released catalog's MLP neurons stay), or every unit fused into one forward pass
    if [ "$released" = released ]; then
        [ -e "data/acts/$s.pt" ] || { run "acts_heads_$s" "$m" python scripts/pipeline/activations.py --batch-docs "$ACTS_BATCH" --table-workers "$TABLE_WORKERS" --layers 0-0 &&
            up_table "acts_heads_$s" "$m" --tables acts; } || { failed=1; continue; }
        if [ "${#extra_sites[@]}" -gt 0 ]; then
            sites_csv="$(IFS=,; echo "${extra_sites[*]}")"
            sites_tag="$(IFS=_; echo "${extra_sites[*]}")"
            run "acts_${sites_tag}_$s" "$m" python scripts/pipeline/activations.py --site "$sites_csv" --batch-docs "$ACTS_BATCH" --table-workers "$TABLE_WORKERS" || { failed=1; continue; }
            up_table "acts_${sites_tag}_$s" "$m" --tables acts
        fi
    elif [ "$sparse" = 1 ]; then
        ok=1
        for gi in "${!groups[@]}"; do
            g="${groups[$gi]}"
            if [ "$gi" = 0 ] && [ "${#extra_sites[@]}" -gt 0 ]; then
                all_sites=(mlp "${extra_sites[@]}")
                sites_csv="$(IFS=,; echo "${all_sites[*]}")"
                run "acts_${s}_L$g" "$m" python scripts/pipeline/activations.py --site "$sites_csv" --mlp-layers "$g" --batch-docs "$ACTS_BATCH" --table-workers "$TABLE_WORKERS" || { ok=0; break; }
            else
                run "acts_${s}_L$g" "$m" python scripts/pipeline/activations.py --batch-docs "$ACTS_BATCH" --table-workers "$TABLE_WORKERS" --layers "$g" || { ok=0; break; }
            fi
        done
        [ $ok = 1 ] || { failed=1; continue; }
        up_table "acts_$s" "$m" --tables acts,docs
    else
        all_sites=(mlp "${extra_sites[@]}")
        sites_csv="$(IFS=,; echo "${all_sites[*]}")"
        run "acts_$s" "$m" python scripts/pipeline/activations.py --site "$sites_csv" --batch-docs "$ACTS_BATCH" --table-workers "$TABLE_WORKERS" || { failed=1; continue; }
        up_table "acts_$s" "$m" --tables acts,docs
    fi
    # 17: MLP firings (with folded sources + graph context shards), then ONE fused pass for heads + ov + qk + kq
    ok=1
    if [ "${#fgroups[@]}" -gt 1 ]; then
        for g in "${fgroups[@]}"; do
            run "firings_${s}_L$g" "$m" python scripts/pipeline/firings.py --parts mlp --layers "$g" --batch-docs "$FIRINGS_BATCH" \
                --save-minutes 0 "${firings_offload[@]}" || { ok=0; break; }
        done
    else
        run "firings_mlp_$s" "$m" python scripts/pipeline/firings.py --parts mlp --batch-docs "$FIRINGS_BATCH" \
            --save-minutes "${FIRINGS_SAVE_MINUTES:-30}" "${firings_offload[@]}" || ok=0
    fi
    if [ "$sparse" = 1 ] && [ $ok = 1 ]; then
        run "firings_${s}_experts" "$m" python scripts/pipeline/firings.py --parts experts --batch-docs "$FIRINGS_BATCH" \
            --save-minutes 0 "${firings_offload[@]}" || ok=0
    fi
    fused_extra=()
    [ "$has_ov" = 1 ] && fused_extra+=(ov)
    [ "$qk" = 1 ] && fused_extra+=(qk)
    [ "$kq" = 1 ] && fused_extra+=(kq)
    fused_parts=(heads "${fused_extra[@]}")
    fused_csv="$(IFS=,; echo "${fused_parts[*]}")"
    if [ $ok = 1 ]; then
        if [ "${#fused_groups[@]}" -gt 1 ] && [ "${#fused_extra[@]}" -gt 0 ]; then
            fused_extra_csv="$(IFS=,; echo "${fused_extra[*]}")"
            for gi in "${!fused_groups[@]}"; do
                fg="${fused_groups[$gi]}"
                g_parts="$fused_extra_csv"
                [ "$gi" = 0 ] && g_parts="heads,$fused_extra_csv"
                run "firings_fused_${s}_L$fg" "$m" python scripts/pipeline/firings.py --parts "$g_parts" --layers "$fg" \
                    --batch-docs "$FIRINGS_BATCH" --source-batch "$src_batch" --save-minutes 0 "${ov_offload[@]}" || { ok=0; break; }
            done
        else
            run "firings_fused_$s" "$m" python scripts/pipeline/firings.py --parts "$fused_csv" \
                --batch-docs "$FIRINGS_BATCH" --source-batch "$src_batch" --save-minutes "${FIRINGS_SAVE_MINUTES:-30}" "${ov_offload[@]}" || ok=0
        fi
    fi
    [ $ok = 1 ] || { failed=1; continue; }
    up_table "firings_$s" "$m" --tables firings
    # 07: exact drivers (lens-free: a released catalog's stay; a gated or synthetic-OV model's OV neurons and a sparse
    # model's experts ride the heads group)
    ok=1
    if [ "$FRESH" != 1 ] && have drivers; then
        { [ "$has_ov" = 1 ] || [ "$sparse" = 1 ] || [ "$kq" = 1 ]; } &&
            { run "drivers_heads_$s" "$m" python scripts/pipeline/drivers.py --batch "$DRIVERS_BATCH" --layers 0-0 || ok=0; }
    else
        for g in "${drivers_groups[@]}"; do
            tag="drivers_$s"; [ "${#drivers_groups[@]}" -gt 1 ] && tag="drivers_${s}_L$g"
            run "$tag" "$m" python scripts/pipeline/drivers.py --batch "$DRIVERS_BATCH" --layers "$g" || { ok=0; break; }
        done
    fi
    [ $ok = 1 ] || { failed=1; continue; }
    up_table "drivers_$s" "$m" --tables drivers
    model_ok=1
    run "reads_$s" "$m" python scripts/pipeline/reads.py && up_table "reads_$s" "$m" --tables reads || { failed=1; model_ok=0; }
    run "reads_at_firings_$s" "$m" python scripts/checks/reads_at_firings.py || { failed=1; model_ok=0; }
    run "tokens_$s" "$m" python scripts/pipeline/tokens.py && up_table "tokens_$s" "$m" --tables tokens || { failed=1; model_ok=0; }
    edge_sites=()
    need_mlp_edges=0
    if [ "$FRESH" = 1 ] || ! have edges; then
        need_mlp_edges=1
        edge_sites+=(mlp)
    fi
    [ "$has_ov" = 1 ] && edge_sites+=(ov)
    [ "$qk" = 1 ] && edge_sites+=(qk)
    [ "$kq" = 1 ] && edge_sites+=(kq)
    [ "$sparse" = 1 ] && edge_sites+=(experts)
    if [ "${#edge_sites[@]}" -gt 0 ]; then
        edge_csv="$(IFS=,; echo "${edge_sites[*]}")"
        run "edges_$s" "$m" python scripts/pipeline/edges.py --site "$edge_csv" || { failed=1; model_ok=0; }
    fi
    # Coalesce graph/*_L*.parquet -> graph/L*.parquet, build units.parquet + tokens/units.parquet, refresh metadata.
    # Wait for prior background uploads before coalescing unlinks per-stage graph shards (no-op under FRESH=1).
    if [ "$UPLOAD" = 1 ] && [ "$FRESH" != 1 ] && [ "${#model_up_markers[@]}" -gt 0 ]; then
        wait_markers "${model_up_markers[@]}"
    fi
    if run "index_$s" "$m" python scripts/pipeline/index.py && have index; then
        up_table "index_$s" "$m" --tables index
    else
        failed=1; model_ok=0
    fi
    if { [ "$need_mlp_edges" = 1 ] || [ "$FRESH" = 1 ]; } && [ -e "logs/edges_$s.done" ]; then
        { run "edges_context_$s" "$m" python scripts/checks/edges_in_context.py measure "${firings_offload[@]}" &&
            run "edges_context_score_$s" "$m" python scripts/checks/edges_in_context.py score; } || { failed=1; model_ok=0; }
    fi
    causal_flags=()
    if [ "$VRAM_GB" -le 28 ] || { [ "$VRAM_GB" -lt 100 ] && { [ "$sparse" = 1 ] || { [ "$n" -ge 60 ] && [ "$d" -ge 5120 ]; }; }; }; then
        causal_flags=(--cond-batch 4 --ctx-batch 16)
    elif [ "$VRAM_GB" -le 48 ] && { [ "$vocab_size" -ge 200000 ] || [ "$VRAM_GB" -le 44 ]; }; then
        causal_flags=(--cond-batch 8 --ctx-batch 32)
    elif [ "$VRAM_GB" -ge 70 ] && [ "$sparse" = 0 ] && [ "$d" -le 2560 ]; then
        causal_flags=(--cond-batch 64 --ctx-batch 128)
    fi
    { [ "$FRESH" != 1 ] && [ -e "data/causal/$s-causal.pt" ]; } || run "causal_$s" "$m" python scripts/checks/causal_lens.py measure "${causal_flags[@]}" "${causal_offload[@]}" || { failed=1; model_ok=0; }
    if [ -e "data/causal/$s-causal.pt" ]; then
        run "causal_score_$s" "$m" python scripts/checks/causal_lens.py score --device cuda &&
            up_table "files_$s" "$m" --tables files || { failed=1; model_ok=0; }
    fi
    if [ "${MEDIA:-0}" = 1 ] && [[ "$s" == gemma-4-12b* ]]; then
        run "media_image_$s" "$m" python scripts/pipeline/media/activations.py --device cuda --modalities image || { failed=1; model_ok=0; }
        run "media_audio_$s" "$m" python scripts/pipeline/media/activations.py --device cuda --modalities audio || { failed=1; model_ok=0; }
        run "media_crossmodal_$s" "$m" python scripts/checks/crossmodal.py || { failed=1; model_ok=0; }
        run "media_tables_$s" "$m" python scripts/pipeline/media/tables.py &&
            up_table "media_tables_$s" "$m" --tables image,audio,media || { failed=1; model_ok=0; }
    fi
    # All local lens-consuming stages are done; under DROP=1, free data/fits/<model> as soon as upload_lenses finishes
    # (do not hold ~100-250 GB of fit files waiting on upload_all).
    if [ "${DROP:-0}" = 1 ] && [ "$had_fit" = 1 ] && [ "$model_ok" = 1 ]; then
        if [ "$UPLOAD" != 1 ] || [ -e "logs/upload_lenses_$s.done" ]; then
            drop_model_fits "$s"
            echo "$(date '+%F %T') dropped local fits for $m"
        elif [ -n "$lenses_up_marker" ]; then
            (
                wait_markers "$lenses_up_marker"
                if [ -e "logs/upload_lenses_$s.done" ]; then
                    drop_model_fits "$s"
                    echo "$(date '+%F %T') dropped local fits for $m (after upload_lenses)"
                fi
            ) &
        fi
    fi
    if [ "$UPLOAD" = 1 ] && [ "$model_ok" = 1 ]; then  # the whole catalog to its home, then (DROP=1) this machine's copy gone
        prior_markers=("${model_up_markers[@]}")
        all_marker="logs/upload_active/$$_${RANDOM}_all_$s"
        echo "pending" > "$all_marker"
        (
            export CUDA_VISIBLE_DEVICES=""
            trap 'rm -f "$all_marker"' EXIT
            echo "${BASHPID:-$$}" > "$all_marker"
            wait_markers "${prior_markers[@]}"
            flock 9
            if run "upload_all_$s" "$m" python scripts/release/publish.py --tables all; then
                if [ "${DROP:-0}" = 1 ] && [ "$model_ok" = 1 ]; then
                    drop_model_artifacts "$m" "$s" "$had_fit" "$had_basis"
                fi
            fi
        ) 9> "logs/upload_catalog_${CUR_FAM}.lock" &
    elif [ "${DROP:-0}" = 1 ] && [ "$model_ok" = 1 ]; then
        drop_model_artifacts "$m" "$s" "$had_fit" "$had_basis"
    fi
done
if [ "$NO_WAIT_UPLOADS" != 1 ]; then
    wait
fi
echo "$(date '+%F %T') QUEUE DONE$([ $failed = 0 ] || echo ', with failures')"
exit $failed
