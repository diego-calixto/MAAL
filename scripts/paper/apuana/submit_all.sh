#!/bin/bash
# Apuana (CIn/UFPE): submit the whole protocol-v2 run with ONE command, from the login node:
#
#     bash ~/MAAL/scripts/paper/apuana/submit_all.sh
#
# It submits a chain of Slurm jobs that runs to the end without further action:
#   1. smoke    (1 GPU, ~1 h)  every model trains 1 epoch and is evaluated in smoke mode; if it fails,
#                               the rest of the chain is cancelled by Slurm (nothing is wasted);
#   2. train    (array, 1 GPU per task)  7 models x 5 folds, protocol v2 (train_protocol_v2.py);
#   3. eval     (array, 1 GPU per task)  the same 35 (model, fold) pairs (eval_faithfulness.py);
#   3b. external (array, 1 GPU per task) the 35 fold models on the external set $EXT_DIR (DeepCrack),
#                after step 3; skipped with EXT_DIR=none or if the folder is missing (warning);
#   4. finalize (CPU)   paper tables + compute-cost tables + one .tar.gz in $RESULTS_HOME.
# Preemption: every job has --requeue; training resumes from last.pt (exact resume), evaluation resumes
# from the per-image CSVs. Running this script again only submits what has not finished yet
# (it is safe to run it again after a failure, a timeout or a cancelled job).
#
# Options (environment variables; defaults in config.sh):
#   GPU_SET=a100|big|any   which GPUs (default a100)        SKIP_SMOKE=1   skip step 1
#   PARTITION=short-complex                                   MAX_PARALLEL=4 at most 4 tasks at once
#   DRY_RUN=1              print the sbatch commands only     FORCE=1        submit even if jobs are queued
set -euo pipefail

REPO=${REPO:-$HOME/MAAL}
A="$REPO/scripts/paper/apuana"
source "$A/config.sh"

die() { echo "ERROR: $*" >&2; exit 1; }
DRY_RUN=${DRY_RUN:-0}
command -v sbatch >/dev/null 2>&1 || [[ "$DRY_RUN" == "1" ]] || die "sbatch not found: run this on the login node (slurm-client1/2)."

# ---------------------------------------------------------------- checks before submitting anything
if grep -l $'\r' "$A"/*.sh >/dev/null 2>&1; then
    die "Windows line endings in $A/*.sh. Fix with:  sed -i 's/\r\$//' $A/*.sh"
fi
[[ -f "$VENV/bin/activate" ]] || die "virtual environment not found: $VENV (create it or set VENV=...)"
[[ -d "$DATASET_DIR/Positive/images" && -d "$DATASET_DIR/Negative/images" ]] \
    || die "dataset not found in $DATASET_DIR (expected Positive/images and Negative/images)"
for f in scripts/paper/train_protocol_v2.py scripts/paper/eval_faithfulness.py scripts/paper/make_paper_tables.py \
         scripts/paper/summarize_compute.py src/models/maal_scaled.py; do
    [[ -f "$REPO/$f" ]] || die "missing $REPO/$f: copy the updated code to the cluster first"
done
grep -q "resuming after epoch" "$REPO/scripts/paper/train_protocol_v2.py" \
    || die "$REPO/scripts/paper/train_protocol_v2.py is an old version (no resume): copy the updated code"
if ! ls "${TORCH_HOME:-$HOME/.cache/torch}"/hub/checkpoints/resnet50-*.pth >/dev/null 2>&1; then
    echo "WARNING: ResNet-50 ImageNet weights not in the cache; run preflight.sh first (compute nodes may have no internet)."
fi
if [[ "${FORCE:-0}" != "1" ]] && command -v squeue >/dev/null 2>&1; then
    if squeue -u "$USER" -h -o "%j" | grep -q '^maal_v2_'; then
        squeue -u "$USER" -o "%.18i %.16j %.10T %.10M %R" | grep -E 'JOBID|maal_v2_' || true
        die "maal_v2 jobs are already queued or running (above). Wait, cancel them (scancel), or use FORCE=1."
    fi
fi

# ---------------------------------------------------------------- GPU nodes to avoid
exclude_list() {
    [[ "$GPU_SET" == "any" ]] && return 0
    local info typed
    info=$(sinfo -N -h -o "%N %G" 2>/dev/null | sort -u || true)
    typed=$(grep -ciE 'gpu:[a-z]' <<<"$info" || true)
    if [[ -n "$info" && "$typed" -gt 0 ]]; then        # GRES names the GPU model: decide per node
        awk -v set="$GPU_SET" '{ g = tolower($2); keep = 0
                 if (set == "a100") keep = (g ~ /a100/)
                 else if (set == "big") keep = (g ~ /gpu/ && g !~ /3090/)
                 if (!keep) print $1 }' <<<"$info" | sort -u | paste -sd, -
    else                                               # documented layout of the Apuana nodes
        case "$GPU_SET" in
            a100) echo "cluster-node[1-5],cluster-node8,cluster-node10" ;;
            big)  echo "cluster-node[1-5]" ;;
        esac
    fi
}
EXCLUDE=${EXCLUDE:-$(exclude_list)}
EXC=()
[[ -n "$EXCLUDE" && "$EXCLUDE" != "none" ]] && EXC=(--exclude="$EXCLUDE")

# ---------------------------------------------------------------- what is left to do
N_TASKS=$(( ${#MODELS[@]} * N_FOLDS ))
DO_EXT=0
if [[ "$EXT_DIR" != "none" ]]; then
    if [[ -d "$EXT_DIR/Positive/images" ]]; then DO_EXT=1
    else echo "WARNING: external set not found in $EXT_DIR: the $EXT_NAME evaluation is NOT submitted (run scripts/paper/apuana/prepare_deepcrack.sh, then this script again)."; fi
fi
train_todo=(); eval_todo=(); ext_todo=()
for i in $(seq 0 $((N_TASKS - 1))); do
    m=${MODELS[$((i / N_FOLDS))]}; e=${EXPERIMENTS[$((i / N_FOLDS))]}; k=$((i % N_FOLDS))
    [[ -f "$WORK/protocol_v2/$m/checkpoints/fold_$k/fold_summary.json" ]] || train_todo+=("$i")
    [[ -f "$WORK/paper_faithfulness/$RUN_ID/$e/fold_$k/DONE" ]] || eval_todo+=("$i")
    if [[ "$DO_EXT" == "1" && ! -f "$WORK/paper_faithfulness/$RUN_ID/external_$EXT_NAME/$e/fold_$k/DONE" ]]; then
        ext_todo+=("$i")
    fi
done
join() { local IFS=,; echo "$*"; }
throttle=""; [[ -n "$MAX_PARALLEL" ]] && throttle="%$MAX_PARALLEL"

mkdir -p "$WORK/logs"
echo "REPO=$REPO"; echo "VENV=$VENV"; echo "DATASET_DIR=$DATASET_DIR"; echo "RAW_DIR=${RAW_DIR:-<none>}"
echo "WORK=$WORK  (results)"; echo "RUN_ID=$RUN_ID  SEED=$SEED  PARTITION=$PARTITION  GPU_SET=$GPU_SET"
echo "exclude=${EXCLUDE:-<none>}"
echo "training tasks left: ${#train_todo[@]} / $N_TASKS    evaluation tasks left: ${#eval_todo[@]} / $N_TASKS"
[[ "$DO_EXT" == "1" ]] && echo "external ($EXT_NAME, $EXT_DIR) tasks left: ${#ext_todo[@]} / $N_TASKS"

submit() {   # prints the job id
    if [[ "$DRY_RUN" == "1" ]]; then
        echo "sbatch $*" >&2; echo "DRY$RANDOM"
    else
        sbatch --parsable "$@" | cut -d';' -f1
    fi
}
COMMON=(-p "$PARTITION" --export=ALL ${EXC[@]+"${EXC[@]}"})
GPU_TRAIN=(--gpus=1 -c "$TRAIN_CPUS" --mem="$TRAIN_MEM")
GPU_EVAL=(--gpus=1 -c "$EVAL_CPUS" --mem="$EVAL_MEM")

JS=""; JT=""; JE=""
if [[ ${#train_todo[@]} -gt 0 && "${SKIP_SMOKE:-0}" != "1" ]]; then
    JS=$(submit "${COMMON[@]}" "${GPU_TRAIN[@]}" --time="$SMOKE_TIME" \
         -o "$WORK/logs/smoke_%j.out" "$A/job_smoke.sh")
    echo "smoke    job $JS"
fi
if [[ ${#train_todo[@]} -gt 0 ]]; then
    DEP=(); [[ -n "$JS" ]] && DEP=(--dependency="afterok:$JS" --kill-on-invalid-dep=yes)
    JT=$(submit "${COMMON[@]}" "${GPU_TRAIN[@]}" --time="$TRAIN_TIME" ${DEP[@]+"${DEP[@]}"} \
         --array="$(join "${train_todo[@]}")$throttle" -o "$WORK/logs/train_%A_%a.out" "$A/job_train.sh")
    echo "train    job $JT  (array $(join "${train_todo[@]}"))"
fi
if [[ ${#eval_todo[@]} -gt 0 ]]; then
    D=""
    [[ -n "$JS" ]] && D="afterok:$JS"
    [[ -n "$JT" ]] && D="${D:+$D,}afterany:$JT"
    DEP=(); [[ -n "$D" ]] && DEP=(--dependency="$D" --kill-on-invalid-dep=yes)
    JE=$(submit "${COMMON[@]}" "${GPU_EVAL[@]}" --time="$EVAL_TIME" ${DEP[@]+"${DEP[@]}"} \
         --array="$(join "${eval_todo[@]}")$throttle" -o "$WORK/logs/eval_%A_%a.out" "$A/job_eval.sh")
    echo "eval     job $JE  (array $(join "${eval_todo[@]}"))"
fi
JX=""
if [[ ${#ext_todo[@]} -gt 0 ]]; then      # after the main evaluation, so the paper's main results come first
    D=""
    [[ -n "$JS" ]] && D="afterok:$JS"
    [[ -n "$JT" ]] && D="${D:+$D,}afterany:$JT"
    [[ -n "$JE" ]] && D="${D:+$D,}afterany:$JE"
    DEP=(); [[ -n "$D" ]] && DEP=(--dependency="$D" --kill-on-invalid-dep=yes)
    JX=$(submit "${COMMON[@]}" "${GPU_EVAL[@]}" --time="$EVAL_TIME" ${DEP[@]+"${DEP[@]}"} \
         --array="$(join "${ext_todo[@]}")$throttle" -o "$WORK/logs/ext_%A_%a.out" "$A/job_eval_ext.sh")
    echo "external job $JX  (array $(join "${ext_todo[@]}"))"
fi
LAST=${JX:-${JE:-${JT:-$JS}}}
DEP=(); [[ -n "$LAST" ]] && DEP=(--dependency="afterany:$LAST")
JF=$(submit -p "$CPU_PARTITION" --export=ALL -c 4 --mem=16G --time=04:00:00 ${DEP[@]+"${DEP[@]}"} \
     -o "$WORK/logs/finalize_%j.out" "$A/job_finalize.sh")
echo "finalize job $JF"

{
    echo "$(date '+%F %T') submitted smoke=$JS train=$JT eval=$JE external=$JX finalize=$JF"
    echo "    WORK=$WORK RUN_ID=$RUN_ID SEED=$SEED PARTITION=$PARTITION GPU_SET=$GPU_SET exclude=${EXCLUDE:-none}"
    echo "    train_todo=$(join ${train_todo[@]+"${train_todo[@]}"}) eval_todo=$(join ${eval_todo[@]+"${eval_todo[@]}"}) ext_todo=$(join ${ext_todo[@]+"${ext_todo[@]}"}) EXT_DIR=$EXT_DIR"
} >> "$WORK/logs/submissions.log"

echo
echo "Submitted. Follow with:  bash $A/status.sh"
echo "Logs: $WORK/logs/   Results package (at the end): $RESULTS_HOME/maal_v2_results_<date>.tar.gz"
