#!/bin/bash
# Apuana: protocol-v2 training, one array task per (model, fold): task i -> MODELS[i / 5], fold i % 5.
# Submitted by submit_all.sh (do not sbatch it by hand unless you export the variables of config.sh).
# Same call as scripts/paper/run_train_protocol_v2.sh; only paths and robustness differ:
#   * the trainer saves last.pt every epoch and resumes from it (exact resume, H-017), so a preempted
#     or requeued task continues where it stopped;
#   * a task whose fold_summary.json exists finishes at once;
#   * a crash is retried up to 3 times inside the same job (each retry resumes from last.pt).
#SBATCH --job-name=maal_v2_train
#SBATCH --gpus=1
#SBATCH --requeue
#SBATCH --open-mode=append

set -uo pipefail
source "$REPO/scripts/paper/apuana/config.sh"
source "$REPO/scripts/paper/apuana/job_env.sh"

TASK=${SLURM_ARRAY_TASK_ID:?this job must run as an array task}
MODEL=${MODELS[$((TASK / N_FOLDS))]}
FOLD=$((TASK % N_FOLDS))
FOLD_DIR="$WORK/protocol_v2/$MODEL/checkpoints/fold_$FOLD"
SUMMARY="$FOLD_DIR/fold_summary.json"

job_header "TRAIN model=$MODEL fold=$FOLD"
if [[ -f "$SUMMARY" ]]; then echo "already finished: $SUMMARY"; exit 0; fi

ARGS=(--model "$MODEL" --folds "$FOLD" --dataset-dir "$DATASET_DIR" --out-root "$WORK/protocol_v2" --seed "$SEED")
[[ -n "$RAW_DIR" ]] && ARGS+=(--raw-dir "$RAW_DIR")
[[ -n "${MAX_EPOCHS:-}" ]] && ARGS+=(--max-epochs "$MAX_EPOCHS")   # local smoke test only
# shellcheck disable=SC2206
[[ -n "${TRAIN_EXTRA_ARGS:-}" ]] && ARGS+=($TRAIN_EXTRA_ARGS)       # local smoke test only

mkdir -p "$FOLD_DIR"
pip freeze > "$FOLD_DIR/pip_freeze.txt" 2>/dev/null || true

for attempt in 1 2 3; do
    echo "--- attempt $attempt: $(date)"
    $PY scripts/paper/train_protocol_v2.py "${ARGS[@]}"
    rc=$?
    if [[ -f "$SUMMARY" ]]; then echo "Finish: $(date) | OK"; exit 0; fi
    echo "attempt $attempt ended with exit code $rc and no fold_summary.json"
    sleep 60
done
echo "FAILED: $MODEL fold $FOLD after 3 attempts (log above). Resubmit with: bash scripts/paper/apuana/submit_all.sh"
exit 1
