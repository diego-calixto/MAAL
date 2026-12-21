#!/bin/bash
# Apuana: faithfulness / plausibility / sanity evaluation, one array task per (model, fold),
# same map as job_train.sh (task i -> EXPERIMENTS[i / 5], fold i % 5). Submitted by submit_all.sh.
# Same arguments as scripts/paper/run_eval_faithfulness.sh, plus --sort-df filename: the rows are put in
# filename order (the order of the trainer), so every task writes the same df_index for an image.
# GroupKFold assigns whole source images to folds, so the folds themselves do not depend on the row order.
# Every task writes into the same run folder $WORK/paper_faithfulness/$RUN_ID/<experiment>/fold_<k>/.
#SBATCH --job-name=maal_v2_eval
#SBATCH --gpus=1
#SBATCH --requeue
#SBATCH --open-mode=append

set -uo pipefail
source "$REPO/scripts/paper/apuana/config.sh"
source "$REPO/scripts/paper/apuana/job_env.sh"

TASK=${SLURM_ARRAY_TASK_ID:?this job must run as an array task}
EXP=${EXPERIMENTS[$((TASK / N_FOLDS))]}
MODEL=${MODELS[$((TASK / N_FOLDS))]}
FOLD=$((TASK % N_FOLDS))
CKPT="$WORK/protocol_v2/$MODEL/checkpoints/fold_$FOLD/best.pt"
TRAIN_SUMMARY="$WORK/protocol_v2/$MODEL/checkpoints/fold_$FOLD/fold_summary.json"
DONE="$WORK/paper_faithfulness/$RUN_ID/$EXP/fold_$FOLD/DONE"

job_header "EVAL experiment=$EXP fold=$FOLD"
if [[ -f "$DONE" ]]; then echo "already finished: $DONE"; exit 0; fi
if [[ ! -f "$TRAIN_SUMMARY" || ! -f "$CKPT" ]]; then
    echo "FAILED: training of $MODEL fold $FOLD did not finish ($TRAIN_SUMMARY missing); nothing to evaluate."
    exit 1
fi

ARGS=(--experiments "$EXP" --folds "$FOLD"
      --dataset-dir "$DATASET_DIR"
      --resultados-dir "$WORK"
      --out-dir "$WORK/paper_faithfulness"
      --run-id "$RUN_ID"
      --sort-df filename
      --steps 10 50
      --sanity-images 50
      --verify-reference 5
      --stage-maps on
      --stage-steps 10)
# shellcheck disable=SC2206
[[ -n "${EVAL_EXTRA_ARGS:-}" ]] && ARGS+=($EVAL_EXTRA_ARGS)       # local smoke test only

for attempt in 1 2 3; do
    echo "--- attempt $attempt: $(date)"
    $PY scripts/paper/eval_faithfulness.py "${ARGS[@]}"
    rc=$?
    if [[ -f "$DONE" ]]; then echo "Finish: $(date) | OK"; exit 0; fi
    echo "attempt $attempt ended with exit code $rc and no DONE marker; last errors:"
    tail -n 20 "$WORK/paper_faithfulness/$RUN_ID/errors.log" 2>/dev/null || true
    sleep 60
done
echo "FAILED: $EXP fold $FOLD after 3 attempts. Resubmit with: bash scripts/paper/apuana/submit_all.sh"
exit 1
