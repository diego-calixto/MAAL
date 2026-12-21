#!/bin/bash
# Apuana: out-of-distribution evaluation on the external set (default DeepCrack), one array task per
# (model, fold), same map as job_eval.sh (task i -> EXPERIMENTS[i / 5], fold i % 5). Submitted by
# submit_all.sh after the main evaluation. Same arguments as job_eval.sh plus --external-dataset-dir /
# --external-name, i.e. the external mode of scripts/paper/run_eval_faithfulness.sh (EXT_DIR, EXT_NAME):
# every fold model is evaluated on the WHOLE external set; outputs go to
# $WORK/paper_faithfulness/$RUN_ID/external_<name>/<experiment>/fold_<k>/; sanity checks are off in this mode.
#SBATCH --job-name=maal_v2_ext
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
DONE="$WORK/paper_faithfulness/$RUN_ID/external_$EXT_NAME/$EXP/fold_$FOLD/DONE"

job_header "EXTERNAL EVAL ($EXT_NAME) experiment=$EXP fold=$FOLD"
if [[ -f "$DONE" ]]; then echo "already finished: $DONE"; exit 0; fi
if [[ ! -d "$EXT_DIR/Positive/images" ]]; then
    echo "FAILED: external set not found in $EXT_DIR (expected Positive/images)."; exit 1
fi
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
      --stage-steps 10
      --external-dataset-dir "$EXT_DIR"
      --external-name "$EXT_NAME")
# shellcheck disable=SC2206
[[ -n "${EVAL_EXTRA_ARGS:-}" ]] && ARGS+=($EVAL_EXTRA_ARGS)       # local smoke test only

for attempt in 1 2 3; do
    echo "--- attempt $attempt: $(date)"
    $PY scripts/paper/eval_faithfulness.py "${ARGS[@]}"
    rc=$?
    if [[ -f "$DONE" ]]; then echo "Finish: $(date) | OK"; exit 0; fi
    echo "attempt $attempt ended with exit code $rc and no DONE marker; last errors:"
    tail -n 20 "$WORK/paper_faithfulness/$RUN_ID/external_$EXT_NAME/errors.log" 2>/dev/null || true
    sleep 60
done
echo "FAILED: external $EXP fold $FOLD after 3 attempts. Resubmit with: bash scripts/paper/apuana/submit_all.sh"
exit 1
