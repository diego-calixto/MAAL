#!/bin/bash
# Apuana: smoke test on a GPU node before the real run (submitted first by submit_all.sh; the training
# array starts only if this job succeeds). It checks, on the cluster's own GPU and software:
#   1. every one of the 7 models trains 1 epoch of fold 0 (batch 32, AMP, deterministic) on the GPU;
#   2. the evaluator loads each checkpoint and runs its smoke mode (2 positives / 8 images);
#   3. the table and compute scripts read the outputs.
# Outputs go to $WORK/smoke/ and are never used as results.
#SBATCH --job-name=maal_v2_smoke
#SBATCH --gpus=1
#SBATCH --requeue
#SBATCH --open-mode=append

set -uo pipefail
source "$REPO/scripts/paper/apuana/config.sh"
source "$REPO/scripts/paper/apuana/job_env.sh"

S="$WORK/smoke"
job_header "SMOKE TEST (outputs in $S, never used as results)"
rm -rf "$S"
mkdir -p "$S"
fail=0

echo "### 1/3 training: 1 epoch, fold 0, every model"
for m in "${MODELS[@]}"; do
    echo "--- $m: $(date)"
    # shellcheck disable=SC2086
    $PY scripts/paper/train_protocol_v2.py --model "$m" --folds 0 --dataset-dir "$DATASET_DIR" \
        --out-root "$S/protocol_v2" --seed "$SEED" --max-epochs 1 --timing-images 5 --overwrite \
        ${SMOKE_TRAIN_EXTRA_ARGS:-}
    f="$S/protocol_v2/$m/checkpoints/fold_0/fold_summary.json"
    if [[ ! -f "$f" ]]; then echo "SMOKE FAIL: training $m"; fail=1; continue; fi
    $PY - "$f" <<'EOF' || fail=1
import json, os, sys
c = json.load(open(sys.argv[1]))["compute"]
gb = c.get("peak_gpu_memory_reserved_gb")
print(f"  device={c.get('device')} gpu={c.get('gpu_name')} peak_reserved_GB={gb} "
      f"epoch_s={c.get('mean_train_epoch_seconds')}")
if c.get("device") != "cuda" and os.environ.get("MAAL_ALLOW_CPU") != "1":   # MAAL_ALLOW_CPU: local test only
    print("SMOKE FAIL: the job did not see a GPU (device != cuda)")
    sys.exit(1)
EOF
done

echo "### 2/3 evaluation smoke, fold 0, every model"
# shellcheck disable=SC2086
$PY scripts/paper/eval_faithfulness.py --experiments "${EXPERIMENTS[@]}" --folds 0 \
    --dataset-dir "$DATASET_DIR" --resultados-dir "$S" --out-dir "$S/paper_faithfulness" --run-id smoke \
    --sort-df filename --steps 10 50 --sanity-images 50 --verify-reference 5 --stage-maps on --stage-steps 10 \
    --smoke-test --overwrite ${SMOKE_EVAL_EXTRA_ARGS:-}
for e in "${EXPERIMENTS[@]}"; do
    if [[ -f "$S/paper_faithfulness/smoke_SMOKE/$e/fold_0/DONE" ]]; then echo "  $e: DONE"
    else echo "SMOKE FAIL: evaluation $e"; fail=1; fi
done
if [[ -s "$S/paper_faithfulness/smoke_SMOKE/errors.log" ]]; then
    echo "evaluation errors.log:"; cat "$S/paper_faithfulness/smoke_SMOKE/errors.log"
fi

echo "### 3/3 tables and compute summary (fold 0 only)"
$PY scripts/paper/make_paper_tables.py --run-dir "$S/paper_faithfulness/smoke_SMOKE" \
    --out-dir "$S/tables" --folds 0 || { echo "SMOKE FAIL: make_paper_tables.py"; fail=1; }
$PY scripts/paper/summarize_compute.py --train-root "$S/protocol_v2" \
    --eval-run-dir "$S/paper_faithfulness/smoke_SMOKE" --out-dir "$S/compute" --folds 0 \
    || { echo "SMOKE FAIL: summarize_compute.py"; fail=1; }

if [[ $fail -ne 0 ]]; then
    echo "SMOKE TEST FAILED: $(date). The full run will not start (its jobs are cancelled by Slurm)."
    exit 1
fi
echo "SMOKE TEST PASSED: $(date). The full run starts now."
