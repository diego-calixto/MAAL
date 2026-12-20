#!/bin/bash
# Per-image faithfulness / plausibility / sanity evaluation for the MAAL paper.
# One array task per experiment; every task writes into the same RUN_ID folder.
#
# Submit from the repository root on the cluster:
#   sbatch scripts/paper/run_eval_faithfulness.sh
# Smoke test first (2 positives per fold, a few minutes):
#   SMOKE=1 sbatch --array=0 scripts/paper/run_eval_faithfulness.sh
# Resume after a crash/timeout: resubmit with the SAME RUN_ID (finished folds are skipped):
#   RUN_ID=<id printed in the log> sbatch scripts/paper/run_eval_faithfulness.sh
# Array index -> experiment: 0 baseline, 1 Attention, 2 CAM, 3 MAAL, 4 MAAL_V5 (gating), 5 MAAL_F, 6 MAAL_R (MAAL re-trained, seeded).
# Protocol v2 (H-014; checkpoints from scripts/paper/run_train_protocol_v2.sh, inner-validation selection):
#   7 V2_MTLB, 8 V2_CNNAM, 9 V2_CAM, 10 V2_MAAL, 11 V2_MAAL_S, 12 V2_MAAL_G, 13 V2_MAAL_F
#   RUN_ID=<id> sbatch --array=7-13 --dependency=afterok:<train_job_id> scripts/paper/run_eval_faithfulness.sh
# MAAL_F needs its checkpoints first (scripts/paper/run_train_maal_faithful.sh), then e.g.
#   RUN_ID=<same id> sbatch --array=5 --dependency=afterok:<train_job_id> scripts/paper/run_eval_faithfulness.sh
# External (o.o.d.) set, prepared with scripts/paper/prepare_external_dataset.py:
#   EXT_DIR=processed_external_X EXT_NAME=X RUN_ID=<same id> sbatch scripts/paper/run_eval_faithfulness.sh
#
#SBATCH --job-name=maal_faith
#SBATCH -p short-complex
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH -c 16
#SBATCH --array=0-4
#SBATCH --output=job_faith_%A_%a.out
#SBATCH --error=job_faith_%A_%a.err

set -euo pipefail

EXPERIMENTS=(baseline Attention CAM MAAL MAAL_V5 MAAL_F MAAL_R V2_MTLB V2_CNNAM V2_CAM V2_MAAL V2_MAAL_S V2_MAAL_G V2_MAAL_F)
EXP=${EXPERIMENTS[$SLURM_ARRAY_TASK_ID]}

# Same environment as the previous jobs (scripts/run_expG_H_and_eval.sh). Override with VENV=... if needed.
VENV=${VENV:-$HOME/maal}
REPO=${REPO:-$HOME/MAAL}
export RUN_ID=${RUN_ID:-faith_${SLURM_ARRAY_JOB_ID}}

module load Python3.10
source "$VENV/bin/activate"
cd "$REPO"

echo "Start: $(date) | host: $(hostname) | job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | exp: $EXP | run_id: $RUN_ID"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

EXTRA=""
if [[ "${SMOKE:-0}" == "1" ]]; then EXTRA="--smoke-test"; fi
if [[ -n "${EXT_DIR:-}" ]]; then EXTRA="$EXTRA --external-dataset-dir $EXT_DIR --external-name ${EXT_NAME:?set EXT_NAME}"; fi

python scripts/paper/eval_faithfulness.py \
    --experiments "$EXP" \
    --dataset-dir processed_dataset_MTL \
    --resultados-dir resultados_cluster \
    --out-dir resultados_cluster/paper_faithfulness \
    --run-id "$RUN_ID" \
    --steps 10 50 \
    --sanity-images 50 \
    --verify-reference 5 \
    --stage-maps on \
    --stage-steps 10 \
    $EXTRA

echo "Finish: $(date)"
