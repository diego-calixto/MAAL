#!/bin/bash
# Protocol v2 (H-014): re-train every model of the paper with seeds and a checkpoint chosen on an
# inner validation split of the training folds (scripts/paper/train_protocol_v2.py).
# One array task per (model, fold): task i -> model MODELS[i / 5], fold i % 5  (35 tasks).
#
# Submit from the repository root on the cluster:
#   sbatch scripts/paper/run_train_protocol_v2.sh                      # all 7 models x 5 folds
#   sbatch --array=0-34%4 scripts/paper/run_train_protocol_v2.sh       # at most 4 tasks at a time
#   sbatch --array=30-34 scripts/paper/run_train_protocol_v2.sh        # MAAL-F only (tasks 30-34)
# Smoke test on the cluster (1 epoch, fold 0 of MAAL-S, output kept apart):
#   MAX_EPOCHS=1 OUT_ROOT=resultados_cluster/protocol_v2_smoke sbatch --array=20 scripts/paper/run_train_protocol_v2.sh
# A fold whose fold_summary.json exists is skipped, so a failed/timed-out array can be resubmitted as is.
#
# Task map: 0-4 mtlb | 5-9 cnnam | 10-14 cam | 15-19 maal | 20-24 maal_s | 25-29 maal_g | 30-34 maal_f
# Checkpoints: resultados_cluster/protocol_v2/<model>/checkpoints/fold_<k>/best.pt
#              (evaluator experiments V2_MTLB ... V2_MAAL_F, scripts/paper/run_eval_faithfulness.sh --array=7-13)
#
#SBATCH --job-name=maal_v2
#SBATCH -p short-complex
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH -c 16
#SBATCH --array=0-34
#SBATCH --output=job_v2_%A_%a.out
#SBATCH --error=job_v2_%A_%a.err

set -euo pipefail

MODELS=(mtlb cnnam cam maal maal_s maal_g maal_f)
MODEL=${MODELS[$((SLURM_ARRAY_TASK_ID / 5))]}
FOLD=$((SLURM_ARRAY_TASK_ID % 5))

VENV=${VENV:-$HOME/maal}
REPO=${REPO:-$HOME/MAAL}
SEED=${SEED:-0}
OUT_ROOT=${OUT_ROOT:-resultados_cluster/protocol_v2}
RAW_DIR=${RAW_DIR:-}

module load Python3.10
source "$VENV/bin/activate"
cd "$REPO"

echo "Start: $(date) | host: $(hostname) | job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} | model: $MODEL | fold: $FOLD | seed: $SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv || true
pip freeze > "job_v2_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.pipfreeze.txt" || true

EXTRA=""
if [[ -n "${MAX_EPOCHS:-}" ]]; then EXTRA="$EXTRA --max-epochs $MAX_EPOCHS"; fi
if [[ -n "$RAW_DIR" ]]; then EXTRA="$EXTRA --raw-dir $RAW_DIR"; fi

python scripts/paper/train_protocol_v2.py \
    --model "$MODEL" \
    --folds "$FOLD" \
    --dataset-dir processed_dataset_MTL \
    --out-root "$OUT_ROOT" \
    --seed "$SEED" \
    $EXTRA

echo "Finish: $(date)"
