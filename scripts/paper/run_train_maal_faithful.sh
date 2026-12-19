#!/bin/bash
# Train MAAL-F (src/models/maal_faithful.py) or re-train MAAL (src/models/maal.py), 5 folds,
# same pipeline (src.utils.common.run_training_pipeline) and seed for both.
# Submit from the repository root on the cluster:
#   sbatch scripts/paper/run_train_maal_faithful.sh                  # MAAL-F
#   MODEL=maal sbatch scripts/paper/run_train_maal_faithful.sh       # MAAL re-training
# Checkpoints: resultados_cluster/maal_faithful/checkpoints/fold_<k>/best.pt  (evaluator: MAAL_F)
#              resultados_cluster/maal_retrain/checkpoints/fold_<k>/best.pt   (evaluator: MAAL_R)
#
#SBATCH --job-name=maal_F
#SBATCH -p short-complex
#SBATCH --gpus=1
#SBATCH --mem=64G
#SBATCH -c 16
#SBATCH --output=job_maalF_%j.out
#SBATCH --error=job_maalF_%j.err

set -euo pipefail

VENV=${VENV:-$HOME/maal}
REPO=${REPO:-$HOME/MAAL}
SEED=${SEED:-0}
MODEL=${MODEL:-maal_faithful}

module load Python3.10
source "$VENV/bin/activate"
cd "$REPO"

echo "Start: $(date) | host: $(hostname) | job: ${SLURM_JOB_ID} | model: $MODEL | seed: $SEED"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

python scripts/paper/train_maal_faithful.py \
    --model "$MODEL" \
    --run-name checkpoints \
    --dataset-dir processed_dataset_MTL \
    --seed "$SEED"

echo "Finish: $(date)"
