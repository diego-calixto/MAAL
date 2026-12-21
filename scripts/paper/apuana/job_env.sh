# shellcheck shell=bash
# Sourced at the start of every Apuana job (after config.sh): software environment and run-time settings.
# It does not touch the experiment: same Python environment and scripts as the earlier jobs.

# PY lets the local smoke test run the jobs through a shim; on the cluster it is plain "python".
PY=${MAAL_PY:-python}

if [[ "${MAAL_SKIP_ENV:-0}" != "1" ]]; then
    if ! type module >/dev/null 2>&1; then
        for _f in /etc/profile.d/lmod.sh /etc/profile.d/modules.sh /usr/share/lmod/lmod/init/bash; do
            if [[ -f "$_f" ]]; then source "$_f"; break; fi
        done
    fi
    if type module >/dev/null 2>&1; then
        module load Python3.10 2>/dev/null || module load Python/3.10 2>/dev/null \
            || echo "WARNING: 'module load Python3.10' failed; using the venv's own python"
    fi
    if [[ ! -f "$VENV/bin/activate" ]]; then
        echo "ERROR: virtual environment not found: $VENV (set VENV=... and resubmit)"; exit 2
    fi
    # shellcheck disable=SC1091
    source "$VENV/bin/activate"
fi

cd "$REPO" || { echo "ERROR: repository not found: $REPO"; exit 2; }

export PYTHONUNBUFFERED=1
export CUBLAS_WORKSPACE_CONFIG=${CUBLAS_WORKSPACE_CONFIG:-:4096:8}   # deterministic cuBLAS (also set by the trainer)
export TORCH_HOME=${TORCH_HOME:-$HOME/.cache/torch}                  # ImageNet weights downloaded by preflight.sh
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}

job_header() {
    echo "============================================================"
    echo "Start: $(date) | host: $(hostname) | job: ${SLURM_JOB_ID:-local} (array ${SLURM_ARRAY_JOB_ID:-}_${SLURM_ARRAY_TASK_ID:-}) | restarts: ${SLURM_RESTART_COUNT:-0}"
    echo "$*"
    echo "REPO=$REPO  WORK=$WORK  RUN_ID=$RUN_ID  SEED=$SEED  GPU_SET=$GPU_SET"
    if command -v nvidia-smi >/dev/null 2>&1; then
        nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
        local _name
        _name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)
        if [[ "$GPU_SET" == "a100" && "$_name" != *A100* ]]; then
            echo "WARNING: GPU_SET=a100 but this node has '$_name' (the run goes on; the GPU is recorded in fold_summary.json)"
        fi
    fi
}
