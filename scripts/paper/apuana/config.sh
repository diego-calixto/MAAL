# shellcheck shell=bash
# Settings shared by the Apuana (CIn/UFPE) scripts. Sourced by preflight.sh, submit_all.sh and status.sh
# on the LOGIN node; submit_all.sh exports the resolved values to every job (sbatch --export=ALL).
# Every value can be overridden from the command line, e.g.  GPU_SET=big bash submit_all.sh
#
# Nothing here changes the experiment: the jobs call the same scripts with the same arguments as
# scripts/paper/run_train_protocol_v2.sh and scripts/paper/run_eval_faithfulness.sh; only paths,
# Slurm resources and the order of the jobs are set here.

# --- code, environment and data -----------------------------------------------------------------
export REPO=${REPO:-$HOME/MAAL}
if [[ -z "${VENV:-}" ]]; then                      # the venv used by the earlier jobs
    for _v in "$HOME/maal" "$HOME/env_maal" "$REPO/.venv"; do
        if [[ -f "$_v/bin/activate" ]]; then VENV=$_v; break; fi
    done
fi
export VENV=${VENV:-$HOME/maal}
export DATASET_DIR=${DATASET_DIR:-$REPO/processed_dataset_MTL}
# original (un-patched) images, only to record their resolutions in dataset_manifest.json (optional)
if [[ -z "${RAW_DIR+x}" ]]; then
    RAW_DIR=""
    [[ -d "$REPO/raw_data" ]] && RAW_DIR="$REPO/raw_data"
fi
export RAW_DIR
export SEED=${SEED:-0}
# external (out-of-distribution) set, prepared with scripts/paper/prepare_external_dataset.py (H-023);
# evaluated by job_eval_ext.sh after the main evaluation. EXT_DIR=none skips it.
export EXT_DIR=${EXT_DIR:-$REPO/processed_external_DeepCrack}
export EXT_NAME=${EXT_NAME:-DeepCrack}

# --- where the results go -------------------------------------------------------------------------
# $SCRATCH: fast, no quota (checkpoints with optimizer state take ~50 GB in total; $HOME has 100 GB).
# Files unused for 90 days are purged from $SCRATCH: finalize copies everything except *.pt to $HOME.
if [[ -z "${WORK:-}" ]]; then
    for _b in "${SCRATCH:-}" "/network/scratch/${USER:0:1}/$USER"; do
        if [[ -n "$_b" && -d "$_b" && -w "$_b" ]]; then WORK="$_b/maal_v2"; break; fi
    done
    WORK=${WORK:-$HOME/maal_v2_work}
fi
export WORK
export RUN_ID=${RUN_ID:-protocol_v2_seed${SEED}}    # fixed name: resubmitting resumes the same run
export RESULTS_HOME=${RESULTS_HOME:-$HOME/maal_v2_results}

# --- Slurm --------------------------------------------------------------------------------------
export PARTITION=${PARTITION:-short-complex}       # the partition of the earlier jobs (2 days max)
export CPU_PARTITION=${CPU_PARTITION:-$PARTITION}  # for the final CPU-only job
# GPU_SET: a100 (default; same GPU for every model, so the compute-cost table compares like with like),
#          big  (any GPU except the 24 GB RTX 3090 nodes), any (no restriction).
export GPU_SET=${GPU_SET:-a100}
export TRAIN_TIME=${TRAIN_TIME:-2-00:00:00}
export EVAL_TIME=${EVAL_TIME:-2-00:00:00}
export SMOKE_TIME=${SMOKE_TIME:-08:00:00}
export TRAIN_CPUS=${TRAIN_CPUS:-8}
export TRAIN_MEM=${TRAIN_MEM:-48G}
export EVAL_CPUS=${EVAL_CPUS:-8}
export EVAL_MEM=${EVAL_MEM:-64G}
export MAX_PARALLEL=${MAX_PARALLEL:-}              # e.g. 4 -> at most 4 array tasks at the same time

# --- the 7 models: array task i -> model i / 5, fold i % 5 (same map as run_train_protocol_v2.sh) --
MODELS=(mtlb cnnam cam maal maal_s maal_g maal_f)
EXPERIMENTS=(V2_MTLB V2_CNNAM V2_CAM V2_MAAL V2_MAAL_S V2_MAAL_G V2_MAAL_F)
# MODEL_SET=lambda0: only the control MAAL-F with lambda = 0 (H-030), submitted by submit_lambda0.sh.
# Unset (the default) leaves the 7 models above unchanged.
if [[ "${MODEL_SET:-}" == "lambda0" ]]; then
    MODELS=(maal_f_l0)
    EXPERIMENTS=(V2_MAAL_F_L0)
fi
N_FOLDS=5
