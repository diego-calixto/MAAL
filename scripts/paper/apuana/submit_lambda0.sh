#!/bin/bash
# Apuana: submit the control MAAL-F with lambda = 0 (H-030), WITHOUT touching the main run.
#
#   1. train     (array, 1 GPU per task)  maal_f_l0 x 5 folds, same protocol, seeds and data as maal_f;
#   2. eval      (array, 1 GPU per task)  the 5 fold models (eval_faithfulness.py, same arguments);
#   3. external  (array, 1 GPU per task)  the 5 fold models on DeepCrack;
#   4. tables    (CPU)  paper tables with the 8 models in $WORK/paper_tables_lambda0/ (the main run's
#                       $WORK/paper_tables/ is not touched) and one .tar.gz in $RESULTS_HOME.
#
# Run it from a SEPARATE clone of the code, so that the queued jobs of the main run (which read ~/MAAL
# when they start) never see this version. Data, venv and results folder are those of the main run.
# On the login node:
#     REPO=$HOME/MAAL_l0 AFTER=<job id of maal_v2_final> bash $HOME/MAAL_l0/scripts/paper/apuana/submit_lambda0.sh
# AFTER: the tables job also waits for this job (the main finalize), so the 7 main models are evaluated.
# DRY_RUN=1 prints the sbatch commands only. Running it again submits only what has not finished.
set -euo pipefail

die() { echo "ERROR: $*" >&2; exit 1; }
export MODEL_SET=lambda0
export REPO=${REPO:-$HOME/MAAL_l0}
MAIN=${MAIN_REPO:-$HOME/MAAL}
[[ "$(cd "$REPO" 2>/dev/null && pwd -P)" != "$(cd "$MAIN" 2>/dev/null && pwd -P)" ]] \
    || die "REPO is the main run's code ($MAIN). Use a separate clone, e.g. REPO=\$HOME/MAAL_l0."

# the main run's data, environment and results (exported before config.sh, which keeps preset values)
export VENV=${VENV:-$MAIN/.venv}
export DATASET_DIR=${DATASET_DIR:-$MAIN/processed_dataset_MTL}
export EXT_DIR=${EXT_DIR:-$MAIN/processed_external_DeepCrack}
if [[ -z "${RAW_DIR+x}" ]]; then RAW_DIR=""; [[ -d "$MAIN/raw_data" ]] && RAW_DIR="$MAIN/raw_data"; fi
export RAW_DIR
export WORK=${WORK:-$HOME/maal_v2_work}
export PARTITION=${PARTITION:-short-simple}
EXCLUDE=${EXCLUDE:-cluster-node[1-6],cluster-node8,cluster-node10}

A="$REPO/scripts/paper/apuana"
source "$A/config.sh"
[[ "${MODELS[*]}" == "maal_f_l0" ]] || die "$A/config.sh does not know MODEL_SET=lambda0: update the clone (git pull)."

DRY_RUN=${DRY_RUN:-0}
command -v sbatch >/dev/null 2>&1 || [[ "$DRY_RUN" == "1" ]] || die "sbatch not found: run this on the login node."
if grep -l $'\r' "$A"/*.sh >/dev/null 2>&1; then die "Windows line endings in $A/*.sh. Fix with:  sed -i 's/\r\$//' $A/*.sh"; fi
grep -q '"maal_f_l0"' "$REPO/scripts/paper/train_protocol_v2.py" || die "$REPO has no maal_f_l0 model: update the clone."
grep -q 'V2_MAAL_F_L0' "$REPO/scripts/paper/eval_faithfulness.py" || die "$REPO/scripts/paper/eval_faithfulness.py has no V2_MAAL_F_L0."
[[ -f "$VENV/bin/activate" ]] || die "virtual environment not found: $VENV (set VENV=...)"
[[ -d "$DATASET_DIR/Positive/images" && -d "$DATASET_DIR/Negative/images" ]] || die "dataset not found in $DATASET_DIR"
[[ -d "$WORK/protocol_v2/maal_f" ]] || die "$WORK is not the main run's folder (no protocol_v2/maal_f): set WORK=..."
DO_EXT=0; [[ "$EXT_DIR" != "none" && -d "$EXT_DIR/Positive/images" ]] && DO_EXT=1
[[ "$DO_EXT" == "1" ]] || echo "WARNING: external set not found in $EXT_DIR: the DeepCrack evaluation is NOT submitted."
if command -v squeue >/dev/null 2>&1 && [[ "${FORCE:-0}" != "1" ]]; then
    if squeue -u "$USER" -h -o "%j" | grep -q '^maal_v2_l0_'; then
        squeue -u "$USER" -o "%.18i %.18j %.10T %.10M %R" | grep -E 'JOBID|maal_v2_l0_' || true
        die "lambda-0 jobs are already queued or running (above). Wait, cancel them (scancel), or use FORCE=1."
    fi
fi

train_todo=(); eval_todo=(); ext_todo=()
for k in $(seq 0 $((N_FOLDS - 1))); do
    [[ -f "$WORK/protocol_v2/maal_f_l0/checkpoints/fold_$k/fold_summary.json" ]] || train_todo+=("$k")
    [[ -f "$WORK/paper_faithfulness/$RUN_ID/V2_MAAL_F_L0/fold_$k/DONE" ]] || eval_todo+=("$k")
    if [[ "$DO_EXT" == "1" && ! -f "$WORK/paper_faithfulness/$RUN_ID/external_$EXT_NAME/V2_MAAL_F_L0/fold_$k/DONE" ]]; then
        ext_todo+=("$k")
    fi
done
join() { local IFS=,; echo "$*"; }

mkdir -p "$WORK/logs"
echo "REPO=$REPO  (main run: $MAIN, not touched)"; echo "VENV=$VENV"; echo "DATASET_DIR=$DATASET_DIR"
echo "RAW_DIR=${RAW_DIR:-<none>}"; echo "EXT_DIR=$EXT_DIR"
echo "WORK=$WORK  RUN_ID=$RUN_ID  SEED=$SEED  PARTITION=$PARTITION  exclude=$EXCLUDE"
echo "models: ${MODELS[*]} -> ${EXPERIMENTS[*]}"
echo "training folds left: $(join ${train_todo[@]+"${train_todo[@]}"})   evaluation: $(join ${eval_todo[@]+"${eval_todo[@]}"})   external: $(join ${ext_todo[@]+"${ext_todo[@]}"})"

submit() {
    if [[ "$DRY_RUN" == "1" ]]; then echo "sbatch $*" >&2; echo "DRY$RANDOM"
    else sbatch --parsable "$@" | cut -d';' -f1; fi
}
COMMON=(-p "$PARTITION" --export=ALL)
[[ -n "$EXCLUDE" && "$EXCLUDE" != "none" ]] && COMMON+=(--exclude="$EXCLUDE")
GPU_TRAIN=(--gpus=1 -c "$TRAIN_CPUS" --mem="$TRAIN_MEM")
GPU_EVAL=(--gpus=1 -c "$EVAL_CPUS" --mem="$EVAL_MEM")

JT=""; JE=""; JX=""
if [[ ${#train_todo[@]} -gt 0 ]]; then
    JT=$(submit "${COMMON[@]}" "${GPU_TRAIN[@]}" --time="$TRAIN_TIME" -J maal_v2_l0_train \
         --array="$(join "${train_todo[@]}")" -o "$WORK/logs/l0_train_%A_%a.out" "$A/job_train.sh")
    echo "train    job $JT  (folds $(join "${train_todo[@]}"))"
fi
if [[ ${#eval_todo[@]} -gt 0 ]]; then
    DEP=(); [[ -n "$JT" ]] && DEP=(--dependency="afterany:$JT" --kill-on-invalid-dep=yes)
    JE=$(submit "${COMMON[@]}" "${GPU_EVAL[@]}" --time="$EVAL_TIME" -J maal_v2_l0_eval ${DEP[@]+"${DEP[@]}"} \
         --array="$(join "${eval_todo[@]}")" -o "$WORK/logs/l0_eval_%A_%a.out" "$A/job_eval.sh")
    echo "eval     job $JE  (folds $(join "${eval_todo[@]}"))"
fi
if [[ ${#ext_todo[@]} -gt 0 ]]; then
    D=""; [[ -n "$JT" ]] && D="afterany:$JT"; [[ -n "$JE" ]] && D="${D:+$D,}afterany:$JE"
    DEP=(); [[ -n "$D" ]] && DEP=(--dependency="$D" --kill-on-invalid-dep=yes)
    JX=$(submit "${COMMON[@]}" "${GPU_EVAL[@]}" --time="$EVAL_TIME" -J maal_v2_l0_ext ${DEP[@]+"${DEP[@]}"} \
         --array="$(join "${ext_todo[@]}")" -o "$WORK/logs/l0_ext_%A_%a.out" "$A/job_eval_ext.sh")
    echo "external job $JX  (folds $(join "${ext_todo[@]}"))"
fi
D=""
for j in "$JX" "$JE" "$JT"; do [[ -n "$j" ]] && { D="afterany:$j"; break; }; done
if [[ -n "${AFTER:-}" ]]; then D="${D:+$D,}afterany:$AFTER"
else echo "WARNING: AFTER not set: the tables job does not wait for the main run's finalize job."; fi
DEP=(); [[ -n "$D" ]] && DEP=(--dependency="$D")
JF=$(submit -p "$CPU_PARTITION" --export=ALL -c 4 --mem=16G --time=04:00:00 -J maal_v2_l0_tables ${DEP[@]+"${DEP[@]}"} \
     -o "$WORK/logs/l0_tables_%j.out" "$A/job_tables_lambda0.sh")
echo "tables   job $JF"
[[ "$DRY_RUN" == "1" ]] || echo "$(date '+%F %T') lambda0 submitted train=$JT eval=$JE external=$JX tables=$JF REPO=$REPO AFTER=${AFTER:-none}" \
    >> "$WORK/logs/submissions.log"
echo
echo "Follow with:  MODEL_SET=lambda0 REPO=$REPO bash $A/status.sh"
