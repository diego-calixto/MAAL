#!/bin/bash
# Apuana: last job of the chain (CPU only; starts when every evaluation task has ended, successful or not).
#   1. lists what finished and what is missing (status.txt);
#   2. builds the paper tables (make_paper_tables.py) and the compute-cost tables (summarize_compute.py);
#   3. copies everything except the checkpoints (*.pt) to $RESULTS_HOME and packs it into one .tar.gz.
# It can also be run by hand on the login node:  bash scripts/paper/apuana/job_finalize.sh
#SBATCH --job-name=maal_v2_final
#SBATCH --open-mode=append

set -uo pipefail
REPO=${REPO:-$HOME/MAAL}          # run by hand: config.sh resolves the same settings as submit_all.sh
source "$REPO/scripts/paper/apuana/config.sh"
source "$REPO/scripts/paper/apuana/job_env.sh"
job_header "FINALIZE"

RUN_DIR="$WORK/paper_faithfulness/$RUN_ID"
EXT_RUN_DIR="$RUN_DIR/external_$EXT_NAME"
TABLES="$WORK/paper_tables"
mkdir -p "$TABLES"
STATUS="$TABLES/status.txt"
{
    echo "Status at $(date)  (WORK=$WORK RUN_ID=$RUN_ID)"
    n_tr=0; n_ev=0; n_ex=0
    for i in $(seq 0 $(( ${#MODELS[@]} * N_FOLDS - 1 ))); do
        m=${MODELS[$((i / N_FOLDS))]}; e=${EXPERIMENTS[$((i / N_FOLDS))]}; k=$((i % N_FOLDS))
        tr="missing"; ev="missing"; ex="missing"
        [[ -f "$WORK/protocol_v2/$m/checkpoints/fold_$k/fold_summary.json" ]] && { tr="ok"; n_tr=$((n_tr + 1)); }
        [[ -f "$RUN_DIR/$e/fold_$k/DONE" ]] && { ev="ok"; n_ev=$((n_ev + 1)); }
        [[ -f "$EXT_RUN_DIR/$e/fold_$k/DONE" ]] && { ex="ok"; n_ex=$((n_ex + 1)); }
        printf "task %2d  %-7s fold %d   train: %-7s  eval: %-7s  external: %s\n" "$i" "$m" "$k" "$tr" "$ev" "$ex"
    done
    echo "TRAIN finished: $n_tr / $(( ${#MODELS[@]} * N_FOLDS ))   EVAL finished: $n_ev / $(( ${#MODELS[@]} * N_FOLDS ))   EXTERNAL ($EXT_NAME) finished: $n_ex / $(( ${#MODELS[@]} * N_FOLDS ))"
} | tee "$STATUS"

echo "### paper tables"
$PY scripts/paper/make_paper_tables.py --run-dir "$RUN_DIR" --out-dir "$TABLES" \
    2>&1 | tee "$TABLES/make_paper_tables.log"
if [[ -d "$EXT_RUN_DIR" ]]; then
    echo "### paper tables, external set $EXT_NAME"
    mkdir -p "$TABLES/external_$EXT_NAME"
    $PY scripts/paper/make_paper_tables.py --run-dir "$EXT_RUN_DIR" --out-dir "$TABLES/external_$EXT_NAME" \
        2>&1 | tee "$TABLES/external_$EXT_NAME/make_paper_tables.log"
fi
echo "### compute cost"
$PY scripts/paper/summarize_compute.py --train-root "$WORK/protocol_v2" --eval-run-dir "$RUN_DIR" \
    --out-dir "$TABLES/compute" 2>&1 | tee "$TABLES/summarize_compute.log"

echo "### copy to $RESULTS_HOME (no checkpoints)"
mkdir -p "$RESULTS_HOME"
STAMP=$(date +%Y%m%d_%H%M)
PKG="$RESULTS_HOME/maal_v2_results_$STAMP.tar.gz"
PARTS=()
for d in protocol_v2 paper_faithfulness paper_tables logs; do [[ -d "$WORK/$d" ]] && PARTS+=("$d"); done
tar -C "$WORK" --exclude='*.pt' --exclude='*.tmp' -czf "$PKG" "${PARTS[@]}" \
    || echo "WARNING: tar reported a problem (see above)"
ls -lh "$PKG"
echo "Finish: $(date). Results package: $PKG"
echo "Checkpoints (*.pt) stay in $WORK/protocol_v2 (scratch files are purged after 90 days without use)."
