#!/bin/bash
# Apuana: last job of the lambda-0 control (H-030), CPU only. Submitted by submit_lambda0.sh.
#   1. lists what finished for maal_f_l0;
#   2. builds the paper tables with the 8 models (the 7 of the main run + MAAL-F with lambda = 0) into
#      $WORK/paper_tables_lambda0/ (the main run's $WORK/paper_tables/ is not touched);
#   3. packs the new outputs (no checkpoints) into $RESULTS_HOME/maal_v2_lambda0_<date>.tar.gz.
#SBATCH --job-name=maal_v2_l0_tables
#SBATCH --open-mode=append

set -uo pipefail
export MODEL_SET=lambda0
REPO=${REPO:-$HOME/MAAL_l0}
source "$REPO/scripts/paper/apuana/config.sh"
source "$REPO/scripts/paper/apuana/job_env.sh"
job_header "TABLES WITH THE LAMBDA-0 CONTROL"

RUN_DIR="$WORK/paper_faithfulness/$RUN_ID"
EXT_RUN_DIR="$RUN_DIR/external_$EXT_NAME"
OUT="$WORK/paper_tables_lambda0"
mkdir -p "$OUT"
ALL=(V2_MTLB V2_CNNAM V2_CAM V2_MAAL V2_MAAL_S V2_MAAL_G V2_MAAL_F V2_MAAL_F_L0)
{
    echo "Status at $(date)  (WORK=$WORK RUN_ID=$RUN_ID)"
    for k in $(seq 0 $((N_FOLDS - 1))); do
        tr="missing"; ev="missing"; ex="missing"
        [[ -f "$WORK/protocol_v2/maal_f_l0/checkpoints/fold_$k/fold_summary.json" ]] && tr="ok"
        [[ -f "$RUN_DIR/V2_MAAL_F_L0/fold_$k/DONE" ]] && ev="ok"
        [[ -f "$EXT_RUN_DIR/V2_MAAL_F_L0/fold_$k/DONE" ]] && ex="ok"
        echo "maal_f_l0 fold $k   train: $tr   eval: $ev   external: $ex"
    done
} | tee "$OUT/status.txt"

echo "### paper tables with the lambda-0 control"
$PY scripts/paper/make_paper_tables.py --run-dir "$RUN_DIR" --out-dir "$OUT" --experiments "${ALL[@]}" \
    2>&1 | tee "$OUT/make_paper_tables.log"
if [[ -d "$EXT_RUN_DIR" ]]; then
    echo "### paper tables, external set $EXT_NAME"
    mkdir -p "$OUT/external_$EXT_NAME"
    $PY scripts/paper/make_paper_tables.py --run-dir "$EXT_RUN_DIR" --out-dir "$OUT/external_$EXT_NAME" \
        --experiments "${ALL[@]}" 2>&1 | tee "$OUT/external_$EXT_NAME/make_paper_tables.log"
fi

echo "### copy to $RESULTS_HOME (no checkpoints)"
mkdir -p "$RESULTS_HOME"
PKG="$RESULTS_HOME/maal_v2_lambda0_$(date +%Y%m%d_%H%M).tar.gz"
PARTS=()
for d in protocol_v2/maal_f_l0 "paper_faithfulness/$RUN_ID/V2_MAAL_F_L0" \
         "paper_faithfulness/$RUN_ID/external_$EXT_NAME/V2_MAAL_F_L0" paper_tables_lambda0 logs; do
    [[ -e "$WORK/$d" ]] && PARTS+=("$d")
done
tar -C "$WORK" --exclude='*.pt' --exclude='*.tmp' -czf "$PKG" "${PARTS[@]}" \
    || echo "WARNING: tar reported a problem (see above)"
ls -lh "$PKG"
echo "Finish: $(date). Results package: $PKG"
