#!/bin/bash
# Apuana: progress of the run (login node, any time):   bash ~/MAAL/scripts/paper/apuana/status.sh
set -uo pipefail
REPO=${REPO:-$HOME/MAAL}
source "$REPO/scripts/paper/apuana/config.sh"

echo "== jobs in the queue"
squeue -u "$USER" -o "%.12i %.16j %.10T %.12M %.12l %R" 2>/dev/null | grep -E 'JOBID|maal_v2_' || echo "  (none)"

echo "== progress (WORK=$WORK, RUN_ID=$RUN_ID)"
RUN_DIR="$WORK/paper_faithfulness/$RUN_ID"
nt=0; ne=0; N=$(( ${#MODELS[@]} * N_FOLDS ))
for mi in "${!MODELS[@]}"; do
    m=${MODELS[$mi]}; e=${EXPERIMENTS[$mi]}; line=""
    for k in $(seq 0 $((N_FOLDS - 1))); do
        d="$WORK/protocol_v2/$m/checkpoints/fold_$k"
        if [[ -f "$d/fold_summary.json" ]]; then t="T"; nt=$((nt + 1))
        elif [[ -f "$d/history.csv" ]]; then t="t$(($(wc -l < "$d/history.csv") - 1))"
        else t="-"; fi
        if [[ -f "$RUN_DIR/$e/fold_$k/DONE" ]]; then v="E"; ne=$((ne + 1))
        elif [[ -d "$RUN_DIR/$e/fold_$k" ]]; then v="e"; else v="-"; fi
        line="$line  f$k:$t/$v"
    done
    printf "  %-7s%s\n" "$m" "$line"
done
echo "  T = trained, tN = training at epoch N, E = evaluated, e = evaluating, - = not started"
EXT_RUN_DIR="$RUN_DIR/external_$EXT_NAME"; nx=0
for e in "${EXPERIMENTS[@]}"; do for k in $(seq 0 $((N_FOLDS - 1))); do
    [[ -f "$EXT_RUN_DIR/$e/fold_$k/DONE" ]] && nx=$((nx + 1))
done; done
echo "  TRAIN $nt/$N   EVAL $ne/$N   EXTERNAL ($EXT_NAME) $nx/$N"
[[ -s "$RUN_DIR/errors.log" ]] && { echo "== last evaluation errors ($RUN_DIR/errors.log)"; tail -n 5 "$RUN_DIR/errors.log"; }
[[ -s "$EXT_RUN_DIR/errors.log" ]] && { echo "== last external-evaluation errors ($EXT_RUN_DIR/errors.log)"; tail -n 5 "$EXT_RUN_DIR/errors.log"; }
fails=$(grep -l "^FAILED\|SMOKE TEST FAILED" "$WORK"/logs/*.out 2>/dev/null)
if [[ -n "$fails" ]]; then echo "== logs reporting a failure:"; echo "$fails" | sed 's/^/  /'; fi
ls -t "$RESULTS_HOME"/maal_v2_results_*.tar.gz 2>/dev/null | head -1 | sed 's/^/== results package: /'
