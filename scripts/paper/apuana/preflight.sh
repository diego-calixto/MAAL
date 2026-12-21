#!/bin/bash
# Apuana: checks to run ONCE on the login node before submit_all.sh (takes 1-3 minutes):
#     bash ~/MAAL/scripts/paper/apuana/preflight.sh
# It does not submit jobs and does not change the experiment. It
#   * fixes Windows line endings in these scripts (if the files came from Windows);
#   * checks the Python environment, the code version and the dataset;
#   * downloads the ResNet-50 ImageNet weights into ~/.cache/torch (compute nodes may have no internet);
#   * shows the GPU nodes and the folder where the results will be written.
set -uo pipefail
REPO=${REPO:-$HOME/MAAL}
A="$REPO/scripts/paper/apuana"
sed -i 's/\r$//' "$A"/*.sh 2>/dev/null || true
source "$A/config.sh"
MAAL_SKIP_ENV=0
source "$A/job_env.sh"

ok=1
bad() { echo "  [FAIL] $*"; ok=0; }
good() { echo "  [ok]   $*"; }

echo "== 1. Python environment ($VENV)"
python - <<'EOF' || ok=0
import sys, importlib
print(f"  python {sys.version.split()[0]}")
for m in ["torch", "torchvision", "numpy", "pandas", "sklearn", "scipy", "cv2", "matplotlib", "tqdm"]:
    try:
        mod = importlib.import_module(m)
        print(f"  [ok]   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        print(f"  [FAIL] {m}: {e}"); sys.exit(1)
import torch
print(f"  torch CUDA build: {torch.version.cuda} (no GPU on the login node is normal)")
EOF

echo "== 2. code ($REPO)"
for f in scripts/paper/train_protocol_v2.py scripts/paper/eval_faithfulness.py scripts/paper/make_paper_tables.py \
         scripts/paper/summarize_compute.py src/models/maal_scaled.py src/models/maal_faithful.py src/utils/common.py; do
    [[ -f "$REPO/$f" ]] && good "$f" || bad "missing $f (copy the updated code)"
done
grep -q "resuming after epoch" "$REPO/scripts/paper/train_protocol_v2.py" 2>/dev/null \
    && good "train_protocol_v2.py has checkpoint resume" || bad "train_protocol_v2.py is an old version"
for s in train_protocol_v2 eval_faithfulness make_paper_tables summarize_compute; do
    python "scripts/paper/$s.py" --help >/dev/null 2>&1 && good "$s.py imports" || bad "$s.py fails to import (run: python scripts/paper/$s.py --help)"
done

echo "== 3. dataset ($DATASET_DIR)"
for lab in Positive Negative; do
    ni=$(find "$DATASET_DIR/$lab/images" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
    nm=$(find "$DATASET_DIR/$lab/masks" -maxdepth 1 -name '*.png' 2>/dev/null | wc -l)
    if [[ "$ni" -gt 0 && "$ni" -eq "$nm" ]]; then good "$lab: $ni images, $nm masks"
    else bad "$lab: $ni images, $nm masks (expected the same number, > 0)"; fi
done
case "$DATASET_DIR" in *images*) bad "the dataset path contains 'images': the mask path is derived by replacing 'images' with 'masks'; move the dataset";; esac
[[ -n "$RAW_DIR" ]] && good "raw images (for resolutions only): $RAW_DIR" || echo "  [info] no raw_data folder: dataset_manifest.json will not list the original resolutions"
if [[ "$EXT_DIR" == "none" ]]; then echo "  [info] external set disabled (EXT_DIR=none)"
else
    xp=$(find "$EXT_DIR/Positive/images" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
    xn=$(find "$EXT_DIR/Negative/images" -maxdepth 1 -name '*.jpg' 2>/dev/null | wc -l)
    if [[ "$xp" -gt 0 ]]; then good "external set $EXT_NAME ($EXT_DIR): $xp positive and $xn negative patches (expected 794 and 35 for DeepCrack)"
    else echo "  [WARN] external set not found in $EXT_DIR: its evaluation will be skipped (run: bash $REPO/scripts/paper/apuana/prepare_deepcrack.sh)"; fi
fi

echo "== 4. ImageNet weights for ResNet-50 (download once into $TORCH_HOME)"
python - <<'EOF' && good "weights cached" || bad "could not download the ResNet-50 weights (internet on the login node?)"
from torchvision.models import resnet50, ResNet50_Weights
resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
EOF

echo "== 5. results folder"
mkdir -p "$WORK/logs" && good "WORK=$WORK" || bad "cannot create $WORK"
df -h "$WORK" 2>/dev/null | tail -1 | awk '{print "  free space: " $4 " of " $2}'
echo "  (needs ~60 GB: checkpoints ~1.4 GB per (model, fold) x 35)"

echo "== 6. Slurm"
if command -v sinfo >/dev/null 2>&1; then
    sinfo -p "$PARTITION" -h -o "%P %a %l" | head -1 | awk '{print "  partition " $1 ": " $2 ", time limit " $3}'
    echo "  GPU nodes (name, GRES, state):"
    sinfo -N -h -o "%N %G %t" | sort -u | sed 's/^/    /'
else
    bad "sinfo not found: run this on the login node"
fi

echo
if [[ $ok -eq 1 ]]; then
    echo "PREFLIGHT OK. Next:  bash $A/submit_all.sh"
else
    echo "PREFLIGHT FOUND PROBLEMS (lines with [FAIL] above). Fix them before submit_all.sh."
    exit 1
fi
