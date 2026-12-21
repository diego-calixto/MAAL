#!/bin/bash
# Apuana (login node, has internet): download the official DeepCrack archive and build the external set
# processed_external_DeepCrack with scripts/paper/prepare_external_dataset.py (H-023), with the same
# arguments used for the paper. The data are NOT in the git repository (DeepCrack licence: non-commercial
# research and educational use; the authors hold the copyright of part of the images).
#
#     bash ~/MAAL/scripts/paper/apuana/prepare_deepcrack.sh
#
# Checks: SHA-256 of the archive, and a fingerprint of the patch list (file name, label, position and
# number of crack pixels of every patch), which must equal the one of the local preparation.
set -euo pipefail
REPO=${REPO:-$HOME/MAAL}
source "$REPO/scripts/paper/apuana/config.sh"
source "$REPO/scripts/paper/apuana/job_env.sh"     # module + venv (same Python as the jobs)

URL=https://raw.githubusercontent.com/yhlleo/DeepCrack/master/dataset/DeepCrack.zip
ZIP_SHA=ec3fc2bee3b71c2cc3c74739cbc51c97b77f78193d08ce3dda0e16d7d41bf585
LIST_SHA=33a70837a7acb4b3728e67e9fd0b910bc326834e5bab1f9bdb0423ef9da79e1a   # 829 patches
RAW="$REPO/external_raw/DeepCrack"
OUT=${EXT_DIR:-$REPO/processed_external_DeepCrack}

mkdir -p "$RAW"
if [[ ! -f "$RAW/DeepCrack.zip" ]]; then
    echo "downloading $URL"
    curl -fL --retry 3 -o "$RAW/DeepCrack.zip.tmp" "$URL" && mv "$RAW/DeepCrack.zip.tmp" "$RAW/DeepCrack.zip"
fi
echo "$ZIP_SHA  $RAW/DeepCrack.zip" | sha256sum -c - || { echo "ERROR: DeepCrack.zip checksum differs"; exit 1; }
(cd "$RAW" && unzip -q -o DeepCrack.zip)

$PY scripts/paper/prepare_external_dataset.py \
    --images-dir "$RAW/train_img" "$RAW/test_img" --masks-dir "$RAW/train_lab" "$RAW/test_lab" \
    --output-dir "$OUT" --name DeepCrack --group-regex '^(.*?)(?:-\d+)?$' --seed 0 --overwrite

got=$($PY - "$OUT/patches.csv" <<'EOF'
import csv, hashlib, sys
r = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
s = "\n".join(",".join([x["filename"], x["label"], x["y"], x["x"], x["crack_pixels"]])
              for x in sorted(r, key=lambda x: x["filename"]))
print(hashlib.sha256(s.encode()).hexdigest())
EOF
)
if [[ "$got" == "$LIST_SHA" ]]; then
    echo "DEEPCRACK OK: $OUT  (patch list identical to the paper's preparation)"
else
    echo "ERROR: patch-list fingerprint $got differs from $LIST_SHA"; exit 1
fi
