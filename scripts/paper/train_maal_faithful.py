#!/usr/bin/env python3
"""
scripts/paper/train_maal_faithful.py  (new file)
================================================
Trains MAAL-F (src/models/maal_faithful.py) -- or, with --model maal, the MAAL network and loss
of src/models/maal.py -- with the protocol of src/models/maal.py main():
  * src.utils.common.run_training_pipeline (GroupKFold k=5, AdamW lr 7.5e-5, wd 1e-4,
    batch 32, <=30 epochs, ReduceLROnPlateau on val IoU, early stopping patience 6,
    AMP, best checkpoint = highest validation segmentation IoU);
  * src.models.maal.MultiTaskLoss (CE + BCE seg + w_align * (BCE + Dice) on positives),
    w_cls = w_seg = 1, w_align = ALIGNMENT_WEIGHT (0.05) unless --w-align is given.
Nothing in the existing code is modified; this script only imports it.

Differences from the original MAAL launch (src/models/maal.py main):
  * --seed fixes python/numpy/torch seeds before training (the original run had no seed);
    the value is recorded in run_config.json. DataLoader worker shuffling still depends
    on torch's global RNG, so runs are reproducible only up to cuDNN nondeterminism.
  * a run_config.json is written next to the checkpoints (args, git commit, versions).

Checkpoints: <checkpoint-dir>/<run-name>/fold_<k>/{best.pt,last.pt,epoch_XXX.pt}
Default layout matches the evaluator pattern  maal_faithful/checkpoints/fold_{fold}/best.pt
under resultados_cluster/.

Usage (repository root):
    python scripts/paper/train_maal_faithful.py --checkpoint-dir resultados_cluster/maal_faithful
"""
import argparse
import datetime as dt
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.utils.common import (  # noqa: E402
    ALIGNMENT_WEIGHT, BATCH_SIZE, DATASET_DIR, IMAGE_SIZE, LEARNING_RATE, N_SPLITS, NUM_EPOCHS,
    WEIGHT_DECAY, prepare_dataframe, run_training_pipeline,
)
from src.models.maal import MultiTaskLoss  # noqa: E402
from src.models.maal import MultiTaskNetwork as MAALNetwork  # noqa: E402
from src.models.maal_faithful import MultiTaskNetwork as MAALFNetwork  # noqa: E402
NETWORKS = {"maal_faithful": MAALFNetwork, "maal": MAALNetwork}


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR,
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="maal_faithful", choices=sorted(NETWORKS),
                   help="maal_faithful (MAAL-F) or maal (re-training of src/models/maal.py, same loss/pipeline)")
    p.add_argument("--checkpoint-dir", default=None,
                   help="default: resultados_cluster/maal_faithful (MAAL-F) or resultados_cluster/maal_retrain (MAAL)")
    p.add_argument("--run-name", default="checkpoints")
    p.add_argument("--dataset-dir", default=DATASET_DIR)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--w-align", type=float, default=ALIGNMENT_WEIGHT)
    p.add_argument("--save-every", type=int, default=1,
                   help="epoch checkpoints every N epochs (1 = same as the original runs; 0 = only best/last)")
    args = p.parse_args()
    if args.checkpoint_dir is None:
        args.checkpoint_dir = {"maal_faithful": "resultados_cluster/maal_faithful",
                               "maal": "resultados_cluster/maal_retrain"}[args.model]
    Net = NETWORKS[args.model]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    df = prepare_dataframe(args.dataset_dir)
    if len(df) == 0:
        raise SystemExit(f"Dataset '{args.dataset_dir}' is empty or not found.")

    out_dir = Path(args.checkpoint_dir) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(json.dumps({
        "started": dt.datetime.now().isoformat(timespec="seconds"),
        "argv": sys.argv, "args": vars(args), "git_commit": git_commit(),
        "model": f"{Net.__module__}.MultiTaskNetwork",
        "loss": "src.models.maal.MultiTaskLoss(w_cls=1.0, w_seg=1.0, w_align=args.w_align)",
        "protocol_constants": {"IMAGE_SIZE": IMAGE_SIZE, "BATCH_SIZE": BATCH_SIZE, "NUM_EPOCHS": NUM_EPOCHS,
                               "LEARNING_RATE": LEARNING_RATE, "WEIGHT_DECAY": WEIGHT_DECAY, "N_SPLITS": N_SPLITS},
        "n_images": int(len(df)), "n_positive": int((df["label"] == 1).sum()),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }, indent=2))

    scores = run_training_pipeline(
        run_name=args.run_name,
        model_factory=lambda: Net(num_classes_cls=2, fusion_mode='learned_forward'),
        criterion_factory=lambda: MultiTaskLoss(w_cls=1.0, w_seg=1.0, w_align=args.w_align),
        df=df,
        n_splits=N_SPLITS,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=None,
        save_every=args.save_every,
    )
    (out_dir / "fold_best_val_iou.json").write_text(json.dumps({"best_val_iou_per_fold": scores}, indent=2))


if __name__ == "__main__":
    main()
