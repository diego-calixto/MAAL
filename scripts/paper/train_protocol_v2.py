#!/usr/bin/env python3
"""
scripts/paper/train_protocol_v2.py  (new file, H-014)
=====================================================
Re-trains every model of the paper under one protocol that removes two validity problems of the
earlier runs:

  1. Checkpoint selection on the reporting fold.  The outer split is the same GroupKFold(5) used by
     the evaluator (scripts/paper/eval_faithfulness.py), so fold k is the test fold of model k.
     Inside the four training folds, a group-level INNER validation split (GroupShuffleSplit,
     --inner-frac of the training source images, seed = --seed + k) drives ReduceLROnPlateau, early
     stopping and the choice of best.pt.  The test fold is never read during training.
  2. Unseeded runs.  Python, NumPy and PyTorch are seeded (--seed), the DataLoader shuffling uses a
     seeded torch.Generator, every DataLoader worker is seeded, cuDNN autotuning is disabled and
     deterministic algorithms are requested (warn_only: bilinear-upsampling backward on CUDA has no
     deterministic kernel, so runs are reproducible up to that non-determinism).

Everything else is the protocol of src/utils/common.py: AdamW (lr 7.5e-5, wd 1e-4), batch 32,
<= 30 epochs, ReduceLROnPlateau(max, factor 0.5, patience 3) and early stopping (patience 6) on the
validation segmentation IoU, AMP, the CrackDataset input pipeline and the loss of each model as in
its original main().  Per-epoch training/validation functions are imported unchanged:
  * src.utils.common.{train_one_epoch, validate_one_epoch}       (MTLB, CNNAM, CAM, MAAL, MAAL-S, MAAL-F)
  * src.utils.train_maal.{train_one_epoch_maal, validate_one_epoch_maal}   (MAAL-G, whose loss has
    trainable stage weights that the optimizer must update)
No existing file is modified.

Models (--model):  mtlb, cnnam, cam, maal, maal_s, maal_g, maal_f
                   maal_f_l0: MAAL-F with lambda = 0 (no alignment loss), the control of H-030; same network,
                   same seeds and protocol, the alignment term is still logged but has weight 0

Outputs, under <out-root>/<model>/:
  checkpoints/fold_<k>/{best.pt,last.pt}      (key 'model_state'; MAAL-G also 'criterion_state')
  checkpoints/fold_<k>/history.csv             (per-epoch losses/metrics on the inner validation split, time)
  checkpoints/fold_<k>/split_manifest.csv      (filename, group, label, role in {train, inner_val, test})
  checkpoints/fold_<k>/fold_summary.json       (best epoch, best inner-val IoU, sizes and 'compute': GPU, wall-clock,
                                               train/val seconds, GPU-hours, peak GPU memory, parameters,
                                               inference ms/image at batch 1 and 32)
  checkpoints/run_config_folds<k>_<time>.json  (args, versions, GPU, determinism settings, protocol constants)
  dataset_manifest.json  (under <out-root>; patch counts, source images, SHA-256 of the sorted patch list)
  dataset_patches.csv    (under <out-root>; the full patch list with label and group)

Usage (repository root):
  python scripts/paper/train_protocol_v2.py --model maal_f --folds 0      # one fold
  python scripts/paper/train_protocol_v2.py --model mtlb                   # all five folds
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.model_selection import GroupKFold, GroupShuffleSplit  # noqa: E402
import sklearn  # noqa: E402

import src.utils.common as common  # noqa: E402
from src.utils.common import (  # noqa: E402
    ALIGNMENT_WEIGHT, BATCH_SIZE, IMAGE_SIZE, LEARNING_RATE, N_SPLITS, NUM_EPOCHS, WEIGHT_DECAY,
    CrackDataset, prepare_dataframe, train_one_epoch, validate_one_epoch,
)

ES_PATIENCE = 6          # as in src/utils/common.run_training_pipeline
LR_PATIENCE = 3
LR_FACTOR = 0.5


# --------------------------------------------------------------------------
# Models and losses, exactly as in the main() of each original file
# --------------------------------------------------------------------------
class LogKeysAdapter(torch.nn.Module):
    """Renames the logging keys of the CNNAM loss (attention_bce, attention_dice) to the keys that
    src.utils.common.{train,validate}_one_epoch accumulate (align_bce, align_dice, align = their sum,
    the unweighted alignment term as in src.models.maal). The returned total loss is unchanged."""

    def __init__(self, loss):
        super().__init__()
        self.loss = loss

    def forward(self, *a, **k):
        total, d = self.loss(*a, **k)
        d = dict(d)
        d["align_bce"] = d.pop("attention_bce")
        d["align_dice"] = d.pop("attention_dice")
        d["align"] = d["align_bce"] + d["align_dice"]
        return total, d


def align_weight(name):
    """Weight of the alignment term in the loss: 0 for MTLB (no alignment) and for the control maal_f_l0
    (H-030), ALIGNMENT_WEIGHT for every other model."""
    return 0.0 if name in ("mtlb", "maal_f_l0") else ALIGNMENT_WEIGHT


def make_model_and_loss(name):
    if name == "mtlb":
        from src.models.baseline import MultiTaskNetwork, MultiTaskLoss
        return MultiTaskNetwork(num_classes_cls=2), MultiTaskLoss(w_cls=1.0, w_seg=1.0, w_align=0.0), "common"
    if name == "cnnam":
        from src.models.attention import MultiTaskNetwork, MultiTaskLoss

        class CNNAMForTraining(MultiTaskNetwork):
            """Same modules and state_dict keys as src.models.attention.MultiTaskNetwork. Returns
            (y_cls, y_seg, attention_logits): the 4th output, sigma(attention_logits), is a tensor that
            src.utils.common.validate_one_epoch would read as a list of stage maps. Not used by the loss."""

            def forward(self, x):
                return super().forward(x)[:3]

        return (CNNAMForTraining(num_classes_cls=2),
                LogKeysAdapter(MultiTaskLoss(w_cls=1.0, w_seg=1.0, w_attn=ALIGNMENT_WEIGHT)), "common")
    if name == "cam":
        from src.models.cam_head import MultiTaskNetwork, MultiTaskLoss
        return MultiTaskNetwork(num_classes_cls=2), MultiTaskLoss(w_cls=1.0, w_seg=1.0, w_align=ALIGNMENT_WEIGHT), "common"
    if name in ("maal", "maal_s", "maal_f", "maal_f_l0"):
        from src.models.maal import MultiTaskLoss
        if name == "maal":
            from src.models.maal import MultiTaskNetwork
        elif name == "maal_s":
            from src.models.maal_scaled import MultiTaskNetwork
        else:
            from src.models.maal_faithful import MultiTaskNetwork
        return (MultiTaskNetwork(num_classes_cls=2, fusion_mode='learned_forward'),
                MultiTaskLoss(w_cls=1.0, w_seg=1.0, w_align=align_weight(name)), "common")
    if name == "maal_g":
        from src.models.maal_expI import MultiTaskNetwork, MultiTaskLoss
        return (MultiTaskNetwork(num_classes_cls=2, fusion_mode='learned_forward'),
                MultiTaskLoss(w_cls=1.0, w_seg=1.0, w_align=ALIGNMENT_WEIGHT, num_scales=4), "maal_loop")
    raise ValueError(name)


MODELS = ("mtlb", "cnnam", "cam", "maal", "maal_s", "maal_g", "maal_f", "maal_f_l0")


# --------------------------------------------------------------------------
# Reproducibility helpers
# --------------------------------------------------------------------------
def seed_everything(seed, deterministic=True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    if deterministic:
        torch.backends.cudnn.deterministic = True
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)


def worker_init_fn(worker_id):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def dataset_manifest(df, out_root, raw_dir=None):
    rows = df.sort_values("filename")[["filename", "group", "label"]].to_dict("records")
    listing = "\n".join(f"{r['filename']},{r['group']},{r['label']}" for r in rows)
    man = {
        "n_patches": int(len(df)),
        "n_positive": int((df["label"] == 1).sum()),
        "n_negative": int((df["label"] == 0).sum()),
        "n_source_images": int(df["group"].nunique()),
        "n_source_images_with_positive": int(df.loc[df["label"] == 1, "group"].nunique()),
        "patches_per_source_image": {"min": int(df.groupby("group").size().min()),
                                     "median": float(df.groupby("group").size().median()),
                                     "max": int(df.groupby("group").size().max())},
        "sha256_sorted_patch_list": sha256_text(listing),
    }
    if raw_dir:
        import cv2
        # same selection rule as src/data/prepare_dataset.py: *.jpg with 'BW'/'bw' in the path are masks,
        # with 'rgb'/'RGB' are images, and an image is used only if a mask has the same stem
        jpgs = sorted(set(Path(raw_dir).rglob("*.jpg")) | set(Path(raw_dir).rglob("*.JPG")))
        mask_stems = {q.stem for q in jpgs if "BW" in str(q) or "bw" in str(q)}
        images = [q for q in jpgs if not ("BW" in str(q) or "bw" in str(q)) and ("rgb" in str(q) or "RGB" in str(q))
                  and q.stem in mask_stems]
        sizes, stems = {}, []
        for p in images:
            im = cv2.imread(str(p))
            if im is not None:
                key = f"{im.shape[1]}x{im.shape[0]}"
                sizes[key] = sizes.get(key, 0) + 1
                stems.append(p.stem)
        man["raw_dir"] = str(raw_dir)
        man["raw_n_images"] = len(stems)
        man["raw_image_resolutions"] = sizes
        # the group of a patch is the file-name prefix before the first '_' (src.utils.common.prepare_dataframe);
        # a source name containing '_' would merge several photographs into one group
        man["raw_names_with_underscore"] = sorted(s for s in stems if "_" in s)
        man["raw_names_with_same_prefix"] = int(len(stems) - len({s.split("_")[0] for s in stems}))
    out_root.mkdir(parents=True, exist_ok=True)
    # several array tasks write the same content: write to a private temp file, then rename atomically
    tag = f"{os.getpid()}_{os.environ.get('SLURM_ARRAY_TASK_ID', '0')}"
    tmp = out_root / f".dataset_manifest.{tag}.tmp"
    tmp.write_text(json.dumps(man, indent=2))
    os.replace(tmp, out_root / "dataset_manifest.json")
    tmp = out_root / f".dataset_patches.{tag}.tmp"
    write_csv(tmp, rows, ["filename", "group", "label"])
    os.replace(tmp, out_root / "dataset_patches.csv")
    return man


def environment():
    return {
        "python": platform.python_version(), "platform": platform.platform(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "sklearn": sklearn.__version__, "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "gpu_count": torch.cuda.device_count(),
    }


def save_atomic(state, path):
    """torch.save to a temporary file, then rename: a job killed while writing (preemption) never leaves a
    truncated checkpoint behind."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def rng_state(gen):
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
          "loader_generator": gen.get_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st, gen):
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    gen.set_state(st["loader_generator"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def measure_inference(model, dataset, device, n_images=50, warmup=10, batch=32):
    """Inference cost of one forward pass (all outputs), in the precision used for validation (AMP as in
    src.utils.common.validate_one_epoch). Uses inner-validation images only (timing does not read labels or
    the test fold). Returns ms per image at batch size 1 (latency) and at batch size `batch` (throughput)."""
    model.eval()
    n = min(n_images, len(dataset))
    if n == 0:
        return {}
    xs = torch.stack([dataset[i][0] for i in range(n)]).to(device)
    amp = dict(enabled=common.USE_AUTOCAST, device_type=device)
    with torch.autocast(**amp):
        for i in range(min(warmup, n)):
            model(xs[i:i + 1])
        sync(device)
        t0 = time.perf_counter()
        for i in range(n):
            model(xs[i:i + 1])
        sync(device)
        bs1 = (time.perf_counter() - t0) / n
        xb = xs[:min(batch, n)].repeat((batch + n - 1) // n, 1, 1, 1)[:batch] if n < batch else xs[:batch]
        model(xb)
        sync(device)
        reps = 5
        t0 = time.perf_counter()
        for _ in range(reps):
            model(xb)
        sync(device)
        bsb = (time.perf_counter() - t0) / (reps * xb.shape[0])
    return {"inference_ms_per_image_bs1": round(1000 * bs1, 3),
            f"inference_ms_per_image_bs{batch}": round(1000 * bsb, 3),
            "inference_timing_images": n, "inference_precision": "amp" if common.USE_AUTOCAST and device == "cuda" else "fp32"}


# --------------------------------------------------------------------------
# One fold
# --------------------------------------------------------------------------
def train_fold(model_name, fold, train_df, test_df, args, ckpt_root):
    fold_dir = ckpt_root / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    if (fold_dir / "fold_summary.json").exists() and not args.overwrite:
        print(f"[skip] {model_name} fold {fold}: fold_summary.json exists (use --overwrite to retrain)")
        return json.loads((fold_dir / "fold_summary.json").read_text())

    fold_seed = args.seed + fold
    seed_everything(fold_seed, not args.no_deterministic)

    # inner validation split by source image, drawn only from the training folds
    gss = GroupShuffleSplit(n_splits=1, test_size=args.inner_frac, random_state=fold_seed)
    tr_idx, iv_idx = next(gss.split(train_df, train_df["label"], train_df["group"]))
    tr_df, iv_df = train_df.iloc[tr_idx], train_df.iloc[iv_idx]
    assert set(tr_df["group"]).isdisjoint(iv_df["group"]), "inner split leaks source images"
    assert set(train_df["group"]).isdisjoint(test_df["group"]), "outer split leaks source images"
    if (iv_df["label"] == 1).sum() == 0 or (iv_df["label"] == 0).sum() == 0:
        raise RuntimeError(f"inner validation split of fold {fold} lacks a class; change --inner-frac or --seed")

    roles = ([{**r, "role": "train"} for r in tr_df[["filename", "group", "label"]].to_dict("records")] +
             [{**r, "role": "inner_val"} for r in iv_df[["filename", "group", "label"]].to_dict("records")] +
             [{**r, "role": "test"} for r in test_df[["filename", "group", "label"]].to_dict("records")])
    write_csv(fold_dir / "split_manifest.csv", sorted(roles, key=lambda r: r["filename"]),
              ["filename", "group", "label", "role"])

    device = common.DEVICE
    nw = common.NUM_WORKERS if args.num_workers is None else args.num_workers
    gen = torch.Generator()
    gen.manual_seed(fold_seed)
    # persistent_workers=False below: the workers are re-created every epoch, so their seeds come from `gen`
    # (saved in every checkpoint) and a run resumed after preemption sees the same batches and augmentations
    # as an uninterrupted run.
    pin = device == "cuda"
    train_loader = DataLoader(CrackDataset(tr_df, img_size=IMAGE_SIZE, augment=True), batch_size=BATCH_SIZE,
                              shuffle=True, num_workers=nw, pin_memory=pin, persistent_workers=False,
                              worker_init_fn=worker_init_fn, generator=gen)
    val_loader = DataLoader(CrackDataset(iv_df, img_size=IMAGE_SIZE, augment=False), batch_size=BATCH_SIZE,
                            shuffle=False, num_workers=nw, pin_memory=pin, persistent_workers=False,
                            worker_init_fn=worker_init_fn)

    model, criterion, loop = make_model_and_loss(model_name)
    model, criterion = model.to(device), criterion.to(device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    n_params_loss = int(sum(p.numel() for p in criterion.parameters()))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    params = list(model.parameters()) + (list(criterion.parameters()) if loop == "maal_loop" else [])
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=LR_FACTOR,
                                                           patience=LR_PATIENCE)
    scaler = torch.cuda.amp.GradScaler(enabled=common.USE_AUTOCAST and device == "cuda")

    if loop == "maal_loop":
        from src.utils.train_maal import train_one_epoch_maal, validate_one_epoch_maal

    hist, best_iou, best_epoch, es_wait = [], -1.0, -1, 0
    start_epoch, prior_seconds, resumes = 0, 0.0, []
    n_epochs = args.max_epochs or NUM_EPOCHS
    last_path = fold_dir / "last.pt"
    if last_path.exists() and not args.overwrite:
        # resume after preemption / time limit: restore everything saved at the end of the last finished epoch
        ck = torch.load(last_path, map_location=device, weights_only=False)
        if ck.get("protocol") == "v2" and "rng" in ck and ck.get("seed") == fold_seed:
            model.load_state_dict(ck["model_state"])
            optimizer.load_state_dict(ck["optimizer_state"])
            scheduler.load_state_dict(ck["scheduler_state"])
            scaler.load_state_dict(ck["scaler_state"])
            if loop == "maal_loop":
                criterion.load_state_dict(ck["criterion_state"])
            hist, best_iou, best_epoch, es_wait = ck["history"], ck["best_inner_val_iou"], ck["best_epoch"], ck["es_wait"]
            start_epoch, prior_seconds = ck["epoch"] + 1, ck["elapsed_seconds"]
            resumes = ck.get("resumes", []) + [start_epoch]
            set_rng_state(ck["rng"], gen)
            print(f"[{model_name} f{fold}] resuming after epoch {start_epoch} (last.pt)", flush=True)
        del ck
    t_fold = time.time() - prior_seconds
    if es_wait >= ES_PATIENCE:
        start_epoch = n_epochs  # early stopping had already been reached before the interruption
    for epoch in range(start_epoch, n_epochs):
        t0 = time.time()
        if loop == "common":
            t_loss, t_acc, t_iou = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, epoch=epoch)
            sync(device)
            t_train = time.time() - t0
            v = validate_one_epoch(model, val_loader, criterion, device, epoch=epoch)
            v_loss, v_acc, v_f1, v_iou = v[0], v[1], v[2], v[3]
        else:
            t_loss, t_acc, t_iou, _ = train_one_epoch_maal(model, train_loader, optimizer, criterion, device, scaler, epoch=epoch)
            sync(device)
            t_train = time.time() - t0
            v = validate_one_epoch_maal(model, val_loader, criterion, device, epoch=epoch)
            v_loss, v_acc, v_f1, v_iou = v[0], v[1], v[2], v[5]
        sync(device)
        scheduler.step(v_iou)
        is_best = v_iou > best_iou
        if is_best:
            best_iou, best_epoch, es_wait = float(v_iou), epoch, 0
        else:
            es_wait += 1
        row = {"epoch": epoch + 1, "train_loss": t_loss, "train_acc": t_acc, "train_iou": t_iou,
               "inner_val_loss": v_loss, "inner_val_acc": v_acc, "inner_val_f1": v_f1, "inner_val_iou": v_iou,
               "lr": optimizer.param_groups[0]["lr"], "is_best": int(is_best), "seconds": round(time.time() - t0, 1),
               "train_seconds": round(t_train, 1), "val_seconds": round(time.time() - t0 - t_train, 1)}
        hist.append(row)
        state = {"protocol": "v2", "model_name": model_name, "fold": fold, "epoch": epoch,
                 "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                 "scaler_state": scaler.state_dict(), "scheduler_state": scheduler.state_dict(),
                 "best_inner_val_iou": best_iou, "best_epoch": best_epoch, "es_wait": es_wait, "seed": fold_seed,
                 "history": hist, "elapsed_seconds": time.time() - t_fold, "resumes": resumes,
                 "rng": rng_state(gen)}
        if loop == "maal_loop":
            state["criterion_state"] = criterion.state_dict()
        if hasattr(model, "fusion_conv"):
            state["fusion_weights"] = model.fusion_conv.weight.data.cpu()
        if is_best:
            save_atomic(state, fold_dir / "best.pt")
        save_atomic(state, last_path)
        write_csv(fold_dir / "history.csv", hist, list(row.keys()))
        print(f"[{model_name} f{fold}] epoch {epoch + 1}: train_loss {t_loss:.4f} inner_val_iou {v_iou:.4f}"
              f"{' *' if is_best else ''} ({row['seconds']} s)", flush=True)
        if es_wait >= ES_PATIENCE:
            print(f"[{model_name} f{fold}] early stopping after {ES_PATIENCE} epochs without improvement")
            break

    wall = time.time() - t_fold
    timing = measure_inference(model, val_loader.dataset, device, n_images=args.timing_images)
    cuda = device == "cuda"
    compute = {
        "device": device, "gpu_name": torch.cuda.get_device_name(0) if cuda else None, "gpus_used": 1 if cuda else 0,
        "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"), "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "n_params_model": n_params, "n_params_loss": n_params_loss,
        "peak_gpu_memory_allocated_gb": round(torch.cuda.max_memory_allocated() / 1024 ** 3, 3) if cuda else None,
        "peak_gpu_memory_reserved_gb": round(torch.cuda.max_memory_reserved() / 1024 ** 3, 3) if cuda else None,
        "train_seconds_total": round(sum(h["train_seconds"] for h in hist), 1),
        "val_seconds_total": round(sum(h["val_seconds"] for h in hist), 1),
        "mean_train_epoch_seconds": round(float(np.mean([h["train_seconds"] for h in hist])), 2),
        "train_images_per_second": round(len(tr_df) * len(hist) / max(1e-9, sum(h["train_seconds"] for h in hist)), 2),
        "gpu_hours": round(wall / 3600, 4) if cuda else 0.0,
        **timing,
    }
    summary = {"model": model_name, "fold": fold, "seed": fold_seed, "best_epoch": best_epoch + 1,
               "best_inner_val_iou": best_iou, "epochs_run": len(hist),
               "wall_clock_seconds": round(wall, 1), "resumed_at_epochs": resumes, "compute": compute,
               "n_train": int(len(tr_df)), "n_inner_val": int(len(iv_df)), "n_test": int(len(test_df)),
               "n_groups_train": int(tr_df["group"].nunique()), "n_groups_inner_val": int(iv_df["group"].nunique()),
               "n_groups_test": int(test_df["group"].nunique()),
               "selection": "best inner-validation segmentation IoU; the test fold is not read during training",
               "finished": dt.datetime.now().isoformat(timespec="seconds")}
    (fold_dir / "fold_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=MODELS)
    p.add_argument("--folds", nargs="+", type=int, default=list(range(N_SPLITS)))
    p.add_argument("--dataset-dir", default="processed_dataset_MTL")
    p.add_argument("--raw-dir", default=None, help="optional: original images, to record their resolutions")
    p.add_argument("--out-root", default="resultados_cluster/protocol_v2")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--inner-frac", type=float, default=0.15,
                   help="fraction of the training source images held out for checkpoint selection")
    p.add_argument("--num-workers", type=int, default=None)
    p.add_argument("--max-epochs", type=int, default=None, help="smoke tests only; default NUM_EPOCHS")
    p.add_argument("--no-deterministic", action="store_true")
    p.add_argument("--timing-images", type=int, default=50,
                   help="inner-validation images used to time inference after training (0 = skip)")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    df = prepare_dataframe(args.dataset_dir)
    if len(df) == 0:
        raise SystemExit(f"Dataset '{args.dataset_dir}' is empty or not found.")
    # Fixed row order (os.scandir order depends on the file system). GroupKFold assigns whole source
    # images to folds from the group sizes, so the fold membership is the one used by the evaluator.
    df = df.sort_values("filename").reset_index(drop=True)

    out_root = Path(args.out_root)
    man = dataset_manifest(df, out_root, args.raw_dir)
    ckpt_root = out_root / args.model / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    cfg = {"started": dt.datetime.now().isoformat(timespec="seconds"), "argv": sys.argv, "args": vars(args),
           "environment": environment(), "dataset": man,
           "protocol": {"outer_split": f"GroupKFold(n_splits={N_SPLITS}) on source image",
                        "inner_split": f"GroupShuffleSplit(test_size={args.inner_frac}, random_state=seed+fold)",
                        "IMAGE_SIZE": IMAGE_SIZE, "BATCH_SIZE": BATCH_SIZE, "NUM_EPOCHS": args.max_epochs or NUM_EPOCHS,
                        "LEARNING_RATE": LEARNING_RATE, "WEIGHT_DECAY": WEIGHT_DECAY,
                        "ReduceLROnPlateau": {"mode": "max", "factor": LR_FACTOR, "patience": LR_PATIENCE},
                        "early_stopping_patience": ES_PATIENCE, "ALIGNMENT_WEIGHT": ALIGNMENT_WEIGHT,
                        "alignment_weight_used": align_weight(args.model),
                        "AMP": bool(common.USE_AUTOCAST), "deterministic": not args.no_deterministic}}
    (ckpt_root / f"run_config_folds{'-'.join(map(str, args.folds))}_{dt.datetime.now().strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg["environment"]), flush=True)

    gkf = GroupKFold(n_splits=N_SPLITS)
    for fold, (train_idx, test_idx) in enumerate(gkf.split(df, df["label"], df["group"])):
        if fold not in args.folds:
            continue
        s = train_fold(args.model, fold, df.iloc[train_idx], df.iloc[test_idx], args, ckpt_root)
        print(json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
