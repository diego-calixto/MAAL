#!/usr/bin/env python3
"""
scripts/paper/eval_faithfulness.py
==================================
Per-image evaluation of task metrics and explanation metrics (plausibility,
faithfulness and sanity) for the MAAL paper (ICML 2027).

Design goals
------------
* Every number written to disk is computed by this script from the trained
  checkpoints and the dataset on the machine where it runs. Nothing is
  estimated, imputed or copied from other files. If something cannot be
  computed (missing checkpoint, failed map), the script records the failure
  and moves on; it never writes a placeholder value.
* All partial results are written per image and flushed to disk as they are
  produced, so an interrupted job keeps everything computed so far and can be
  resumed (completed folds are skipped).
* No existing file of the repository is modified. Existing modules are only
  imported (model definitions, dataset, metric formulas, experiment config).

Map sources (same names in all outputs)
---------------------------------------
gradcam_cls         Grad-CAM of the classification logit of the crack class
                    (class 1) at --cls-target-layer (default: encoder.layer4).
                    Available for every model -> the comparable explanation of
                    the classifier.
intrinsic           sigmoid of the model's own map (outputs[2]: MAAL fused map,
                    CAM head, attention logits), upsampled as in
                    scripts/evaluate_all_metrics.py. Only for models that
                    return >= 3 outputs.
gradcam_seg_legacy  Grad-CAM of the segmentation output (target 'soft') at
                    encoder.layer4[-1].conv3, i.e. exactly what
                    scripts/evaluate_all_metrics.py used for the baseline.
                    Kept only to reconcile with the existing tables.

Outputs (under --out-dir/<run-id>/)
-----------------------------------
run_metadata.json                       args, versions, host, git commit, GPU
splits.csv                              fold, df_index, filename, group, label
<Experiment>/fold_<k>/checkpoint_info.json   path, sha256, load report
<Experiment>/fold_<k>/task_per_image.csv     every validation image
<Experiment>/fold_<k>/xai_per_image.csv      every positive image x map source
<Experiment>/fold_<k>/curves.jsonl           insertion/deletion curves
<Experiment>/fold_<k>/sanity_per_image.csv   cascading randomization
<Experiment>/fold_<k>/rightreasons_per_image.csv  region-removal test per positive image:
                                             p(crack) and log-odds for original / crack-only /
                                             crack-removed / all-zero / equal-area random background
                                             removed, and 2-player Shapley values (crack vs background)
<Experiment>/fold_<k>/maps_subset.npz        maps for figures (subset)
<Experiment>/fold_<k>/legacy_consistency.json  recomputed legacy fold metrics
<Experiment>/fold_<k>/stage_decomposition_per_image.csv   (MAAL, MAAL-G, MAAL-F) v_l, spatial mean of
                                              v_l*A_l per stage, logit margin; for MAAL-F the residual of
                                              z = mean(S) + b (must be ~0)
<Experiment>/fold_<k>/fold_summary.json      means computed from the CSVs above
<Experiment>/fold_<k>/DONE                   written last; enables resume
errors.log                              every failure, with traceback

Usage (from the repository root)
--------------------------------
python scripts/paper/eval_faithfulness.py --experiments baseline Attention CAM MAAL
python scripts/paper/eval_faithfulness.py --smoke-test   # 2 images per fold
python scripts/paper/eval_faithfulness.py --experiments MAAL MAAL_F \
       --external-dataset-dir processed_external_X --external-name X    # o.o.d. test set

Additions (v2, K2/K3)
---------------------
* MAAL_F (src/models/maal_faithful.py) is evaluated like the other models (EXTRA_CONFIGS).
* xai_per_image.csv gains: map_entropy_norm (Shannon entropy of the map normalised by
  log(#pixels); 1 = uniform map), topk_pixels and p_topk_removed (crack probability after
  zeroing the k most salient pixels, k = area of the dilated GT mask, i.e. the same area
  that is removed in the crack-removed condition of rightreasons_per_image.csv).
* External mode (--external-dataset-dir): every fold model is evaluated on the WHOLE external
  set (no GroupKFold split; df_index = row of the external dataframe). Outputs go to
  <run-id>/external_<name>/...; legacy consistency is skipped and the sanity check is off
  unless --external-sanity is given.
"""
import argparse
import copy
import csv
import datetime as dt
import hashlib
import importlib.util
import json
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from sklearn.model_selection import GroupKFold  # noqa: E402

from src.utils.common import (  # noqa: E402
    IMAGE_SIZE,
    CrackDataset,
    prepare_dataframe,
    calculate_iou,
    calculate_dice,
    calculate_pixel_accuracy,
    calculate_binary_iou,
    calculate_insertion_deletion_score,
)
from src.saliency.utils import make_model, resolve_target_layer  # noqa: E402


# --------------------------------------------------------------------------
# Experiment configuration: imported from the existing evaluator so that the
# checkpoint paths and model types are exactly the ones used for the tables.
# --------------------------------------------------------------------------
def load_experiment_configs():
    path = ROOT_DIR / "scripts" / "evaluate_all_metrics.py"
    spec = importlib.util.spec_from_file_location("legacy_evaluate_all_metrics", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EXPERIMENT_CONFIGS


# Models created for the paper (not in the legacy evaluator). Never overrides a legacy key.
EXTRA_CONFIGS = {
    "MAAL_F": {
        "model_type": "maal_faithful",
        "checkpoint_pattern": "maal_faithful/checkpoints/fold_{fold}/best.pt",
    },
    # src/models/maal.py re-trained with scripts/paper/train_maal_faithful.py --model maal (seeded)
    "MAAL_R": {
        "model_type": "maal",
        "checkpoint_pattern": "maal_retrain/checkpoints/fold_{fold}/best.pt",
    },
}
# Protocol v2 (H-014): every model re-trained by scripts/paper/train_protocol_v2.py with seeds and a
# checkpoint chosen on an inner validation split of the training folds (the test fold is never read).
for _key, _dir, _type in (("V2_MTLB", "mtlb", "baseline"), ("V2_CNNAM", "cnnam", "attention"),
                          ("V2_CAM", "cam", "cam_head"), ("V2_MAAL", "maal", "maal"),
                          ("V2_MAAL_S", "maal_s", "maal_scaled"), ("V2_MAAL_G", "maal_g", "maal_expi"),
                          ("V2_MAAL_F", "maal_f", "maal_faithful"),
                          ("V2_MAAL_F_L0", "maal_f_l0", "maal_faithful")):   # MAAL-F, lambda = 0 (H-030)
    EXTRA_CONFIGS[_key] = {"model_type": _type,
                           "checkpoint_pattern": f"protocol_v2/{_dir}/checkpoints/fold_{{fold}}/best.pt"}


def build_model(model_type):
    if model_type == "maal_faithful":
        from src.models.maal_faithful import MultiTaskNetwork as MAALFaithful
        return MAALFaithful(num_classes_cls=2)
    if model_type == "maal_scaled":
        from src.models.maal_scaled import MultiTaskNetwork as MAALScaled
        return MAALScaled(num_classes_cls=2)
    return make_model(model_type)


MAP_SOURCES_ALL = ("gradcam_cls", "intrinsic", "gradcam_seg_legacy")
LEGACY_SEG_LAYER = "encoder.layer4[-1].conv3"
CRACK_CLASS = 1


# --------------------------------------------------------------------------
# Utilities: provenance, logging, incremental CSV
# --------------------------------------------------------------------------
def sha256_file(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def git_info():
    def run(cmd):
        try:
            return subprocess.check_output(cmd, cwd=ROOT_DIR, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None
    status = run(["git", "status", "--porcelain"])
    return {
        "commit": run(["git", "rev-parse", "HEAD"]),
        "dirty_files": None if status is None else len([l for l in status.splitlines() if l.strip()]),
    }


def now():
    return dt.datetime.now().isoformat(timespec="seconds")


class ErrorLog:
    def __init__(self, path):
        self.path = path

    def write(self, context, exc=None):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(f"[{now()}] {context}\n")
            if exc is not None:
                f.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
            f.write("\n")
        print(f"    [ERROR] {context}" + (f": {exc}" if exc is not None else ""))


class IncrementalCSV:
    """Appends rows and flushes immediately; header written once."""

    def __init__(self, path, fieldnames):
        self.path = Path(path)
        self.fieldnames = fieldnames
        new = not self.path.exists()
        self.f = open(self.path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=fieldnames)
        if new:
            self.w.writeheader()
            self.f.flush()

    def write(self, row):
        self.w.writerow({k: row.get(k, "") for k in self.fieldnames})
        self.f.flush()

    def close(self):
        self.f.close()


def read_csv_rows(path):
    if not Path(path).exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------
# Model loading with an explicit load report (never silently random layers)
# --------------------------------------------------------------------------
def load_model_strict(checkpoint_path, model_type, device, allow_nonstrict=False):
    try:
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:  # older torch without weights_only
        ckpt = torch.load(checkpoint_path, map_location=device)
    if "model_state" not in ckpt:
        raise KeyError("checkpoint has no 'model_state'")
    model = build_model(model_type).to(device)
    result = model.load_state_dict(ckpt["model_state"], strict=False)
    missing = list(result.missing_keys)
    unexpected = list(result.unexpected_keys)
    if "fusion_weights" in ckpt and hasattr(model, "fusion_conv"):
        model.fusion_conv.weight.data.copy_(ckpt["fusion_weights"].to(device))
        missing = [k for k in missing if k != "fusion_conv.weight"]
    report = {
        "missing_keys": missing,
        "unexpected_keys": unexpected,
        "checkpoint_fold": ckpt.get("fold"),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_best_iou": (float(ckpt["best_iou"]) if "best_iou" in ckpt else
                                float(ckpt["best_v_iou"]) if "best_v_iou" in ckpt else
                                float(ckpt["best_inner_val_iou"]) if "best_inner_val_iou" in ckpt else None),
        # provenance fingerprint: which training code produced this file
        #   'best_v_iou' + 'fusion_weights'        -> src.utils.common.run_training_pipeline
        #   'best_iou' + 'criterion_state' (alpha) -> src.utils.train_maal.run_maal_training_pipeline
        "checkpoint_keys": sorted(str(k) for k in ckpt.keys()),
        "criterion_state": ({k: [float(x) for x in v.flatten().tolist()] for k, v in ckpt["criterion_state"].items()
                             if hasattr(v, "flatten")} if isinstance(ckpt.get("criterion_state"), dict) else None),
        "fusion_conv_weight": ([float(x) for x in ckpt["model_state"]["fusion_conv.weight"].flatten().tolist()]
                               if "fusion_conv.weight" in ckpt["model_state"] else None),
    }
    if (missing or unexpected) and not allow_nonstrict:
        raise RuntimeError(f"Non-strict checkpoint load (missing={missing[:5]}, unexpected={unexpected[:5]}). "
                           f"Refusing to evaluate partially random weights; use --allow-nonstrict to override.")
    model.eval()
    return model, report


# --------------------------------------------------------------------------
# Saliency maps
# --------------------------------------------------------------------------
def normalize_minmax(maps):
    """Per-image min-max to [0,1]; constant maps become zeros (same rule as
    src.saliency.utils.normalize_map). maps: [B,1,H,W]."""
    b = maps.shape[0]
    flat = maps.view(b, -1)
    mn = flat.min(dim=1, keepdim=True)[0]
    mx = flat.max(dim=1, keepdim=True)[0]
    rng = mx - mn
    out = torch.where(rng > 0, (flat - mn) / torch.where(rng > 0, rng, torch.ones_like(rng)), torch.zeros_like(flat))
    return out.clamp(0, 1).view_as(maps)


def gradcam_batch(model, images, target_layer, target_fn):
    """Generic batched Grad-CAM. target_fn(outputs) -> scalar (sum over batch;
    samples are independent because the model is in eval mode)."""
    store = {}

    def hook(_m, _i, out):
        store["act"] = out

    handle = target_layer.register_forward_hook(hook)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            outputs = model(images)
            act = store["act"]
            score = target_fn(outputs)
            grads = torch.autograd.grad(score, act)[0]
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
            cam = F.interpolate(cam, size=images.shape[2:], mode="bilinear", align_corners=False)
    finally:
        handle.remove()
    return normalize_minmax(cam.detach())


def target_cls_logit(outputs):
    return outputs[0][:, CRACK_CLASS].sum()


def target_seg_soft(outputs):
    y_seg = outputs[1]
    if y_seg.shape[1] != 1:
        y_seg = y_seg[:, 0:1]
    return (y_seg * torch.sigmoid(y_seg)).sum()


def intrinsic_batch(model, images):
    with torch.no_grad():
        outputs = model(images)
        if len(outputs) < 3:
            return None
        logits = outputs[2]
        up = F.interpolate(logits, size=images.shape[2:], mode="bilinear", align_corners=True)
        return torch.sigmoid(up)


def compute_maps(model, images, sources, cls_layer, seg_layer):
    maps = {}
    for src in sources:
        if src == "gradcam_cls":
            maps[src] = gradcam_batch(model, images, cls_layer, target_cls_logit)
        elif src == "gradcam_seg_legacy":
            maps[src] = gradcam_batch(model, images, seg_layer, target_seg_soft)
        elif src == "intrinsic":
            m = intrinsic_batch(model, images)
            if m is not None:
                maps[src] = m
    return maps


def minmax_per_image(x, eps=1e-12):
    """x: [B,1,H,W] -> per-image min-max to [0,1]; a constant map becomes all zeros."""
    b = x.shape[0]
    flat = x.reshape(b, -1)
    lo = flat.min(dim=1, keepdim=True).values
    hi = flat.max(dim=1, keepdim=True).values
    out = (flat - lo) / (hi - lo).clamp_min(eps)
    out = torch.where((hi - lo) > eps, out, torch.zeros_like(out))
    return out.view_as(x)


STAGE_SOURCES = ("stage_contrib_1", "stage_contrib_2", "stage_contrib_3", "stage_contrib_4",
                 "stage_equal", "stage_fused_mm")


def stage_maps_batch(model, images):
    """Training-free stage ablation (post hoc), for models whose fused map is a bias-free 1x1 convolution
    over the per-stage maps (MAAL, MAAL-G, MAAL-F): S = sum_l v_l * A_l holds exactly.
    Returns (maps, info) with maps at input resolution, min-max normalised per image:
      stage_contrib_l : v_l * A_l, the signed contribution of encoder stage l to S   (l = 1..4)
      stage_equal     : mean_l of the normalised contributions (equal-weight counterpart of the learned fusion)
      stage_fused_mm  : S itself under the same normalisation (reference for a like-for-like comparison)
    and info = {"max_abs_err": max |sum_l v_l A_l - fusion_conv(A)|, "v": [v_1..v_L],
                "contrib_mean": [B,L] spatial means of v_l A_l at native resolution}.
    Returns (None, None) for models without this structure (MTLB, CNNAM, CAM)."""
    fusion = getattr(model, "fusion_conv", None)
    if not isinstance(fusion, torch.nn.Conv2d) or fusion.bias is not None or fusion.weight.shape[1] < 2:
        return None, None
    n_st = fusion.weight.shape[1]
    with torch.no_grad():
        out = model(images)
        if len(out) < 4:
            return None, None
        stages = list(out[3])
        if len(stages) == n_st + 1:          # MAAL-G appends the fused map to the stage list
            stages = stages[:n_st]
        if len(stages) != n_st:
            return None, None
        v = fusion.weight.detach().view(-1).float()
        contribs = [v[l] * stages[l].float() for l in range(n_st)]
        s_sum = torch.stack(contribs, 0).sum(0)
        s_ref = fusion(torch.cat(stages, 1)).float()
        info = {"max_abs_err": float((s_sum - s_ref).abs().max().item()),
                "v": [float(x) for x in v.cpu().tolist()],
                "contrib_mean": torch.stack([c.mean(dim=(1, 2, 3)) for c in contribs], 1).cpu().numpy()}
        up = lambda z: F.interpolate(z, size=images.shape[2:], mode="bilinear", align_corners=True)
        maps, normed = {}, []
        for l, c in enumerate(contribs):
            m = minmax_per_image(up(c))
            maps[f"stage_contrib_{l + 1}"] = m
            normed.append(m)
        maps["stage_equal"] = minmax_per_image(torch.stack(normed, 0).mean(0))
        maps["stage_fused_mm"] = minmax_per_image(up(s_sum))
    return maps, info


# --------------------------------------------------------------------------
# Insertion / Deletion (same algorithm as
# src.utils.common.calculate_insertion_deletion_score, batched over steps)
# --------------------------------------------------------------------------
@torch.no_grad()
def class_prob(model, x, target_cls, chunk):
    probs = []
    for i in range(0, x.shape[0], chunk):
        out = model(x[i:i + chunk])
        out = out[0] if isinstance(out, (list, tuple)) else out
        probs.append(torch.softmax(out.float(), dim=1)[:, target_cls])
    return torch.cat(probs)


@torch.no_grad()
def insertion_deletion(model, image, sal, target_cls, steps, chunk):
    """image [1,3,H,W]; sal [H,W]. Returns dict with curves and AUCs.

    deletion        : legacy definition (start = original image; pixels set to 0).
    insertion_legacy: legacy definition (curve starts with the ORIGINAL image's
                      confidence, then inserts pixels into a zero image).
    insertion_std   : standard definition (curve starts with the all-zero image).
    AUC = np.trapz(scores, dx=1/steps), as in the legacy function.
    """
    _, c, h, w = image.shape
    flat = sal.flatten()
    order = torch.argsort(flat, descending=True, stable=True)
    n = flat.numel()
    pps = n // steps
    del_imgs, ins_imgs = [], []
    del_cur = image.clone()
    ins_cur = torch.zeros_like(image)
    for step in range(1, steps + 1):
        idx = order[(step - 1) * pps: (step * pps if step < steps else n)]
        y, x = idx // w, idx % w
        del_cur[0, :, y, x] = 0.0
        ins_cur[0, :, y, x] = image[0, :, y, x]
        del_imgs.append(del_cur.clone())
        ins_imgs.append(ins_cur.clone())
    batch = torch.cat([image, torch.zeros_like(image)] + del_imgs + ins_imgs, dim=0)
    p = class_prob(model, batch, target_cls, chunk).cpu().numpy().astype(float)
    p_orig, p_zero = p[0], p[1]
    p_del = p[2:2 + steps]
    p_ins = p[2 + steps:2 + 2 * steps]
    del_curve = [p_orig] + list(p_del)
    ins_legacy = [p_orig] + list(p_ins)
    ins_std = [p_zero] + list(p_ins)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return {
        "p_original": p_orig,
        "p_all_zero": p_zero,
        "deletion_auc": float(trapz(del_curve, dx=1.0 / steps)),
        "insertion_auc_legacy": float(trapz(ins_legacy, dx=1.0 / steps)),
        "insertion_auc_std": float(trapz(ins_std, dx=1.0 / steps)),
        "deletion_curve": [float(v) for v in del_curve],
        "insertion_curve_std": [float(v) for v in ins_std],
    }


# --------------------------------------------------------------------------
# Plausibility metrics (per image)
# --------------------------------------------------------------------------
def plausibility(sal, mask):
    """sal, mask: [1,1,H,W] tensors on the same device; mask binary."""
    m = (mask > 0.5).float()
    mask_px = int(m.sum().item())
    h, w = sal.shape[2:]
    flat = sal.flatten()
    am = int(torch.argmax(flat).item())
    hit = float(m[0, 0, am // w, am % w].item() > 0.5) if mask_px > 0 else float("nan")
    thr = (sal > 0.5).float()
    iou_thr = float(calculate_binary_iou(thr, m).item())
    if mask_px > 0:
        k = mask_px
        top = torch.zeros_like(flat)
        top[torch.topk(flat, k).indices] = 1.0
        iou_topk = float(calculate_binary_iou(top.view_as(sal), m).item())
    else:
        iou_topk = float("nan")
    s = float(sal.sum().item())
    energy_in = float((sal * m).sum().item() / s) if s > 0 else float("nan")
    yy, xx = torch.meshgrid(torch.arange(h, device=sal.device), torch.arange(w, device=sal.device), indexing="ij")
    if s > 0:
        cy = float((sal[0, 0] * yy).sum().item() / s)
        cx = float((sal[0, 0] * xx).sum().item() / s)
        com_dist = float(np.hypot(cy - (h - 1) / 2, cx - (w - 1) / 2) / np.hypot(h / 2, w / 2))
    else:
        com_dist = float("nan")
    n = flat.numel()
    if s > 0 and n > 1:
        q = flat / s
        q = q[q > 0]
        entropy_norm = float((-(q * torch.log(q)).sum() / np.log(n)).item())
    else:
        entropy_norm = float("nan")
    return {
        "map_entropy_norm": entropy_norm,
        "mask_pixels": mask_px,
        "map_mean": float(sal.mean().item()),
        "map_frac_gt05": float((sal > 0.5).float().mean().item()),
        "pointing_hit": hit,
        "saliency_iou_thr05": iou_thr,
        "saliency_iou_topk": iou_topk,
        "energy_in_mask": energy_in,
        "center_of_mass_dist": com_dist,
    }


# --------------------------------------------------------------------------
# Right-for-the-right-reasons tests (region removal; fill value 0 in the
# normalised input space, the same baseline as insertion/deletion)
# --------------------------------------------------------------------------
def dilate_mask(mask, radius):
    """mask [B,1,H,W] -> binary mask dilated by `radius` pixels (square kernel)."""
    m = (mask > 0.5).float()
    if radius <= 0:
        return m
    return F.max_pool2d(m, kernel_size=2 * radius + 1, stride=1, padding=radius)


@torch.no_grad()
def class_prob_logodds(model, x, chunk):
    """Crack probability and log-odds (logit_crack - logit_background) for a batch."""
    probs, lo = [], []
    for i in range(0, x.shape[0], chunk):
        out = model(x[i:i + chunk])
        out = (out[0] if isinstance(out, (list, tuple)) else out).float()
        probs.append(torch.softmax(out, dim=1)[:, CRACK_CLASS])
        lo.append(out[:, CRACK_CLASS] - out[:, 1 - CRACK_CLASS])
    return torch.cat(probs), torch.cat(lo)


def shapley_two_players(v_empty, v_c, v_b, v_cb):
    """Exact Shapley values of the 2-player game {crack region C, background B}."""
    phi_c = 0.5 * ((v_c - v_empty) + (v_cb - v_b))
    phi_b = 0.5 * ((v_b - v_empty) + (v_cb - v_c))
    den = abs(phi_c) + abs(phi_b)
    share = phi_c / den if den > 0 else float("nan")
    return float(phi_c), float(phi_b), float(share)


@torch.no_grad()
def right_reasons(model, image, mask, dilate_px, rng, chunk):
    """image [1,3,H,W], mask [1,1,H,W]. Five forward passes:
    original | crack only (background zeroed) | crack removed | all zero |
    random background pixels removed (same number of pixels as the crack region)."""
    region = dilate_mask(mask, dilate_px)
    bg = 1.0 - region
    n_region = int(region.sum().item())
    bg_idx = torch.nonzero(bg.flatten() > 0.5).squeeze(1)
    k = min(n_region, int(bg_idx.numel()))
    rand = torch.zeros(region.numel(), device=image.device)
    if k > 0:
        pick = torch.from_numpy(rng.choice(int(bg_idx.numel()), size=k, replace=False)).to(image.device)
        rand[bg_idx[pick]] = 1.0
    rand = rand.view_as(region)
    batch = torch.cat([image, image * region, image * bg, torch.zeros_like(image), image * (1.0 - rand)])
    p, lo = class_prob_logodds(model, batch, chunk)
    p, lo = p.cpu().numpy().astype(float), lo.cpu().numpy().astype(float)
    names = ("original", "crack_only", "crack_removed", "all_zero", "random_bg_removed")
    row = {"region_pixels": n_region, "random_pixels": k}
    for i, nm in enumerate(names):
        row[f"p_{nm}"] = p[i]
        row[f"logodds_{nm}"] = lo[i]
    for kind, v in (("prob", p), ("logodds", lo)):
        c, b, s = shapley_two_players(v[3], v[1], v[2], v[0])
        row[f"shapley_crack_{kind}"], row[f"shapley_bg_{kind}"], row[f"shapley_share_{kind}"] = c, b, s
    row["drop_crack_removed"] = p[0] - p[2]
    row["drop_random_bg_removed"] = p[0] - p[4]
    return row


@torch.no_grad()
def topk_removed_prob(model, image, sal, k, chunk):
    """Crack probability after zeroing the k most salient pixels of sal [H,W]."""
    if k <= 0:
        return float("nan")
    flat = sal.flatten()
    idx = torch.topk(flat, k).indices
    keep = torch.ones_like(flat)
    keep[idx] = 0.0
    x = image * keep.view(1, 1, *sal.shape)
    return float(class_prob(model, x, CRACK_CLASS, chunk)[0].item())


# --------------------------------------------------------------------------
# Sanity check: cascading model-parameter randomization (Adebayo et al. 2018)
# --------------------------------------------------------------------------
def randomization_groups(model):
    """Top-down cascade: heads (all modules outside encoder/decoder), then
    encoder.layer4 ... encoder.initial. Decoder is never randomized."""
    enc = model.encoder
    head_modules = [m for name, m in model.named_children() if name not in ("encoder", "decoder")]
    groups = [("heads", head_modules)]
    for name in ("layer4", "layer3", "layer2", "layer1", "initial"):
        if hasattr(enc, name):
            groups.append((f"encoder.{name}", [getattr(enc, name)]))
    return groups


def reinit_modules(modules, seed):
    torch.manual_seed(seed)
    n = 0
    for root in modules:
        for m in root.modules():
            if hasattr(m, "reset_parameters") and callable(m.reset_parameters):
                m.reset_parameters()
                n += 1
            if isinstance(m, nn.modules.batchnorm._BatchNorm):
                m.reset_running_stats()
    return n


def gaussian_window(size=11, sigma=1.5, device="cpu"):
    g = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(a, b, win):
    """SSIM between two [1,1,H,W] maps in [0,1]."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    pad = win.shape[-1] // 2
    mu_a = F.conv2d(a, win, padding=pad)
    mu_b = F.conv2d(b, win, padding=pad)
    saa = F.conv2d(a * a, win, padding=pad) - mu_a ** 2
    sbb = F.conv2d(b * b, win, padding=pad) - mu_b ** 2
    sab = F.conv2d(a * b, win, padding=pad) - mu_a * mu_b
    num = (2 * mu_a * mu_b + c1) * (2 * sab + c2)
    den = (mu_a ** 2 + mu_b ** 2 + c1) * (saa + sbb + c2)
    return float((num / den).mean().item())


def spearman(a, b):
    from scipy.stats import spearmanr
    a = a.flatten().cpu().numpy()
    b = b.flatten().cpu().numpy()
    if np.all(a == a[0]) or np.all(b == b[0]):
        return float("nan")
    return float(spearmanr(a, b).correlation)


# --------------------------------------------------------------------------
# Data / splits (identical to scripts/evaluate_all_metrics.py)
# --------------------------------------------------------------------------
def get_splits(dataset_dir, sort_df):
    df = prepare_dataframe(dataset_dir)
    if len(df) == 0:
        raise ValueError(f"Dataset in '{dataset_dir}' is empty or not found.")
    if sort_df == "filename":
        df = df.sort_values(by="filename").reset_index(drop=True)
    elif sort_df == "path":
        df = df.sort_values(by="path").reset_index(drop=True)
    splits = list(GroupKFold(n_splits=5).split(df, df["label"], df["group"]))
    return df, splits


# --------------------------------------------------------------------------
# Per-fold evaluation
# --------------------------------------------------------------------------
TASK_FIELDS = ["experiment", "fold", "df_index", "filename", "group", "label",
               "pred_class", "prob_crack", "seg_iou", "seg_dice", "seg_pixel_acc", "mask_pixels"]
XAI_FIELDS = ["experiment", "fold", "df_index", "filename", "group", "label", "pred_class", "prob_crack",
              "map_source", "target_layer", "mask_pixels", "map_mean", "map_frac_gt05", "pointing_hit",
              "saliency_iou_thr05", "saliency_iou_topk", "energy_in_mask", "center_of_mass_dist",
              "map_entropy_norm", "topk_pixels", "p_topk_removed",
              "p_original", "p_all_zero", "deletion_auc", "insertion_auc_legacy", "insertion_auc_std",
              "steps", "deletion_auc_reference_fn", "insertion_auc_reference_fn"]
RR_CONDITIONS = ("original", "crack_only", "crack_removed", "all_zero", "random_bg_removed")
RR_FIELDS = (["experiment", "fold", "df_index", "filename", "group", "label", "dilate_px",
              "region_pixels", "random_pixels"]
             + [f"p_{c}" for c in RR_CONDITIONS] + [f"logodds_{c}" for c in RR_CONDITIONS]
             + ["shapley_crack_prob", "shapley_bg_prob", "shapley_share_prob",
                "shapley_crack_logodds", "shapley_bg_logodds", "shapley_share_logodds",
                "drop_crack_removed", "drop_random_bg_removed"])
STAGE_FIELDS = ["experiment", "fold", "df_index", "filename", "group", "label", "logit_margin",
                "decision_bias", "decomposition_residual", "fusion_max_abs_err",
                "v_1", "v_2", "v_3", "v_4", "contrib_mean_1", "contrib_mean_2", "contrib_mean_3", "contrib_mean_4"]
SANITY_FIELDS = ["experiment", "fold", "df_index", "filename", "map_source", "cascade_step",
                 "randomized_group", "spearman", "abs_spearman", "ssim", "prob_crack_randomized"]


def evaluate_fold(exp, cfg, fold, df, splits, args, out_root, errlog):
    fold_dir = out_root / exp / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    if (fold_dir / "DONE").exists() and not args.overwrite:
        print(f"  [RESUME] {exp} fold {fold} already done, skipping.")
        return
    device = args.device
    ckpt_path = Path(args.resultados_dir) / cfg["checkpoint_pattern"].format(fold=fold)
    if not ckpt_path.exists():
        errlog.write(f"{exp} fold {fold}: checkpoint not found at {ckpt_path}")
        return

    t0 = time.time()
    model, load_report = load_model_strict(str(ckpt_path), cfg["model_type"], device, args.allow_nonstrict)
    info = {"experiment": exp, "fold": fold, "model_type": cfg["model_type"],
            "checkpoint_path": str(ckpt_path), "checkpoint_sha256": sha256_file(ckpt_path),
            "checkpoint_mtime": dt.datetime.fromtimestamp(ckpt_path.stat().st_mtime).isoformat(),
            "load_report": load_report, "started": now()}
    (fold_dir / "checkpoint_info.json").write_text(json.dumps(info, indent=2))

    external = bool(args.external_dataset_dir)
    if external:
        val_idx = np.arange(len(df))      # whole external set for every fold model
        val_df = df
    else:
        _, val_idx = splits[fold]
        val_df = df.iloc[val_idx]
    ds = CrackDataset(val_df, img_size=IMAGE_SIZE, augment=False)
    n_val = len(ds) if not args.smoke_test else min(len(ds), 8)

    # ---------------- 1. task metrics, every validation image -------------
    task_csv_path = fold_dir / "task_per_image.csv"
    if task_csv_path.exists():
        task_csv_path.unlink()  # task metrics are cheap: recompute the whole fold
    task_csv = IncrementalCSV(task_csv_path, TASK_FIELDS)
    legacy_batch_iou, legacy_batch_dice, legacy_batch_pix = [], [], []
    bs = args.batch_size
    with torch.no_grad():
        for start in range(0, n_val, bs):
            items = [ds[i] for i in range(start, min(start + bs, n_val))]
            images = torch.stack([it[0] for it in items]).to(device)
            labels = torch.stack([it[1] for it in items]).to(device)
            masks = torch.stack([it[2] for it in items]).to(device)
            outputs = model(images)
            y_cls, y_seg = outputs[0], outputs[1]
            probs = torch.softmax(y_cls.float(), dim=1)[:, CRACK_CLASS]
            preds = torch.argmax(y_cls, dim=1)
            # legacy fold metric = mean over batches of batch means (batch size 32)
            legacy_batch_iou.append(calculate_iou(y_seg, masks).item())
            legacy_batch_dice.append(calculate_dice(y_seg, masks, threshold=0.5, from_logits=True).item())
            legacy_batch_pix.append(calculate_pixel_accuracy(y_seg, masks).item())
            for j in range(images.shape[0]):
                pos = start + j
                row = val_df.iloc[pos]
                task_csv.write({
                    "experiment": exp, "fold": fold, "df_index": int(val_idx[pos]),
                    "filename": row["filename"], "group": row["group"], "label": int(labels[j].item()),
                    "pred_class": int(preds[j].item()), "prob_crack": float(probs[j].item()),
                    "seg_iou": float(calculate_iou(y_seg[j:j + 1], masks[j:j + 1]).item()),
                    "seg_dice": float(calculate_dice(y_seg[j:j + 1], masks[j:j + 1], threshold=0.5, from_logits=True).item()),
                    "seg_pixel_acc": float(calculate_pixel_accuracy(y_seg[j:j + 1], masks[j:j + 1]).item()),
                    "mask_pixels": int(masks[j].sum().item()),
                })
    task_csv.close()
    legacy = {"note": "fold metrics recomputed with the legacy definition (mean of batch means, "
                      f"batch_size={bs}) to check that splits/checkpoints match evaluated_metrics_detailed.csv",
              "IoU": float(np.mean(legacy_batch_iou)), "Dice": float(np.mean(legacy_batch_dice)),
              "Pixel Accuracy": float(np.mean(legacy_batch_pix)), "n_images": n_val}
    if external:
        legacy["note"] = (f"external set '{args.external_name}': fold metrics computed with the legacy "
                          f"definition (mean of batch means, batch_size={bs}); no previous CSV to compare")
    else:
        prev = [r for r in read_csv_rows(Path(args.resultados_dir) / "evaluated_metrics_detailed.csv")
                if r.get("Experiment") == exp and str(r.get("Fold")) == str(fold)]
        if prev:
            legacy["previous_csv"] = {k: float(prev[0][k]) for k in ("IoU", "Dice", "Pixel Accuracy") if k in prev[0]}
            legacy["abs_diff_IoU"] = abs(legacy["IoU"] - legacy["previous_csv"].get("IoU", np.nan))
    (fold_dir / "legacy_consistency.json").write_text(json.dumps(legacy, indent=2))

    # ---------------- 2. XAI metrics, every positive image ----------------
    positives = [p for p in range(len(ds)) if int(val_df.iloc[p]["label"]) == 1]
    positives.sort(key=lambda p: val_df.iloc[p]["filename"])
    if args.max_xai_images > 0:
        positives = positives[:args.max_xai_images]
    if args.smoke_test:
        positives = positives[:2]

    cls_layer = resolve_target_layer(model, args.cls_target_layer)
    seg_layer = resolve_target_layer(model, LEGACY_SEG_LAYER)
    sources = [s for s in args.map_sources]

    xai_csv_path = fold_dir / "xai_per_image.csv"
    done_keys = {(r["df_index"], r["map_source"], r["steps"]) for r in read_csv_rows(xai_csv_path)}
    xai_csv = IncrementalCSV(xai_csv_path, XAI_FIELDS)
    curves_f = open(fold_dir / "curves.jsonl", "a", encoding="utf-8")
    rr_csv_path = fold_dir / "rightreasons_per_image.csv"
    rr_done = {r["df_index"] for r in read_csv_rows(rr_csv_path)}
    rr_csv = IncrementalCSV(rr_csv_path, RR_FIELDS)
    st_csv_path = fold_dir / "stage_decomposition_per_image.csv"
    st_done = {r["df_index"] for r in read_csv_rows(st_csv_path)}
    st_csv = IncrementalCSV(st_csv_path, STAGE_FIELDS) if args.stage_maps == "on" else None
    stage_err_max = 0.0
    saved_maps = {}
    ref_count = {}
    save_n = args.save_maps_n
    xbs = args.xai_batch_size
    for start in range(0, len(positives), xbs):
        chunk_pos = positives[start:start + xbs]
        try:
            items = [ds[p] for p in chunk_pos]
            images = torch.stack([it[0] for it in items]).to(device)
            masks = torch.stack([it[2] for it in items]).to(device)
            with torch.no_grad():
                y_cls_chunk = model(images)[0]
            chunk_probs = torch.softmax(y_cls_chunk.float(), dim=1)[:, CRACK_CLASS].cpu().numpy()
            chunk_preds = torch.argmax(y_cls_chunk, dim=1).cpu().numpy()
            maps = compute_maps(model, images, sources, cls_layer, seg_layer)
        except Exception as e:
            errlog.write(f"{exp} fold {fold}: map generation failed for positions {chunk_pos}", e)
            continue
        st_info = None
        if args.stage_maps == "on":
            try:
                st_maps, st_info = stage_maps_batch(model, images)
                if st_maps is not None:
                    maps.update(st_maps)
                    stage_err_max = max(stage_err_max, st_info["max_abs_err"])
            except Exception as e:
                errlog.write(f"{exp} fold {fold}: stage maps failed for positions {chunk_pos}", e)
                st_info = None
        for j, pos in enumerate(chunk_pos):
            row = val_df.iloc[pos]
            df_index = int(val_idx[pos])
            pred, prob = int(chunk_preds[j]), float(chunk_probs[j])
            region_px = int(dilate_mask(masks[j:j + 1], args.dilate_px).sum().item())
            if st_info is not None and st_csv is not None and str(df_index) not in st_done:
                try:
                    margin = float((y_cls_chunk[j, CRACK_CLASS] - y_cls_chunk[j, 1 - CRACK_CLASS]).float().item())
                    cm = [float(x) for x in st_info["contrib_mean"][j]]
                    dec = getattr(model, "decision", None)
                    b = float(dec.bias.detach().view(-1)[0].item()) if dec is not None and hasattr(dec, "bias") else None
                    st_csv.write({"experiment": exp, "fold": fold, "df_index": df_index,
                                  "filename": row["filename"], "group": row["group"], "label": 1,
                                  "logit_margin": margin, "decision_bias": "" if b is None else b,
                                  # MAAL-F only: z = mean(S) + b, so this residual must be ~0 (exact decomposition)
                                  "decomposition_residual": "" if b is None else margin - (sum(cm) + b),
                                  "fusion_max_abs_err": st_info["max_abs_err"],
                                  **{f"v_{l + 1}": st_info["v"][l] for l in range(min(4, len(st_info["v"])))},
                                  **{f"contrib_mean_{l + 1}": cm[l] for l in range(min(4, len(cm)))}})
                except Exception as e:
                    errlog.write(f"{exp} fold {fold} idx {df_index}: stage decomposition row failed", e)
            if str(df_index) not in rr_done:
                try:
                    rng = np.random.default_rng(args.seed + df_index)
                    rr = right_reasons(model, images[j:j + 1], masks[j:j + 1], args.dilate_px, rng,
                                       args.forward_chunk)
                    rr_csv.write({"experiment": exp, "fold": fold, "df_index": df_index,
                                  "filename": row["filename"], "group": row["group"], "label": 1,
                                  "dilate_px": args.dilate_px, **rr})
                except Exception as e:
                    errlog.write(f"{exp} fold {fold} idx {df_index}: right-reasons test failed", e)
            for src, mp in maps.items():
                sal = mp[j:j + 1]
                if src not in saved_maps:
                    saved_maps[src] = []
                if len(saved_maps[src]) < save_n:
                    saved_maps[src].append((df_index, sal[0, 0].detach().cpu().numpy().astype(np.float16)))
                layer_name = {"gradcam_cls": args.cls_target_layer, "gradcam_seg_legacy": LEGACY_SEG_LAYER,
                              "intrinsic": "outputs[2]"}.get(src, "outputs[3] x fusion_conv.weight (post hoc)")
                src_steps = args.stage_steps if src in STAGE_SOURCES else args.steps
                pl = plausibility(sal, masks[j:j + 1])
                pending = [s for s in src_steps if (str(df_index), src, str(s)) not in done_keys]
                if pending:
                    try:
                        pl["topk_pixels"] = region_px
                        pl["p_topk_removed"] = topk_removed_prob(model, images[j:j + 1], sal[0, 0], region_px,
                                                                 args.forward_chunk)
                    except Exception as e:
                        errlog.write(f"{exp} fold {fold} idx {df_index} {src}: top-k removal failed", e)
                for steps in src_steps:
                    if (str(df_index), src, str(steps)) in done_keys:
                        continue
                    try:
                        idres = insertion_deletion(model, images[j:j + 1], sal[0, 0], CRACK_CLASS, steps, args.forward_chunk)
                    except Exception as e:
                        errlog.write(f"{exp} fold {fold} idx {df_index} {src} steps={steps}: insertion/deletion failed", e)
                        continue
                    ref = {}
                    if ref_count.get((src, steps), 0) < args.verify_reference:
                        # audit: same image through the original sequential implementation
                        try:
                            d_ref, _ = calculate_insertion_deletion_score(model, images[j:j + 1], sal, CRACK_CLASS,
                                                                          steps=steps, mode="deletion")
                            i_ref, _ = calculate_insertion_deletion_score(model, images[j:j + 1], sal, CRACK_CLASS,
                                                                          steps=steps, mode="insertion")
                            ref = {"deletion_auc_reference_fn": float(d_ref),
                                   "insertion_auc_reference_fn": float(i_ref)}
                        except Exception as e:
                            errlog.write(f"{exp} fold {fold} idx {df_index} {src}: reference function failed "
                                         f"(audit only; our values are still written)", e)
                        ref_count[(src, steps)] = ref_count.get((src, steps), 0) + 1
                    xai_csv.write({
                        **ref,
                        "experiment": exp, "fold": fold, "df_index": df_index, "filename": row["filename"],
                        "group": row["group"], "label": 1, "pred_class": pred, "prob_crack": prob,
                        "map_source": src, "target_layer": layer_name, **pl,
                        "p_original": idres["p_original"], "p_all_zero": idres["p_all_zero"],
                        "deletion_auc": idres["deletion_auc"],
                        "insertion_auc_legacy": idres["insertion_auc_legacy"],
                        "insertion_auc_std": idres["insertion_auc_std"], "steps": steps,
                    })
                    curves_f.write(json.dumps({"experiment": exp, "fold": fold, "df_index": df_index,
                                               "map_source": src, "steps": steps,
                                               "deletion_curve": idres["deletion_curve"],
                                               "insertion_curve_std": idres["insertion_curve_std"]}) + "\n")
                    curves_f.flush()
        print(f"    XAI {exp} fold {fold}: {min(start + xbs, len(positives))}/{len(positives)} positives", flush=True)
    xai_csv.close()
    rr_csv.close()
    if st_csv is not None:
        st_csv.close()
    if stage_err_max > 1e-3:
        errlog.write(f"{exp} fold {fold}: stage decomposition error {stage_err_max:.3e} > 1e-3 "
                     f"(sum_l v_l A_l differs from fusion_conv output)", None)
    curves_f.close()
    if saved_maps:
        arrays = {}
        for src, lst in saved_maps.items():
            arrays[f"{src}__df_index"] = np.array([i for i, _ in lst], dtype=np.int64)
            arrays[f"{src}__maps"] = np.stack([m for _, m in lst])
        np.savez_compressed(fold_dir / "maps_subset.npz", **arrays)

    # ---------------- 3. sanity check: cascading randomization ------------
    sanity_path = fold_dir / "sanity_per_image.csv"
    run_sanity = args.sanity_images != 0 and (not external or args.external_sanity)
    if run_sanity and not sanity_path.exists():
        sanity_pos = positives[:args.sanity_images] if args.sanity_images > 0 else positives
        if args.smoke_test:
            sanity_pos = sanity_pos[:2]
        sanity_csv = IncrementalCSV(sanity_path.with_suffix(".partial.csv"), SANITY_FIELDS)
        win = gaussian_window(device=device)
        try:
            items = [ds[p] for p in sanity_pos]
            images_all = torch.stack([it[0] for it in items]).to(device)
            orig_maps = {}
            for s in range(0, len(sanity_pos), xbs):
                part = compute_maps(model, images_all[s:s + xbs], sources, cls_layer, seg_layer)
                for src, mp in part.items():
                    orig_maps.setdefault(src, []).append(mp)
            orig_maps = {k: torch.cat(v) for k, v in orig_maps.items()}
            rmodel = copy.deepcopy(model)
            for step, (gname, modules) in enumerate(randomization_groups(rmodel), start=1):
                reinit_modules(modules, seed=args.seed + step)
                rmodel.eval()
                r_cls = resolve_target_layer(rmodel, args.cls_target_layer)
                r_seg = resolve_target_layer(rmodel, LEGACY_SEG_LAYER)
                rand_maps, rprobs = {}, []
                for s in range(0, len(sanity_pos), xbs):
                    part = compute_maps(rmodel, images_all[s:s + xbs], sources, r_cls, r_seg)
                    for src, mp in part.items():
                        rand_maps.setdefault(src, []).append(mp)
                    rprobs.append(class_prob(rmodel, images_all[s:s + xbs], CRACK_CLASS, args.forward_chunk))
                rand_maps = {k: torch.cat(v) for k, v in rand_maps.items()}
                rprobs = torch.cat(rprobs).cpu().numpy()
                for src in orig_maps:
                    if src not in rand_maps:
                        continue
                    for j, pos in enumerate(sanity_pos):
                        a = normalize_minmax(orig_maps[src][j:j + 1])
                        b = normalize_minmax(rand_maps[src][j:j + 1])
                        rho = spearman(a, b)
                        sanity_csv.write({
                            "experiment": exp, "fold": fold, "df_index": int(val_idx[pos]),
                            "filename": val_df.iloc[pos]["filename"], "map_source": src,
                            "cascade_step": step, "randomized_group": gname, "spearman": rho,
                            "abs_spearman": abs(rho) if not np.isnan(rho) else float("nan"),
                            "ssim": ssim(a, b, win), "prob_crack_randomized": float(rprobs[j]),
                        })
            del rmodel
            sanity_csv.close()
            sanity_path.with_suffix(".partial.csv").rename(sanity_path)
        except Exception as e:
            sanity_csv.close()
            errlog.write(f"{exp} fold {fold}: sanity check failed (partial rows kept in *.partial.csv)", e)

    # ---------------- 4. fold summary (derived only from the CSVs) --------
    summary = {"experiment": exp, "fold": fold, "elapsed_sec": round(time.time() - t0, 1), "finished": now()}
    trows = read_csv_rows(task_csv_path)
    if trows:
        lab = np.array([int(r["label"]) for r in trows])
        pred = np.array([int(r["pred_class"]) for r in trows])
        summary["n_val_images"] = len(trows)
        summary["accuracy"] = float((lab == pred).mean())
        summary["seg_iou_mean_per_image"] = float(np.mean([float(r["seg_iou"]) for r in trows]))
        summary["seg_dice_mean_per_image"] = float(np.mean([float(r["seg_dice"]) for r in trows]))
    xrows = read_csv_rows(xai_csv_path)
    by = {}
    for r in xrows:
        by.setdefault((r["map_source"], r["steps"]), []).append(r)
    summary["xai"] = {}
    for (src, steps), rows in sorted(by.items()):
        def m(key):
            v = np.array([float(r[key]) for r in rows], dtype=float)
            return float(np.nanmean(v)) if np.isfinite(v).any() else None
        summary["xai"][f"{src}|steps={steps}"] = {
            "n_images": len(rows), **{k: m(k) for k in ("pointing_hit", "saliency_iou_thr05", "saliency_iou_topk",
                                                         "energy_in_mask", "deletion_auc", "insertion_auc_legacy",
                                                         "insertion_auc_std", "center_of_mass_dist",
                                                         "map_entropy_norm", "p_topk_removed")}}
    rrows = read_csv_rows(rr_csv_path)
    if rrows:
        def mr(key):
            v = np.array([float(r[key]) if r[key] != "" else np.nan for r in rrows], dtype=float)
            return float(np.nanmean(v)) if np.isfinite(v).any() else None
        summary["right_reasons"] = {"n_images": len(rrows), "dilate_px": args.dilate_px,
                                    **{k: mr(k) for k in RR_FIELDS[9:]}}
    srows = read_csv_rows(fold_dir / "stage_decomposition_per_image.csv")
    if srows:
        def ms(key, fn=np.nanmean):
            v = np.array([float(r[key]) if r.get(key, "") != "" else np.nan for r in srows], dtype=float)
            return float(fn(v)) if np.isfinite(v).any() else None
        summary["stage_decomposition"] = {
            "n_images": len(srows),
            "fusion_weights_v": [ms(f"v_{l}") for l in range(1, 5)],
            "contrib_mean": [ms(f"contrib_mean_{l}") for l in range(1, 5)],
            "fusion_max_abs_err": ms("fusion_max_abs_err", np.nanmax),
            "decomposition_residual_max_abs": (None if ms("decomposition_residual") is None else
                                               float(np.nanmax(np.abs(np.array(
                                                   [float(r["decomposition_residual"]) for r in srows
                                                    if r.get("decomposition_residual", "") != ""], dtype=float)))))}
    summary["evaluation_set"] = (f"external:{args.external_name}" if external else "groupkfold_validation_fold")
    (fold_dir / "fold_summary.json").write_text(json.dumps(summary, indent=2))
    (fold_dir / "DONE").write_text(now() + "\n")
    print(f"  [DONE] {exp} fold {fold} in {summary['elapsed_sec']} s", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# --------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--experiments", nargs="+", default=["baseline", "Attention", "CAM", "MAAL"])
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--dataset-dir", default="processed_dataset_MTL")
    p.add_argument("--resultados-dir", default="resultados_cluster",
                   help="Root of the checkpoints (same as scripts/evaluate_all_metrics.py).")
    p.add_argument("--out-dir", default="resultados_cluster/paper_faithfulness")
    p.add_argument("--run-id", default=os.environ.get("RUN_ID", dt.datetime.now().strftime("%Y%m%d_%H%M%S")))
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--sort-df", default="none", choices=["none", "filename", "path"])
    p.add_argument("--map-sources", nargs="+", default=list(MAP_SOURCES_ALL), choices=list(MAP_SOURCES_ALL))
    p.add_argument("--cls-target-layer", default="encoder.layer4")
    p.add_argument("--steps", nargs="+", type=int, default=[10],
                   help="Insertion/Deletion steps; 10 reproduces the legacy evaluator. E.g. --steps 10 50")
    p.add_argument("--stage-maps", default="on", choices=["on", "off"],
                   help="training-free stage ablation for models with a bias-free 1x1 fusion (MAAL, MAAL-G, MAAL-F): "
                        "adds map sources stage_contrib_1..4, stage_equal, stage_fused_mm and "
                        "stage_decomposition_per_image.csv; ignored for other models")
    p.add_argument("--stage-steps", nargs="+", type=int, default=[10],
                   help="Insertion/Deletion steps for the stage sources (kept small to bound the cost)")
    p.add_argument("--max-xai-images", type=int, default=-1, help="-1 = all positive images of the fold")
    p.add_argument("--sanity-images", type=int, default=50, help="positives per fold for the randomization test; 0 disables")
    p.add_argument("--save-maps-n", type=int, default=16, help="maps saved per fold and source for figures")
    p.add_argument("--batch-size", type=int, default=32, help="task metrics (32 = legacy)")
    p.add_argument("--xai-batch-size", type=int, default=8)
    p.add_argument("--forward-chunk", type=int, default=32, help="batch for insertion/deletion forwards")
    p.add_argument("--verify-reference", type=int, default=5,
                   help="per fold/source: also run src.utils.common.calculate_insertion_deletion_score on the "
                        "first N images and store its AUCs next to ours (audit of the batched implementation)")
    p.add_argument("--dilate-px", type=int, default=3,
                   help="dilation radius (pixels, at IMAGE_SIZE) of the GT mask for the region-removal tests")
    p.add_argument("--external-dataset-dir", default=None,
                   help="evaluate every fold model on this whole dataset (same layout as processed_dataset_MTL)")
    p.add_argument("--external-name", default=None, help="name of the external set (required with the dir)")
    p.add_argument("--external-sanity", action="store_true", help="also run the sanity check in external mode")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--allow-nonstrict", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="re-run folds that already have DONE")
    p.add_argument("--smoke-test", action="store_true", help="2 positives / 8 images per fold, to check the pipeline")
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    out_root = Path(args.out_dir) / (args.run_id + ("_SMOKE" if args.smoke_test else ""))
    if args.external_dataset_dir:
        if not args.external_name or not args.external_name.replace("-", "").replace("_", "").isalnum():
            raise SystemExit("--external-name (letters, digits, - or _) is required with --external-dataset-dir")
        out_root = out_root / f"external_{args.external_name}"
    out_root.mkdir(parents=True, exist_ok=True)
    errlog = ErrorLog(out_root / "errors.log")

    configs = load_experiment_configs()
    for k, v in EXTRA_CONFIGS.items():
        configs.setdefault(k, v)
    if args.external_dataset_dir:
        df = prepare_dataframe(args.external_dataset_dir)
        if len(df) == 0:
            raise SystemExit(f"External dataset '{args.external_dataset_dir}' is empty or not found.")
        df = df.sort_values(by="filename").reset_index(drop=True)
        splits = None
    else:
        df, splits = get_splits(args.dataset_dir, args.sort_df)

    meta_path = out_root / "run_metadata.json"
    # several array tasks share this file: read with retries, write atomically (H-017, I/O only)
    meta = {"invocations": []}
    for _attempt in range(20):
        try:
            meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"invocations": []}
            break
        except (json.JSONDecodeError, OSError):
            time.sleep(1 + (os.getpid() % 7) * 0.5)
    meta["invocations"].append({
        "started": now(), "argv": sys.argv, "args": vars(args), "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "python": platform.python_version(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "git": git_info(),
        "dataset_dir": os.path.abspath(args.external_dataset_dir or args.dataset_dir),
        "evaluation_set": f"external:{args.external_name}" if args.external_dataset_dir else "groupkfold",
        "n_images": int(len(df)),
        "n_positive": int((df["label"] == 1).sum()), "n_groups": int(df["group"].nunique()),
    })
    _tmp = meta_path.with_name(f".run_metadata.{os.getpid()}.{socket.gethostname()}.tmp")
    _tmp.write_text(json.dumps(meta, indent=2))
    os.replace(_tmp, meta_path)

    splits_path = out_root / ("external_images.csv" if splits is None else "splits.csv")
    if not splits_path.exists():
        # several array tasks may start together: write a private temp file, then rename (H-017, I/O only)
        _stmp = splits_path.with_name(f".{splits_path.name}.{os.getpid()}.{socket.gethostname()}.tmp")
        with open(_stmp, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["fold", "df_index", "filename", "group", "label"])
            parts = [("all", range(len(df)))] if splits is None else [(k, v) for k, (_, v) in enumerate(splits)]
            for k, vidx in parts:
                for i in vidx:
                    r = df.iloc[i]
                    w.writerow([k, int(i), r["filename"], r["group"], int(r["label"])])
        os.replace(_stmp, splits_path)

    for exp in args.experiments:
        if exp not in configs:
            errlog.write(f"unknown experiment '{exp}' (not in EXPERIMENT_CONFIGS nor EXTRA_CONFIGS)")
            continue
        print(f"\n=== {exp} ({configs[exp]['model_type']}) ===", flush=True)
        for fold in args.folds:
            try:
                evaluate_fold(exp, configs[exp], fold, df, splits, args, out_root, errlog)
            except Exception as e:
                errlog.write(f"{exp} fold {fold}: fold aborted", e)
    print(f"\nOutputs in: {out_root}")


if __name__ == "__main__":
    main()
