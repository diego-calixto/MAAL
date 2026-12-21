#!/usr/bin/env python3
"""
scripts/paper/prepare_external_dataset.py  (new file)
=====================================================
Builds an EXTERNAL (out-of-distribution) test set in the same layout and with the same
patch rule as src/data/prepare_dataset.py, so that src.utils.common.prepare_dataframe /
CrackDataset and scripts/paper/eval_faithfulness.py (--external-dataset-dir) read it unchanged.

Patch rule (identical to create_balanced_dataset):
  * non-overlapping crop_size x crop_size crops (default 224), top-left grid, remainder dropped;
  * Positive  if  #(mask_crop >= 127) > 500   (after the binarisation below);
  * Negative  otherwise, kept with probability negative_ratio (default 0.14).
Differences, all recorded in manifest.json:
  * generic pairing: image and mask files are matched by file stem (after removing
    --mask-suffix from the mask stem), not by 'rgb'/'BW' in the path;
  * masks are binarised first: pixel >= --mask-threshold -> 255, else 0 (use
    --mask-threshold 1 for 0/1 masks; --invert-mask if cracks are dark in the mask);
  * '_' in the image id is replaced by '-' because prepare_dataframe uses
    filename.split('_')[0] as the group id (so one source image = one group);
  * the negative sampling uses a seeded RNG (--seed) instead of the global random module.
Images smaller than crop_size in either dimension yield no patch (same as the original) and
are counted in manifest.json.

Usage:
  python scripts/paper/prepare_external_dataset.py --images-dir RAW/X/img --masks-dir RAW/X/gt \
         --output-dir processed_external_X --name X
"""
import argparse
import csv
import datetime as dt
import json
import random
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_files(dirs):
    # H-023: accepts one or more directories (e.g. DeepCrack train_img and test_img)
    dirs = [dirs] if isinstance(dirs, (str, Path)) else dirs
    return sorted(p for d in dirs for p in Path(d).rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--images-dir", required=True, nargs="+")
    p.add_argument("--masks-dir", required=True, nargs="+")
    p.add_argument("--group-regex", default=None,
                   help="H-023: regex applied to the image stem; group(1) is the source-photo id used as the "
                        "group (e.g. '^(.*?)(?:-\\d+)?$' for DeepCrack). Default: every image is its own group.")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--name", required=True, help="name of the external set (stored in manifest.json)")
    p.add_argument("--mask-suffix", default="", help="suffix to strip from mask stems, e.g. '_mask'")
    p.add_argument("--mask-threshold", type=int, default=127)
    p.add_argument("--invert-mask", action="store_true")
    p.add_argument("--crop-size", type=int, default=224)
    p.add_argument("--min-crack-pixels", type=int, default=500)
    p.add_argument("--negative-ratio", type=float, default=0.14)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    out = Path(args.output_dir)
    if "images" in str(out.resolve()):
        # prepare_dataframe derives the mask path with str.replace('images', 'masks')
        raise SystemExit("The output path must not contain the substring 'images'.")
    if out.exists():
        if not args.overwrite:
            raise SystemExit(f"{out} exists; use --overwrite to rebuild it.")
        shutil.rmtree(out)

    # H-023: the i-th --images-dir is paired with the i-th --masks-dir (DeepCrack reuses some stems,
    # e.g. 11289-1, in train and test with different images), so pairing is by (directory index, stem).
    if len(args.images_dir) != len(args.masks_dir):
        raise SystemExit("--images-dir and --masks-dir need the same number of directories")
    multi = len(args.images_dir) > 1
    masks = {}
    images = []
    for i, (idir, mdir) in enumerate(zip(args.images_dir, args.masks_dir)):
        for m in list_files(mdir):
            stem = m.stem[:-len(args.mask_suffix)] if args.mask_suffix and m.stem.endswith(args.mask_suffix) else m.stem
            if (i, stem) in masks:
                raise SystemExit(f"Two masks with stem '{stem}': {masks[(i, stem)]} and {m}")
            masks[(i, stem)] = m
        images += [(i, q) for q in list_files(idir)]

    rng = random.Random(args.seed)
    stats = {"source_images": len(images), "paired": 0, "unpaired_images": 0, "unreadable": 0,
             "too_small": 0, "Positive": 0, "Negative": 0, "Discarded": 0}
    seen_ids = set()
    group_re = re.compile(args.group_regex) if args.group_regex else None
    groups = {}
    out.mkdir(parents=True)
    with open(out / "patches.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["filename", "label", "source_image", "source_mask", "y", "x", "crack_pixels"])
        for dir_i, img_path in images:
            if (dir_i, img_path.stem) not in masks:
                stats["unpaired_images"] += 1
                continue
            mask_path = masks[(dir_i, img_path.stem)]
            img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                stats["unreadable"] += 1
                continue
            stats["paired"] += 1
            if img.shape[:2] != mask.shape[:2]:
                mask = cv2.resize(mask, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            mask = np.where(mask >= args.mask_threshold, 255, 0).astype(np.uint8)
            if args.invert_mask:
                mask = 255 - mask
            h, wd = img.shape[:2]
            if h < args.crop_size or wd < args.crop_size:
                stats["too_small"] += 1
                continue
            file_id = img_path.stem.replace("_", "-")
            if multi:   # H-023: keep ids unique when two directories reuse a stem
                file_id = f"{file_id}-{Path(args.images_dir[dir_i]).name}".replace("_", "-")
            if group_re is not None:
                # H-023: prefix the patch name with the source-photo id, so that
                # prepare_dataframe's filename.split('_')[0] returns that id as the group.
                gm = group_re.match(img_path.stem)
                if gm is None or not gm.group(1):
                    raise SystemExit(f"--group-regex does not match '{img_path.stem}'")
                gid = gm.group(1).replace("_", "-")
                groups.setdefault(gid, []).append(str(img_path))
                file_id = f"{gid}_{file_id}"
            if file_id in seen_ids:
                raise SystemExit(f"Duplicate image id after sanitising: {file_id}")
            seen_ids.add(file_id)
            cs = args.crop_size
            for y in range(0, h - cs + 1, cs):
                for x in range(0, wd - cs + 1, cs):
                    img_crop = img[y:y + cs, x:x + cs]
                    mask_crop = mask[y:y + cs, x:x + cs]
                    white = int(np.sum(mask_crop >= 127))
                    if white > args.min_crack_pixels:
                        label, save = "Positive", True
                    else:
                        label, save = "Negative", rng.random() <= args.negative_ratio
                    if not save:
                        stats["Discarded"] += 1
                        continue
                    (out / label / "images").mkdir(parents=True, exist_ok=True)
                    (out / label / "masks").mkdir(parents=True, exist_ok=True)
                    base = f"{file_id}_{y}_{x}"
                    cv2.imwrite(str(out / label / "images" / f"{base}.jpg"), img_crop)
                    cv2.imwrite(str(out / label / "masks" / f"{base}.png"), mask_crop)
                    stats[label] += 1
                    w.writerow([f"{base}.jpg", label, str(img_path), str(mask_path), y, x, white])

    (out / "manifest.json").write_text(json.dumps({
        "name": args.name, "created": dt.datetime.now().isoformat(timespec="seconds"),
        "args": vars(args), "stats": stats,
        "groups": ({"n_groups": len(groups), "n_multi_image": sum(len(v) > 1 for v in groups.values()),
                    "members": groups} if group_re is not None else "one group per source image"),
        "rule": "same crop/label rule as src/data/prepare_dataset.py create_balanced_dataset; "
                "masks binarised at mask_threshold; seeded negative sampling; '_' -> '-' in ids",
    }, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
