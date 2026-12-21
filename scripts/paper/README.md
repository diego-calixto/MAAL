# scripts/paper — evaluation for the MAAL paper (ICML 2027)

New files only; no existing file of the repository is modified. Existing modules are imported
(model definitions, `CrackDataset`, metric formulas and `EXPERIMENT_CONFIGS` from
`scripts/evaluate_all_metrics.py`), so checkpoints, splits and metric definitions are the same
as in the tables already reported.

## eval_faithfulness.py

Per-image evaluation of task metrics, plausibility, faithfulness and sanity for
`baseline`, `Attention`, `CAM` and `MAAL` (any key of `EXPERIMENT_CONFIGS` works).

### Run on the cluster
```bash
cd $HOME/MAAL
# 1) smoke test (2 positive images per fold, a few minutes)
SMOKE=1 sbatch --array=0 scripts/paper/run_eval_faithfulness.sh
# 2) full run: one array task per experiment
sbatch scripts/paper/run_eval_faithfulness.sh
# 3) resume after timeout/crash: same RUN_ID, finished folds are skipped
RUN_ID=faith_<jobid> sbatch scripts/paper/run_eval_faithfulness.sh
```
`VENV` (default `$HOME/maal`) and `REPO` (default `$HOME/MAAL`) can be overridden.

### Map sources
| name | what it is | models |
|---|---|---|
| `gradcam_cls` | Grad-CAM of the **crack-class logit** at `encoder.layer4` (min-max per image) | all |
| `intrinsic` | sigmoid of the model's own map (`outputs[2]`), as in the legacy evaluator | CAM, Attention, MAAL |
| `gradcam_seg_legacy` | Grad-CAM of the **segmentation** output at `encoder.layer4[-1].conv3`, exactly the legacy protocol | all |

### Outputs: `resultados_cluster/paper_faithfulness/<RUN_ID>/`
| file | content |
|---|---|
| `run_metadata.json` | argv, host, SLURM ids, GPU, torch/CUDA, git commit + dirty count, dataset counts (one entry per invocation) |
| `splits.csv` | fold, df_index, filename, group, label of every validation image |
| `errors.log` | every failure with traceback (nothing is imputed when something fails) |
| `<Exp>/fold_k/checkpoint_info.json` | checkpoint path, **sha256**, mtime, epoch, best_iou, load report (missing/unexpected keys; non-strict loads are refused) |
| `<Exp>/fold_k/task_per_image.csv` | every validation image: label, predicted class, P(crack), seg IoU / Dice / pixel accuracy, mask pixels |
| `<Exp>/fold_k/xai_per_image.csv` | every positive image × map source × steps: pointing hit, saliency IoU (thr 0.5 and top-k = mask area), energy in mask, center-of-mass distance, deletion AUC, insertion AUC (legacy and standard), and the reference-function AUCs for the first N images (audit) |
| `<Exp>/fold_k/curves.jsonl` | full deletion and insertion curves per image |
| `<Exp>/fold_k/sanity_per_image.csv` | cascading randomization (heads → layer4 → … → initial): Spearman, \|Spearman\|, SSIM vs original map, P(crack) of randomized model |
| `<Exp>/fold_k/maps_subset.npz` | float16 maps of the first 16 positives per source (for figures) |
| `<Exp>/fold_k/legacy_consistency.json` | fold IoU/Dice recomputed with the legacy definition, compared to `evaluated_metrics_detailed.csv` (checks that splits and checkpoints match) |
| `<Exp>/fold_k/fold_summary.json` | means computed **only** from the CSVs above |
| `<Exp>/fold_k/DONE` | written last |

### Metric notes
* Deletion: lower = more faithful. Insertion: higher = more faithful.
* `insertion_auc_legacy` reproduces `calculate_insertion_deletion_score` (curve starts at the
  original image's confidence); `insertion_auc_std` starts at the all-zero image (standard RISE definition).
* Pixel order uses a stable sort; the reference function does not, so its AUCs can differ
  slightly on maps with ties (e.g. Grad-CAM zeros). Both are stored.
* Only positive (crack) images are used for explanation metrics.

---

## v2 additions (H-007, 2026-12-16)

New files: `train_maal_faithful.py`, `run_train_maal_faithful.sh`, `prepare_external_dataset.py`,
`make_paper_tables.py`, `make_architecture_figure.py`, and `src/models/maal_faithful.py` (MAAL-F).
`eval_faithfulness.py` and `run_eval_faithfulness.sh` (both ours) were extended. No pre-existing file of the repository was modified.

### Training (MAAL-F and seeded MAAL re-training)
```bash
sbatch scripts/paper/run_train_maal_faithful.sh                 # MAAL-F -> resultados_cluster/maal_faithful/checkpoints
MODEL=maal sbatch scripts/paper/run_train_maal_faithful.sh      # MAAL   -> resultados_cluster/maal_retrain/checkpoints
```
Same pipeline as `python -m src.models.maal` (`common.run_training_pipeline`, loss `maal.MultiTaskLoss`, w_align 0.05),
plus a seed (`SEED`, default 0) and `run_config.json`.

### Evaluation: experiments (array index)
`0 baseline, 1 Attention, 2 CAM, 3 MAAL, 4 MAAL_V5 (gated), 5 MAAL_F, 6 MAAL_R`. Default array is 0-4; run 5/6 after training:
```bash
RUN_ID=<id> sbatch --array=5-6 --dependency=afterok:<train_jobs> scripts/paper/run_eval_faithfulness.sh
```

### New per-image outputs
| file / column | content |
|---|---|
| `xai_per_image.csv: map_entropy_norm` | Shannon entropy of the map / log(#pixels) (1 = uniform) |
| `xai_per_image.csv: topk_pixels, p_topk_removed` | P(crack) after zeroing the k most salient pixels, k = area of the GT mask dilated by `--dilate-px` (3) |
| `rightreasons_per_image.csv` | P(crack) and log-odds for original / crack only / crack removed / all zero / equal-area random background removed; exact 2-player Shapley values (crack vs background) and share |
| `checkpoint_info.json: load_report.checkpoint_keys, criterion_state, fusion_conv_weight` | provenance fingerprint: `best_v_iou`+`fusion_weights` = `common.run_training_pipeline`; `best_iou`+`criterion_state` = `train_maal.run_maal_training_pipeline` |

### External (out-of-distribution) set
```bash
python scripts/paper/prepare_external_dataset.py --images-dir RAW/X/images_dir --masks-dir RAW/X/masks_dir \
       --output-dir processed_external_X --name X [--mask-suffix _mask] [--mask-threshold 1]
EXT_DIR=processed_external_X EXT_NAME=X RUN_ID=<id> sbatch --array=0-6 scripts/paper/run_eval_faithfulness.sh
```
Every fold model is evaluated on the whole external set (outputs under `<RUN_ID>/external_X/`); sanity checks off unless `--external-sanity`.

### Tables for the paper (no hand-typed numbers)
```bash
python scripts/paper/make_paper_tables.py --run-dir resultados_cluster/paper_faithfulness/<RUN_ID> \
       --out-dir <manuscript>/tables --experiments baseline Attention CAM MAAL MAAL_V5 MAAL_F
```
Writes `tab_task_*`, `tab_xai_*`, `tab_rightreasons_*` (EN/PT), `sanity_summary.csv`, `fold_values.csv`, `provenance.csv`, `missing.txt`.

## H-010 additions (2026-12-19)

**`eval_faithfulness.py`: training-free stage ablation.** It is on by default (`--stage-maps on --stage-steps 10`) and applies to models whose fused map comes from a bias-free 1×1 `fusion_conv`: MAAL, MAAL-G, MAAL-F and MAAL_R.
- **Exact decomposition:** the fused map satisfies S = Σ_l v_l·A_l exactly. The script checks this and writes the error to `fold_summary.json` (`stage_decomposition.fusion_max_abs_err`). An error above 1e-3 is also logged to `errors.log`.
- **New map sources in `xai_per_image.csv`:** `stage_contrib_1..4` (v_l·A_l), `stage_equal` (equal-weight mean of the normalized contributions) and `stage_fused_mm` (S). All are min-max normalized per image. They get the same plausibility, top-k, deletion and insertion metrics as the main sources, with T = 10. They are not used in the sanity check.
- **New file `stage_decomposition_per_image.csv`** (one row per positive image):
  - `v_l`, the fusion weight of each stage;
  - `contrib_mean_l`, the spatial mean of v_l·A_l at 96×96;
  - `logit_margin`;
  - MAAL-F only: `decision_bias` and `decomposition_residual` = margin − (Σ_l contrib_mean_l + b). Since z = mean(S) + b, this residual must be about 0 on real checkpoints.

**`make_paper_tables.py`: new outputs.**
- `tab_stages_{en,pt}.tex`: the stage ablation table.
- `stage_decomposition_all.csv`.
- `stats_tests.csv` and `tab_stats_{en,pt}.tex`: paired tests. They are defined in the code, not chosen after seeing the results:
  - pairing on the same validation image;
  - two-sided Wilcoxon signed-rank on the mean difference of each source image (cluster = fold, group), pooled over folds (H-013; column `n_groups`);
  - 95% CI of the mean difference by cluster bootstrap over source-image groups (2000 resamples, seed 0);
  - fold-level paired t-test, for transparency only;
  - Holm correction within each family: `models` compares `--stats-reference` (default MAAL_F) with every other model; `stages` compares the learned fusion with each stage and with equal weights.

**`run_eval_faithfulness.sh`:** now passes `--stage-maps on --stage-steps 10`.

**`make_architecture_figure_detailed.py`:** detailed data-path diagram with tensor shapes and parameter counts.

## H-014 additions (2026-12-19): protocol v2 (all models re-trained)

New files: `train_protocol_v2.py`, `run_train_protocol_v2.sh`, `src/models/maal_scaled.py` (MAAL-S).
Changed: `eval_faithfulness.py` (experiments `V2_*`, model type `maal_scaled`, `best_inner_val_iou` in the load report),
`run_eval_faithfulness.sh` (array indices 7-13), `make_paper_tables.py` (v2 names and defaults, reference `V2_MAAL_F`).

What protocol v2 fixes:
* **checkpoint on the reporting fold**: the outer split is the evaluator's `GroupKFold(5)`; an inner, group-level
  validation split (`GroupShuffleSplit`, 15% of the training source images, seed = seed + fold) drives the LR schedule,
  early stopping and `best.pt`. The test fold is never read during training.
* **unseeded runs**: Python/NumPy/PyTorch, the DataLoader order and its workers are seeded; cuDNN benchmark off and
  `torch.use_deterministic_algorithms(True, warn_only=True)` (bilinear-upsampling backward on CUDA stays non-deterministic).
* **MAAL x MAAL-F confound**: MAAL-S = MAAL + the learned alignment scale of MAAL-F, so MAAL-S and MAAL-F differ only in the classifier.
* CNNAM: the current `common.{train,validate}_one_epoch` cannot train `src.models.attention` as is (loss keys and 4th output);
  `train_protocol_v2.py` wraps it without changing its weights, state-dict keys or total loss.

```bash
sbatch scripts/paper/run_train_protocol_v2.sh                     # 35 tasks: 7 models x 5 folds
RUN_ID=v2 sbatch --array=7-13 --dependency=afterok:<train_job_id> scripts/paper/run_eval_faithfulness.sh
python scripts/paper/make_paper_tables.py --run-dir resultados_cluster/paper_faithfulness/v2 --out-dir <manuscript>/tables
```

Per-fold outputs in `resultados_cluster/protocol_v2/<model>/checkpoints/fold_<k>/`: `best.pt`, `last.pt`, `history.csv`,
`split_manifest.csv` (train / inner_val / test of every patch), `fold_summary.json` (best epoch, wall-clock time);
`run_config_*.json` (args, versions, GPU); `resultados_cluster/protocol_v2/dataset_manifest.json` (+ `dataset_patches.csv`).
With `RAW_DIR=<extracted dataset>` the manifest also records the number and resolution of the source images and any
source name containing `_` (which would merge photographs into one group).

### Compute cost (H-014)
`fold_summary.json` of every training fold has a `compute` block: GPU, host, SLURM ids, parameters, peak GPU memory,
train/val seconds, GPU-hours, images/s and inference ms/image at batch 1 and 32 (timed on inner-validation images).
After the cluster runs:
```bash
python scripts/paper/summarize_compute.py --train-root resultados_cluster/protocol_v2 \
       --eval-run-dir resultados_cluster/paper_faithfulness/<RUN_ID> --out-dir <manuscript>/tables
```
-> `compute_per_fold.csv`, `compute_summary.csv`, `tab_compute_{en,pt}.tex`, `compute_missing.txt`.

## Apuana cluster (CIn/UFPE): one submission for the whole protocol-v2 run (H-017)
Step-by-step guide (Portuguese): `scripts/paper/apuana/PASSO_A_PASSO.md`. On the login node:
```bash
bash ~/MAAL/scripts/paper/apuana/preflight.sh     # environment, code, dataset, ResNet-50 weights, GPU nodes
bash ~/MAAL/scripts/paper/apuana/submit_all.sh    # smoke -> train (35) -> eval (35) -> tables + .tar.gz
bash ~/MAAL/scripts/paper/apuana/status.sh        # progress
```
Outputs in `$SCRATCH/maal_v2` (`protocol_v2/`, `paper_faithfulness/<RUN_ID>/`, `paper_tables/`, `logs/`); the package
without checkpoints goes to `~/maal_v2_results/`. Jobs are requeued after preemption and resume (training from
`last.pt`, evaluation from the per-image CSVs). Running `submit_all.sh` again submits only what has not finished.
