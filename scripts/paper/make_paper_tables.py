#!/usr/bin/env python3
"""
scripts/paper/make_paper_tables.py  (new file)
==============================================
Builds every results table of the paper from the per-image outputs of scripts/paper/eval_faithfulness.py.
No number is typed by hand: each value below is a mean over images of one fold, then mean and sample
standard deviation (ddof = 1) over the folds that exist on disk. Missing folds are reported, never imputed.

Inputs : <run-dir>/<Experiment>/fold_<k>/{task_per_image.csv, xai_per_image.csv, rightreasons_per_image.csv,
                                          sanity_per_image.csv, checkpoint_info.json}
Outputs (in --out-dir):
  tab_task_{en,pt}.tex          classification F1/precision/recall (crack class) and segmentation IoU/Dice
  tab_xai_{en,pt}.tex           plausibility and faithfulness per model and map source (--steps for Del/Ins)
  tab_rightreasons_{en,pt}.tex  region removal and Shapley share
  sanity_summary.csv            mean Spearman/SSIM per model, map source and cascade step
  fold_values.csv               every fold-level value used in the tables (audit trail)
  provenance.csv                checkpoint keys -> which training code produced each checkpoint
  missing.txt                   experiments/folds/files not found

Usage:
  python scripts/paper/make_paper_tables.py --run-dir resultados_cluster/paper_faithfulness/<RUN_ID> \
         --out-dir <manuscript>/tables        # protocol v2 models by default (H-014)
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

NAMES = {"baseline": "MTLB", "Attention": "CNNAM", "CAM": "CAM", "MAAL": "MAAL", "MAAL_R": "MAAL",
         "MAAL_V5": "MAAL-G", "MAAL_F": "MAAL-F",
         # protocol v2 (H-014): scripts/paper/train_protocol_v2.py
         "V2_MTLB": "MTLB", "V2_CNNAM": "CNNAM", "V2_CAM": "CAM", "V2_MAAL": "MAAL", "V2_MAAL_S": "MAAL-S",
         "V2_MAAL_G": "MAAL-G", "V2_MAAL_F": "MAAL-F",
         "V2_MAAL_F_L0": "MAAL-F ($\\lambda=0$)"}   # control of H-030; add it with --experiments
SRC = {"gradcam_cls": {"en": "Grad-CAM", "pt": "Grad-CAM"}, "intrinsic": {"en": "intrinsic", "pt": "intrínseco"},
       "gradcam_seg_legacy": {"en": "Grad-CAM (seg.)", "pt": "Grad-CAM (seg.)"},
       "stage_contrib_1": {"en": "stage 1 only", "pt": "só estágio 1"},
       "stage_contrib_2": {"en": "stage 2 only", "pt": "só estágio 2"},
       "stage_contrib_3": {"en": "stage 3 only", "pt": "só estágio 3"},
       "stage_contrib_4": {"en": "stage 4 only", "pt": "só estágio 4"},
       "stage_equal": {"en": "equal weights", "pt": "pesos iguais"},
       "stage_fused_mm": {"en": "learned fusion", "pt": "fusão aprendida"}}
STAGE_SOURCES = ["stage_contrib_1", "stage_contrib_2", "stage_contrib_3", "stage_contrib_4", "stage_equal",
                 "stage_fused_mm"]
PLAUS = ("pointing_hit", "saliency_iou_thr05", "saliency_iou_topk", "energy_in_mask", "map_entropy_norm",
         "p_topk_removed")


# --------------------------------------------------------------------------
# Paired statistics (pre-registered in the code, not chosen after seeing results)
#   unit      : the same test image (fold, df_index) evaluated by both conditions
#   test      : two-sided Wilcoxon signed-rank on the MEAN difference of each source image (cluster = group; H-028),
#               pooled over folds (zero_method="wilcox"); patches of one source image are correlated, so the
#               source image, not the patch, is the independent unit of the test (H-013)
#   CI        : 95% percentile bootstrap of the mean difference, resampling source-image GROUPS (cluster
#               bootstrap, 2000 resamples, seed 0), because patches of one source image are correlated
#   fold level: mean difference per fold and a paired t-test over folds (reported for transparency only)
#   multiplicity: Holm correction within each family (model comparisons; stage ablation)
# --------------------------------------------------------------------------
def paired_stats(pairs, n_boot=2000, seed=0):
    """pairs: list of (fold, group, a, b). Returns dict with n_images, n_groups, mean_diff (a-b, over images), ci
    (cluster bootstrap), p_wilcoxon (on per-group mean differences), fold diffs, p_t."""
    from scipy.stats import wilcoxon, ttest_rel
    pr = [(f, g, a, b) for f, g, a, b in pairs if np.isfinite(a) and np.isfinite(b)]
    res = {"n_images": len(pr), "n_groups": 0, "mean_a": np.nan, "mean_b": np.nan, "mean_diff": np.nan, "ci_low": np.nan,
           "ci_high": np.nan, "p_wilcoxon": np.nan, "n_folds": 0, "fold_mean_diffs": "", "p_ttest_folds": np.nan}
    if len(pr) < 2:
        return res
    a = np.array([x[2] for x in pr]); b = np.array([x[3] for x in pr]); d = a - b
    res.update(mean_a=float(a.mean()), mean_b=float(b.mean()), mean_diff=float(d.mean()))
    groups = {}
    for (f, g, _, _), di in zip(pr, d):
        # key by source image only: in-distribution each group lives in one fold (same result as (f, g)); on the
        # external set (DeepCrack) every image is scored by all 5 fold models and must count once, not 5 times
        groups.setdefault(g, []).append(di)
    keys = list(groups)
    dg = np.array([np.mean(groups[k]) for k in keys])        # one mean difference per source image (cluster)
    res["n_groups"] = len(keys)
    if np.any(dg != 0):
        try:
            res["p_wilcoxon"] = float(wilcoxon(dg, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            pass
    else:
        res["p_wilcoxon"] = 1.0
    sums = np.array([np.sum(groups[k]) for k in keys]); cnts = np.array([len(groups[k]) for k in keys])
    if len(keys) >= 2:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
        boots = sums[idx].sum(1) / cnts[idx].sum(1)
        res["ci_low"], res["ci_high"] = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    folds = sorted({x[0] for x in pr})
    fa = [np.mean([x[2] for x in pr if x[0] == f]) for f in folds]
    fb = [np.mean([x[3] for x in pr if x[0] == f]) for f in folds]
    res["n_folds"] = len(folds)
    res["fold_mean_diffs"] = ";".join(f"{x - y:.6f}" for x, y in zip(fa, fb))
    if len(folds) >= 2 and np.any(np.array(fa) != np.array(fb)):
        res["p_ttest_folds"] = float(ttest_rel(fa, fb).pvalue)
    return res


def holm(pvals):
    p = np.array(pvals, dtype=float); out = np.full_like(p, np.nan)
    ok = np.where(np.isfinite(p))[0]
    if ok.size == 0:
        return out
    order = ok[np.argsort(p[ok])]; m = ok.size; run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (m - rank) * p[i])); out[i] = run
    return out


def rows(path):
    if not path.exists():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def fnum(v):
    try:
        x = float(v)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def nanmean(vals):
    a = np.array([fnum(v) for v in vals], dtype=float)
    return float(np.nanmean(a)) if np.isfinite(a).any() else np.nan


def f1_prec_rec(lab, pred):
    tp = int(np.sum((lab == 1) & (pred == 1))); fp = int(np.sum((lab == 0) & (pred == 1)))
    fn = int(np.sum((lab == 1) & (pred == 0)))
    prec = tp / (tp + fp) if tp + fp else 0.0   # zero_division=0, as in src/utils/common.py
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return f1, prec, rec


def agg(vals):
    a = np.array([v for v in vals if np.isfinite(v)], dtype=float)
    if a.size == 0:
        return np.nan, np.nan, 0
    return float(a.mean()), (float(a.std(ddof=1)) if a.size > 1 else np.nan), int(a.size)


def fmt(m, s, n, lang, nfolds, digits=4):
    if not np.isfinite(m):
        return "--"
    t = f"{m:.{digits}f}" + (f" \\pm {s:.{digits}f}" if np.isfinite(s) else "")
    if lang == "pt":
        t = t.replace(".", "{,}")
    t = f"${t}$"
    return t + (f"$^{{({n})}}$" if n != nfolds else "")


def write_table(path, lang, caption, label, header, body, nfolds):
    note = {"en": f"Mean $\\pm$ sample standard deviation over {nfolds} folds; a superscript $(n)$ marks a cell with only $n$ folds.",
            "pt": f"Média $\\pm$ desvio padrão amostral sobre {nfolds} \\textit{{folds}}; um sobrescrito $(n)$ indica célula com apenas $n$ \\textit{{folds}}."}[lang]
    cols = "l" + "c" * (len(header) - 1)
    lines = ["% generated by MAAL/scripts/paper/make_paper_tables.py -- do not edit by hand",
             "\\begin{table*}[t]", "\\centering", f"\\caption{{{caption} {note}}}", f"\\label{{{label}}}",
             "\\resizebox{\\textwidth}{!}{%", f"\\begin{{tabular}}{{{cols}}}", "\\toprule",
             " & ".join(header) + " \\\\", "\\midrule"] + [" & ".join(r) + " \\\\" for r in body] + \
            ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--experiments", nargs="+", default=["V2_MTLB", "V2_CNNAM", "V2_CAM", "V2_MAAL", "V2_MAAL_S", "V2_MAAL_G", "V2_MAAL_F"],
                   help="default: protocol v2 (H-014); the legacy runs are baseline Attention CAM MAAL MAAL_V5 MAAL_F")
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    p.add_argument("--steps", type=int, default=50, help="T used for deletion/insertion in the XAI table")
    p.add_argument("--sources", nargs="+", default=["gradcam_cls", "intrinsic"])
    p.add_argument("--stage-steps", type=int, default=10, help="T of the stage sources (eval --stage-steps)")
    p.add_argument("--stats-reference", default="V2_MAAL_F",
                   help="experiment compared (paired tests) against every other experiment")
    args = p.parse_args()
    run, out = Path(args.run_dir), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    nf = len(args.folds)
    missing, audit, prov = [], [], []
    T, X, R = {}, {}, {}
    sanity = {}
    PI = {}            # (exp, kind, src, steps) -> {(fold, df_index): (group, row)}
    stage_rows = []    # stage_decomposition_per_image rows (all experiments)

    for exp in args.experiments:
        for k in args.folds:
            fd = run / exp / f"fold_{k}"
            if not (fd / "DONE").exists():
                missing.append(f"{exp} fold {k}: no DONE marker (fold incomplete or not run)")
            info = fd / "checkpoint_info.json"
            if info.exists():
                ci = json.loads(info.read_text())
                keys = ci.get("load_report", {}).get("checkpoint_keys", [])
                code = ("train_protocol_v2 (inner-validation selection)" if "best_inner_val_iou" in keys else
                        "common.run_training_pipeline" if "best_v_iou" in keys else
                        "train_maal.run_maal_training_pipeline" if "criterion_state" in keys else "unknown")
                prov.append({"experiment": exp, "fold": k, "model_type": ci.get("model_type"),
                             "sha256": ci.get("checkpoint_sha256"), "keys": ";".join(keys), "training_code": code,
                             "criterion_state": json.dumps(ci.get("load_report", {}).get("criterion_state")),
                             "fusion_conv_weight": json.dumps(ci.get("load_report", {}).get("fusion_conv_weight")),
                             "epoch": ci.get("load_report", {}).get("checkpoint_epoch")})
            for kind, fname in (("xai", "xai_per_image.csv"), ("rr", "rightreasons_per_image.csv"),
                                ("task", "task_per_image.csv")):
                for r in rows(fd / fname) or []:
                    key = (exp, kind, r.get("map_source", ""), r.get("steps", ""))
                    PI.setdefault(key, {})[(k, r["df_index"])] = (r.get("group", ""), r)
            sd = rows(fd / "stage_decomposition_per_image.csv")
            if sd:
                stage_rows.extend(sd)
            # task
            tr = rows(fd / "task_per_image.csv")
            if tr:
                lab = np.array([int(r["label"]) for r in tr]); pred = np.array([int(r["pred_class"]) for r in tr])
                f1, pr, rc = f1_prec_rec(lab, pred)
                vals = {"f1": f1, "precision": pr, "recall": rc,
                        "seg_iou": nanmean(r["seg_iou"] for r in tr), "seg_dice": nanmean(r["seg_dice"] for r in tr),
                        # H-022: same per-image values restricted to positive patches (independent of negative sampling)
                        "seg_iou_pos": nanmean(r["seg_iou"] for r in tr if int(r["label"]) == 1),
                        "seg_dice_pos": nanmean(r["seg_dice"] for r in tr if int(r["label"]) == 1)}
                for m, v in vals.items():
                    T.setdefault((exp, m), []).append(v); audit.append([exp, k, "task", m, "", v, len(tr)])
            else:
                missing.append(f"{exp} fold {k}: task_per_image.csv")
            # xai
            xr = rows(fd / "xai_per_image.csv")
            if xr:
                steps_avail = sorted({int(r["steps"]) for r in xr})
                for src in args.sources:
                    rs = [r for r in xr if r["map_source"] == src]
                    if not rs:
                        continue
                    base = [r for r in rs if int(r["steps"]) == steps_avail[0]]      # plausibility: once per image
                    at_t = [r for r in rs if int(r["steps"]) == args.steps]
                    vals = {m: nanmean(r.get(m, "") for r in base) for m in
                            ("pointing_hit", "saliency_iou_thr05", "saliency_iou_topk", "energy_in_mask",
                             "map_entropy_norm", "p_topk_removed")}
                    vals["deletion_auc"] = nanmean(r["deletion_auc"] for r in at_t) if at_t else np.nan
                    vals["insertion_auc_std"] = nanmean(r["insertion_auc_std"] for r in at_t) if at_t else np.nan
                    if not at_t:
                        missing.append(f"{exp} fold {k} {src}: no rows with steps={args.steps}")
                    for m, v in vals.items():
                        X.setdefault((exp, src, m), []).append(v); audit.append([exp, k, "xai", m, src, v, len(base)])
            else:
                missing.append(f"{exp} fold {k}: xai_per_image.csv")
            # right reasons
            rr = rows(fd / "rightreasons_per_image.csv")
            if rr:
                for m in ("p_original", "p_crack_removed", "p_random_bg_removed", "drop_crack_removed",
                          "drop_random_bg_removed", "shapley_share_prob", "shapley_share_logodds"):
                    v = nanmean(r[m] for r in rr)
                    R.setdefault((exp, m), []).append(v); audit.append([exp, k, "rightreasons", m, "", v, len(rr)])
            else:
                missing.append(f"{exp} fold {k}: rightreasons_per_image.csv")
            sr = rows(fd / "sanity_per_image.csv")
            if sr:
                for r in sr:
                    key = (exp, r["map_source"], int(r["cascade_step"]), r["randomized_group"])
                    sanity.setdefault(key, {"spearman": [], "ssim": []})
                    sanity[key]["spearman"].append(fnum(r["spearman"])); sanity[key]["ssim"].append(fnum(r["ssim"]))

    for lang in ("en", "pt"):
        # task table
        hdr = {"en": ["Model", "F1", "Precision", "Recall", "IoU", "Dice", "IoU (pos.)", "Dice (pos.)"],
               "pt": ["Modelo", "F1", "Precisão", "Revocação", "IoU", "Dice", "IoU (pos.)", "Dice (pos.)"]}[lang]
        body = []
        for exp in args.experiments:
            body.append([NAMES.get(exp, exp)] + [fmt(*agg(T.get((exp, m), [])), lang, nf)
                                                 for m in ("f1", "precision", "recall", "seg_iou", "seg_dice",
                                                           "seg_iou_pos", "seg_dice_pos")])
        cap = {"en": "Task performance on the test folds. Classification metrics refer to the crack class; IoU and Dice are per-image means over all patches, and the (pos.) columns over positive patches only.",
               "pt": "Desempenho nas tarefas nos \\textit{folds} de teste. As métricas de classificação referem-se à classe fissura; IoU e Dice são médias por imagem sobre todos os \\textit{patches}, e as colunas (pos.) apenas sobre os \\textit{patches} positivos."}[lang]
        write_table(out / f"tab_task_{lang}.tex", lang, cap, "tab:task", hdr, body, nf)
        # xai table
        hdr = {"en": ["Model", "Map", "Pointing", "Sal. IoU", "Top-$k$ IoU", "Energy", "Entropy",
                      f"Del.$\\downarrow$ ($T{{=}}{args.steps}$)", f"Ins.$\\uparrow$ ($T{{=}}{args.steps}$)", "$p$ top-$k$ rem.$\\downarrow$"],
               "pt": ["Modelo", "Mapa", "Pointing", "Sal. IoU", "IoU top-$k$", "Energia", "Entropia",
                      f"Rem.$\\downarrow$ ($T{{=}}{args.steps}$)", f"Ins.$\\uparrow$ ($T{{=}}{args.steps}$)", "$p$ rem. top-$k\\downarrow$"]}[lang]
        body = []
        for exp in args.experiments:
            for src in args.sources:
                if (exp, src, "pointing_hit") not in X:
                    continue
                body.append([NAMES.get(exp, exp), SRC[src][lang]] + [fmt(*agg(X[(exp, src, m)]), lang, nf) for m in
                             ("pointing_hit", "saliency_iou_thr05", "saliency_iou_topk", "energy_in_mask",
                              "map_entropy_norm", "deletion_auc", "insertion_auc_std", "p_topk_removed")])
        cap = {"en": "Plausibility and faithfulness of the maps on positive patches. Grad-CAM: Grad-CAM of the crack logit at encoder stage 4 (all models); intrinsic: the model's own map.",
               "pt": "Plausibilidade e fidelidade dos mapas nos \\textit{patches} positivos. Grad-CAM: Grad-CAM do logit da fissura no estágio 4 do \\textit{encoder} (todos os modelos); intrínseco: o mapa do próprio modelo."}[lang]
        write_table(out / f"tab_xai_{lang}.tex", lang, cap, "tab:xai", hdr, body, nf)
        # right reasons
        hdr = {"en": ["Model", "$p$ orig.", "$p$ crack rem.", "$p$ random bg rem.", "drop crack", "drop random bg",
                      "$\\phi_C$ share ($p$)", "$\\phi_C$ share (log-odds)"],
               "pt": ["Modelo", "$p$ orig.", "$p$ fissura rem.", "$p$ fundo aleat. rem.", "queda fissura", "queda fundo aleat.",
                      "fração $\\phi_C$ ($p$)", "fração $\\phi_C$ (log-odds)"]}[lang]
        body = []
        for exp in args.experiments:
            body.append([NAMES.get(exp, exp)] + [fmt(*agg(R.get((exp, m), [])), lang, nf) for m in
                         ("p_original", "p_crack_removed", "p_random_bg_removed", "drop_crack_removed",
                          "drop_random_bg_removed", "shapley_share_prob", "shapley_share_logodds")])
        cap = {"en": "Does the classifier use the crack? Crack probability after removing the dilated crack region or an equal-area random background region, and the Shapley share of the crack (positive patches).",
               "pt": "O classificador usa a fissura? Probabilidade de fissura após remover a região dilatada da fissura ou uma região aleatória do fundo de mesma área, e a fração de Shapley da fissura (\\textit{patches} positivos)."}[lang]
        write_table(out / f"tab_rightreasons_{lang}.tex", lang, cap, "tab:rightreasons", hdr, body, nf)

    # ---------------- stage ablation (training-free, post hoc) ----------------
    S = {}
    for exp in args.experiments:
        for src in STAGE_SOURCES:
            for k in args.folds:
                d = PI.get((exp, "xai", src, str(args.stage_steps)), {})
                rs = [r for (f, _), (_, r) in d.items() if f == k]
                if not rs:
                    continue
                vals = {m: nanmean(r.get(m, "") for r in rs) for m in PLAUS}
                vals["deletion_auc"] = nanmean(r["deletion_auc"] for r in rs)
                vals["insertion_auc_std"] = nanmean(r["insertion_auc_std"] for r in rs)
                for m, v in vals.items():
                    S.setdefault((exp, src, m), []).append(v); audit.append([exp, k, "stage", m, src, v, len(rs)])
    if S:
        for lang in ("en", "pt"):
            hdr = {"en": ["Model", "Map", "Pointing", "Sal. IoU", "Top-$k$ IoU", "Energy",
                          f"Del.$\\downarrow$ ($T{{=}}{args.stage_steps}$)", f"Ins.$\\uparrow$ ($T{{=}}{args.stage_steps}$)"],
                   "pt": ["Modelo", "Mapa", "Pointing", "Sal. IoU", "IoU top-$k$", "Energia",
                          f"Rem.$\\downarrow$ ($T{{=}}{args.stage_steps}$)", f"Ins.$\\uparrow$ ($T{{=}}{args.stage_steps}$)"]}[lang]
            body = []
            for exp in args.experiments:
                for src in STAGE_SOURCES:
                    if (exp, src, "pointing_hit") in S:
                        body.append([NAMES.get(exp, exp), SRC[src][lang]] + [fmt(*agg(S[(exp, src, m)]), lang, nf) for m in
                                    ("pointing_hit", "saliency_iou_thr05", "saliency_iou_topk", "energy_in_mask",
                                     "deletion_auc", "insertion_auc_std")])
            cap = {"en": "Training-free stage ablation. The fused map is $S=\\sum_l v_l A_l$ exactly; each row evaluates one signed stage contribution $v_l A_l$, the equal-weight mean of the normalised contributions, or $S$ itself, all min-max normalised per image (positive patches). No model is retrained.",
                   "pt": "Ablação de estágios sem retreino. O mapa fundido é exatamente $S=\\sum_l v_l A_l$; cada linha avalia a contribuição com sinal $v_l A_l$ de um estágio, a média com pesos iguais das contribuições normalizadas ou o próprio $S$, todos normalizados por min-max em cada imagem (\\textit{patches} positivos). Nenhum modelo é retreinado."}[lang]
            write_table(out / f"tab_stages_{lang}.tex", lang, cap, "tab:stages", hdr, body, nf)
    if stage_rows:
        flds = list(stage_rows[0].keys())
        with open(out / "stage_decomposition_all.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=flds); w.writeheader(); w.writerows(stage_rows)

    # ---------------- paired statistical tests ----------------
    def pairs_for(exp_a, src_a, exp_b, src_b, kind, metric, steps):
        da = PI.get((exp_a, kind, src_a, steps), {}); db = PI.get((exp_b, kind, src_b, steps), {})
        return [(key[0], da[key][0], fnum(da[key][1].get(metric)), fnum(db[key][1].get(metric)))
                for key in sorted(set(da) & set(db))]
    tests = []
    ref = args.stats_reference
    xai_metrics = ("pointing_hit", "saliency_iou_topk", "deletion_auc", "insertion_auc_std")
    if ref in args.experiments:
        for other in args.experiments:
            if other == ref:
                continue
            for src in args.sources:
                for m in xai_metrics:
                    tests.append(("models", ref, other, src, src, "xai", m, str(args.steps)))
            for m in ("shapley_share_logodds", "drop_crack_removed"):
                tests.append(("models", ref, other, "", "", "rr", m, ""))
            tests.append(("models", ref, other, "", "", "task", "seg_iou", ""))
    for exp in args.experiments:
        for other_src in STAGE_SOURCES[:-1]:
            for m in xai_metrics:
                tests.append(("stages", exp, exp, "stage_fused_mm", other_src, "xai", m, str(args.stage_steps)))
    stat_rows = []
    for fam, ea, eb, sa, sb, kind, m, st in tests:
        pr = pairs_for(ea, sa, eb, sb, kind, m, st)
        if not pr:
            continue
        r = paired_stats(pr)
        stat_rows.append({"family": fam, "a": f"{ea}:{sa}" if sa else ea, "b": f"{eb}:{sb}" if sb else eb,
                          "kind": kind, "metric": m, "steps": st, **r})
    for fam in ("models", "stages"):
        idx = [i for i, r in enumerate(stat_rows) if r["family"] == fam]
        adj = holm([stat_rows[i]["p_wilcoxon"] for i in idx])
        for i, pa in zip(idx, adj):
            stat_rows[i]["p_holm"] = pa
    if stat_rows:
        flds = ["family", "a", "b", "kind", "metric", "steps", "n_images", "n_groups", "mean_a", "mean_b", "mean_diff",
                "ci_low", "ci_high", "p_wilcoxon", "p_holm", "n_folds", "fold_mean_diffs", "p_ttest_folds"]
        with open(out / "stats_tests.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=flds); w.writeheader(); w.writerows(stat_rows)
        for lang in ("en", "pt"):
            dec = (lambda s: s) if lang == "en" else (lambda s: s.replace(".", "{,}"))
            def cell(x, d=4):
                return "--" if not np.isfinite(x) else f"${dec(f'{x:.{d}f}')}$"
            def pcell(x):
                return "--" if not np.isfinite(x) else ("$<0.001$" if x < 1e-3 and lang == "en" else
                                                        "$<0{,}001$" if x < 1e-3 else cell(x, 3))
            def lab(s):
                e, _, src = s.partition(":")
                return NAMES.get(e, e) + (f" ({SRC.get(src, {}).get(lang, src)})" if src else "")
            hdr = {"en": ["Family", "A", "B", "Metric", "$n_{\\mathrm{img}}$", "$n_{\\mathrm{grp}}$", "$\\Delta$ (A$-$B)", "95\\% CI", "$p_{\\mathrm{Holm}}$"],
                   "pt": ["Família", "A", "B", "Métrica", "$n_{\\mathrm{img}}$", "$n_{\\mathrm{grp}}$", "$\\Delta$ (A$-$B)", "IC 95\\%", "$p_{\\mathrm{Holm}}$"]}[lang]
            body = [[{"models": {"en": "models", "pt": "modelos"}, "stages": {"en": "stages", "pt": "estágios"}}[r["family"]][lang],
                     lab(r["a"]), lab(r["b"]), r["metric"].replace("_", "\\_"), str(r["n_images"]), str(r["n_groups"]), cell(r["mean_diff"]),
                     ("--" if not np.isfinite(r["ci_low"]) else f"[{cell(r['ci_low'])}, {cell(r['ci_high'])}]"),
                     pcell(r["p_holm"])] for r in stat_rows]
            cap = {"en": "Paired comparisons on the same test patches. $\\Delta$ is the mean per-patch difference; the 95\\% CI is a percentile bootstrap over source images; $p_{\\mathrm{Holm}}$ is a two-sided Wilcoxon signed-rank test on the mean difference of each source image, Holm-corrected within each family.",
                   "pt": "Comparações pareadas nos mesmos \\textit{patches} de teste. $\\Delta$ é a diferença média por \\textit{patch}; o IC 95\\% é um \\textit{bootstrap} percentil sobre as imagens de origem; $p_{\\mathrm{Holm}}$ é um teste de postos sinalizados de Wilcoxon bilateral sobre a diferença média de cada imagem de origem, corrigido por Holm dentro de cada família."}[lang]
            note_tbl = out / f"tab_stats_{lang}.tex"
            lines = ["% generated by MAAL/scripts/paper/make_paper_tables.py -- do not edit by hand",
                     "\\begin{table*}[t]", "\\centering", f"\\caption{{{cap}}}", "\\label{tab:stats}",
                     "\\resizebox{\\textwidth}{!}{%", "\\begin{tabular}{llllccccc}", "\\toprule",
                     " & ".join(hdr) + " \\\\", "\\midrule"] + [" & ".join(b) + " \\\\" for b in body] + \
                    ["\\bottomrule", "\\end{tabular}}", "\\end{table*}", ""]
            note_tbl.write_text("\n".join(lines), encoding="utf-8")
    else:
        missing.append("stats: no paired data found (check --stats-reference and the experiments present)")

    with open(out / "sanity_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "map_source", "cascade_step", "randomized_group",
                                       "n", "spearman_mean", "ssim_mean"])
        for (exp, src, st, g), d in sorted(sanity.items()):
            w.writerow([exp, src, st, g, len(d["ssim"]), nanmean(d["spearman"]), nanmean(d["ssim"])])
    with open(out / "fold_values.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["experiment", "fold", "table", "metric", "map_source", "value", "n_images"])
        w.writerows(audit)
    with open(out / "provenance.csv", "w", newline="", encoding="utf-8") as f:
        fields = ["experiment", "fold", "model_type", "training_code", "epoch", "sha256", "keys", "criterion_state",
                  "fusion_conv_weight"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(prov)
    (out / "missing.txt").write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
    print(f"tables written to {out}; {len(missing)} missing items (see missing.txt)")


if __name__ == "__main__":
    main()
