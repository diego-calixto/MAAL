#!/usr/bin/env python3
"""
scripts/paper/summarize_compute.py  (new file, H-014)
====================================================
Aggregates the compute cost recorded by the cluster runs. No number is typed by hand.

Reads
  <train-root>/<model>/checkpoints/fold_<k>/fold_summary.json   (scripts/paper/train_protocol_v2.py, key 'compute')
  <eval-run-dir>/<Experiment>/fold_<k>/fold_summary.json         (scripts/paper/eval_faithfulness.py, 'elapsed_sec'; optional)
  <eval-run-dir>/run_metadata.json                               (GPU of each evaluation invocation; optional)
Writes (in --out-dir)
  compute_per_fold.csv     one row per (model, fold): GPU, epochs, wall-clock, GPU-hours, peak memory, inference time
  compute_summary.csv      one row per model: mean +- sd over folds and totals
  tab_compute_en.tex, tab_compute_pt.tex
  compute_missing.txt      folds without a fold_summary.json or without the 'compute' block

Usage (repository root):
  python scripts/paper/summarize_compute.py --train-root resultados_cluster/protocol_v2 \
         --eval-run-dir resultados_cluster/paper_faithfulness/<RUN_ID> --out-dir <manuscript>/tables
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

MODELS = [("mtlb", "V2_MTLB", "MTLB"), ("cnnam", "V2_CNNAM", "CNNAM"), ("cam", "V2_CAM", "CAM"),
          ("maal", "V2_MAAL", "MAAL"), ("maal_s", "V2_MAAL_S", "MAAL-S"), ("maal_g", "V2_MAAL_G", "MAAL-G"),
          ("maal_f", "V2_MAAL_F", "MAAL-F")]


def ms(values, nd=1, lang="en"):
    v = [x for x in values if x is not None]
    if not v:
        return "--"
    sep = "." if lang == "en" else "{,}"
    f = lambda x: f"{x:.{nd}f}".replace(".", sep)
    return f"{f(np.mean(v))} $\\pm$ {f(np.std(v, ddof=1) if len(v) > 1 else 0.0)}"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train-root", default="resultados_cluster/protocol_v2")
    p.add_argument("--eval-run-dir", default=None)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = p.parse_args()
    root, out = Path(args.train_root), Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ev = Path(args.eval_run_dir) if args.eval_run_dir else None

    rows, missing = [], []
    for mdir, exp, name in MODELS:
        for k in args.folds:
            fs = root / mdir / "checkpoints" / f"fold_{k}" / "fold_summary.json"
            if not fs.exists():
                missing.append(f"train {mdir} fold {k}: no fold_summary.json")
                continue
            s = json.loads(fs.read_text())
            c = s.get("compute")
            if c is None:
                missing.append(f"train {mdir} fold {k}: fold_summary.json has no 'compute' block")
                c = {}
            r = {"model": name, "fold": k, "gpu": c.get("gpu_name"), "epochs": s.get("epochs_run"),
                 "best_epoch": s.get("best_epoch"), "wall_clock_h": s.get("wall_clock_seconds", 0) / 3600,
                 "gpu_hours_train": c.get("gpu_hours"), "mean_train_epoch_s": c.get("mean_train_epoch_seconds"),
                 "train_images_per_s": c.get("train_images_per_second"),
                 "peak_mem_alloc_gb": c.get("peak_gpu_memory_allocated_gb"),
                 "peak_mem_reserved_gb": c.get("peak_gpu_memory_reserved_gb"),
                 "infer_ms_bs1": c.get("inference_ms_per_image_bs1"), "infer_ms_bs32": c.get("inference_ms_per_image_bs32"),
                 "precision": c.get("inference_precision"), "n_params": c.get("n_params_model"),
                 "eval_hours": None}
            if ev is not None:
                ef = ev / exp / f"fold_{k}" / "fold_summary.json"
                if ef.exists():
                    r["eval_hours"] = json.loads(ef.read_text()).get("elapsed_sec", 0) / 3600
                else:
                    missing.append(f"eval {exp} fold {k}: no fold_summary.json")
            rows.append(r)

    fields = list(rows[0].keys()) if rows else ["model"]
    with open(out / "compute_per_fold.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    summ = []
    for _, _, name in MODELS:
        R = [r for r in rows if r["model"] == name]
        if not R:
            continue
        col = lambda k: [r[k] for r in R if r[k] is not None]
        summ.append({"model": name, "folds": len(R), "gpus": ";".join(sorted({str(r["gpu"]) for r in R})),
                     "n_params": R[0]["n_params"], "epochs": col("epochs"), "epoch_s": col("mean_train_epoch_s"),
                     "train_gpu_h_total": round(sum(col("gpu_hours_train")), 3),
                     "eval_gpu_h_total": round(sum(col("eval_hours")), 3) if col("eval_hours") else None,
                     "peak_mem": col("peak_mem_alloc_gb"), "bs1": col("infer_ms_bs1"), "bs32": col("infer_ms_bs32")})
    with open(out / "compute_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "folds", "gpus", "n_params", "epochs_mean", "train_epoch_s_mean", "train_gpu_h_total",
                    "eval_gpu_h_total", "peak_mem_alloc_gb_max", "infer_ms_bs1_mean", "infer_ms_bs32_mean"])
        for s in summ:
            m = lambda v: round(float(np.mean(v)), 3) if v else None
            w.writerow([s["model"], s["folds"], s["gpus"], s["n_params"], m(s["epochs"]), m(s["epoch_s"]),
                        s["train_gpu_h_total"], s["eval_gpu_h_total"], max(s["peak_mem"]) if s["peak_mem"] else None,
                        m(s["bs1"]), m(s["bs32"])])

    gpus = sorted({g for s in summ for g in s["gpus"].split(";") if g and g != "None"})
    for lang in ("en", "pt"):
        L = {"en": dict(cap=f"Compute cost per model, measured on {', '.join(gpus) or '[GPU]'} (one GPU per fold). Epochs and "
                            "seconds per training epoch: mean $\\pm$ standard deviation over the folds; GPU-hours: total over the "
                            "folds (training, including validation and checkpointing); memory: peak allocated during training; "
                            "inference: milliseconds per image for one forward pass at batch size 1 and 32 (source: "
                            "\\texttt{fold\\_summary.json}).",
                        head="Model & Epochs & s/epoch & GPU-h & Mem. (GB) & ms/img (1) & ms/img (32)"),
             "pt": dict(cap=f"Custo computacional por modelo, medido em {', '.join(gpus) or '[GPU]'} (uma GPU por \\textit{{fold}}). "
                            "Épocas e segundos por época de treino: média $\\pm$ desvio padrão sobre os \\textit{folds}; GPU-horas: "
                            "total sobre os \\textit{folds} (treino, incluindo validação e gravação de \\textit{checkpoints}); memória: "
                            "pico alocado no treino; inferência: milissegundos por imagem numa passagem com lote 1 e 32 (fonte: "
                            "\\texttt{fold\\_summary.json}).",
                        head="Modelo & Épocas & s/época & GPU-h & Mem. (GB) & ms/img (1) & ms/img (32)")}[lang]
        dec = "." if lang == "en" else "{,}"
        num = lambda x, nd: "--" if x is None else f"{x:.{nd}f}".replace(".", dec)
        lines = ["\\begin{table}[t]", "\\centering", "\\small", f"\\caption{{{L['cap']}}}", "\\label{tab:compute}",
                 "\\begin{tabular}{lcccccc}", "\\toprule", L["head"] + " \\\\", "\\midrule"]
        for s in summ:
            lines.append(" & ".join([s["model"], ms(s["epochs"], 1, lang), ms(s["epoch_s"], 0, lang),
                                     num(s["train_gpu_h_total"], 1), num(max(s["peak_mem"]) if s["peak_mem"] else None, 1),
                                     ms(s["bs1"], 1, lang), ms(s["bs32"], 2, lang)]) + " \\\\")
        lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
        (out / f"tab_compute_{lang}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out / "compute_missing.txt").write_text("\n".join(missing) + ("\n" if missing else ""), encoding="utf-8")
    tot = sum(s["train_gpu_h_total"] for s in summ)
    print(f"{len(rows)} fold rows, {len(summ)} models, total training GPU-hours {tot:.2f}; missing: {len(missing)}")


if __name__ == "__main__":
    main()
