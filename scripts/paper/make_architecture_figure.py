#!/usr/bin/env python3
"""
scripts/paper/make_architecture_figure.py  (new file)
=====================================================
Draws the MAAL / MAAL-F architecture diagram used in the paper (Fig. "maal_architeture"), in English and
Portuguese. The diagram only encodes what src/models/maal.py and src/models/maal_faithful.py compute:

  shared ResNet-50 stages F1..F4 (256/512/1024/2048 ch, strides 4/8/16/32)
  -> 1x1 conv (no bias) per stage -> bilinear resize to H/4 -> A1..A4
  -> 1x1 fusion conv (no bias) -> S
  MAAL  : z = FC(GAP(F4)); L_align(S, M) on positive images; S is not read by the classifier
  MAAL-F: z1 = mean(S) + b, z0 = 0; L_align(s*S, M) with s = exp(rho)
  both  : segmentation decoder D(F1..F4) -> Y_hat, L_seg; L = L_cls + L_seg + 0.05 L_align

Usage:  python scripts/paper/make_architecture_figure.py --out-dir <manuscript>/midia
Writes maal_architecture_en.pdf/.png and maal_architecture_pt.pdf/.png.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

TXT = {
    "en": dict(enc="Shared encoder\n(ResNet-50)", stage="$F_{%d}$", proj="1×1 conv\n(no bias)", up="resize\nto $H/4$",
               fuse="1×1 fusion\n$S=\\sum_l v_l A_l$", dec="Segmentation decoder $\\mathcal{D}$", seg="$\\hat{Y}$",
               lseg="$\\mathcal{L}_{seg}$", gap="GAP", fc="FC", lcls="$\\mathcal{L}_{cls}$",
               align="$\\mathcal{L}_{align}$\n(positives,\nBCE + Dice)", mask="mask $M$",
               mean="spatial mean\n$z_1=\\overline{S}+b$, $z_0=0$", scale="$s\\cdot S$,\n$s=e^{\\rho}$",
               maal="(a) MAAL: auxiliary map (not read by the classifier)",
               maalf="(b) MAAL-F: map on the decision path",
               total="$\\mathcal{L}=\\mathcal{L}_{cls}+\\mathcal{L}_{seg}+0.05\\,\\mathcal{L}_{align}$", x="$x$"),
    "pt": dict(enc="Encoder\ncompartilhado\n(ResNet-50)", stage="$F_{%d}$", proj="conv 1×1\n(sem viés)", up="reamostra\npara $H/4$",
               fuse="fusão 1×1\n$S=\\sum_l v_l A_l$", dec="Decodificador de segmentação $\\mathcal{D}$", seg="$\\hat{Y}$",
               lseg="$\\mathcal{L}_{seg}$", gap="GAP", fc="FC", lcls="$\\mathcal{L}_{cls}$",
               align="$\\mathcal{L}_{align}$\n(positivas,\nBCE + Dice)", mask="máscara $M$",
               mean="média espacial\n$z_1=\\overline{S}+b$, $z_0=0$", scale="$s\\cdot S$,\n$s=e^{\\rho}$",
               maal="(a) MAAL: mapa auxiliar (não lido pelo classificador)",
               maalf="(b) MAAL-F: mapa no caminho de decisão",
               total="$\\mathcal{L}=\\mathcal{L}_{cls}+\\mathcal{L}_{seg}+0{,}05\\,\\mathcal{L}_{align}$", x="$x$"),
}
C_ENC, C_MAP, C_CLS, C_SEG, C_LOSS = "#dbe7f3", "#fde9c9", "#d9eed9", "#e8e1f1", "#f6d5d5"


def box(ax, x, y, w, h, text, color, fs=8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
            fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#333333", linestyle=ls, shrinkA=0, shrinkB=0))


def panel(ax, t, variant):
    ax.set_xlim(0, 20); ax.set_ylim(0, 7.2); ax.axis("off")
    ax.text(0.1, 7.0, t["maal"] if variant == "maal" else t["maalf"], fontsize=9, fontweight="bold", va="top")
    box(ax, 0.1, 3.0, 0.8, 1.0, t["x"], "white", fs=10)
    box(ax, 1.3, 1.6, 2.2, 4.4, t["enc"], C_ENC, fs=8, bold=True)
    ys = [5.0, 3.9, 2.8, 1.7]
    arrow(ax, 0.9, 3.5, 1.3, 3.5)
    for i, y in enumerate(ys):
        i = 3 - i  # F4 on top (it also feeds the MAAL classifier), F1 at the bottom
        box(ax, 3.9, y, 0.9, 0.8, t["stage"] % (i + 1), C_ENC, fs=9)
        arrow(ax, 3.5, y + 0.4, 3.9, y + 0.4)
        box(ax, 5.2, y, 1.6, 0.8, t["proj"], C_MAP, fs=6.5)
        arrow(ax, 4.8, y + 0.4, 5.2, y + 0.4)
        box(ax, 7.2, y, 1.4, 0.8, t["up"], C_MAP, fs=6.5)
        arrow(ax, 6.8, y + 0.4, 7.2, y + 0.4)
        ax.text(8.75, y + 0.4, "$A_{%d}$" % (i + 1), fontsize=8, va="center")
        arrow(ax, 9.2, y + 0.4, 9.7, 3.75)
    box(ax, 9.7, 3.15, 2.2, 1.2, t["fuse"], C_MAP, fs=7.5)
    # decoder (both)
    box(ax, 5.2, 0.15, 6.7, 0.9, t["dec"], C_SEG, fs=8)
    arrow(ax, 2.4, 1.6, 2.4, 0.6); arrow(ax, 2.4, 0.6, 5.2, 0.6)
    ax.text(12.15, 0.6, t["seg"], fontsize=9, va="center")
    arrow(ax, 11.9, 0.6, 12.0, 0.6)
    box(ax, 12.8, 0.15, 1.4, 0.9, t["lseg"], C_LOSS, fs=9)
    arrow(ax, 12.5, 0.6, 12.8, 0.6)
    box(ax, 17.0, 0.15, 2.9, 0.9, t["total"], "white", fs=6.8)
    if variant == "maal":
        # classifier from F4 only
        box(ax, 12.8, 5.7, 1.1, 0.8, t["gap"], C_CLS, fs=8)
        box(ax, 14.3, 5.7, 1.1, 0.8, t["fc"], C_CLS, fs=8)
        arrow(ax, 4.35, 5.8, 4.35, 6.1); arrow(ax, 4.35, 6.1, 12.8, 6.1)
        arrow(ax, 13.9, 6.1, 14.3, 6.1)
        ax.text(15.6, 6.1, "$z$", fontsize=9, va="center")
        box(ax, 16.3, 5.7, 1.4, 0.8, t["lcls"], C_LOSS, fs=9)
        arrow(ax, 15.9, 6.1, 16.3, 6.1)
        # alignment on S
        box(ax, 12.8, 2.95, 2.1, 1.6, t["align"], C_LOSS, fs=7.5)
        arrow(ax, 11.9, 3.75, 12.8, 3.75)
    else:
        box(ax, 12.8, 4.9, 2.6, 1.2, t["mean"], C_CLS, fs=7)
        arrow(ax, 10.8, 4.35, 10.8, 5.5); arrow(ax, 10.8, 5.5, 12.8, 5.5)
        box(ax, 16.3, 5.1, 1.4, 0.8, t["lcls"], C_LOSS, fs=9)
        arrow(ax, 15.4, 5.5, 16.3, 5.5)
        box(ax, 12.8, 2.95, 1.4, 1.6, t["scale"], C_MAP, fs=7.5)
        arrow(ax, 11.9, 3.75, 12.8, 3.75)
        box(ax, 14.6, 2.95, 2.1, 1.6, t["align"], C_LOSS, fs=7.5)
        arrow(ax, 14.2, 3.75, 14.6, 3.75)
    xm = 13.85 if variant == "maal" else 15.65   # centre of the L_align box
    ax.text(xm, 2.05, t["mask"], fontsize=7.5, ha="center", va="center")
    arrow(ax, xm, 2.3, xm, 2.95)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans"})
    for lang, t in TXT.items():
        fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.2))
        panel(axes[0], t, "maal"); panel(axes[1], t, "maalf")
        fig.tight_layout(h_pad=0.4)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"maal_architecture_{lang}.{ext}", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("wrote", out / f"maal_architecture_{lang}.pdf")


if __name__ == "__main__":
    main()
