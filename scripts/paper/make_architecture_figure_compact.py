#!/usr/bin/env python3
"""
scripts/paper/make_architecture_figure_compact.py  (new file, H-019)
=====================================================================
Compact one-panel architecture figure for the main body of the paper (the detailed two-panel figure of
make_architecture_figure_detailed.py moves to the appendix). It encodes only what the code computes:

  src/utils/common.py       shared ResNet-50 encoder, stages F1..F4 (256/512/1024/2048 channels, strides 4/8/16/32);
                            segmentation decoder D(F1..F4) -> Y_hat (L_seg, BCE)
  src/models/maal.py        per-stage 1x1 conv without bias -> bilinear resize to H/4 -> A_l;
                            1x1 fusion conv without bias -> S = sum_l v_l A_l;
                            classifier z = W GAP(F4) + b_c (does not read S); L_align(S, M), BCE + Dice, positives
  src/models/maal_scaled.py MAAL-S: same classifier as MAAL, aligned map s*S, s = exp(rho)
  src/models/maal_faithful.py MAAL-F: no linear classifier, z1 = mean(S) + b, z0 = 0; aligned map s*S
  total loss                L = L_cls + L_seg + 0.05 L_align

Usage:  python scripts/paper/make_architecture_figure_compact.py --out-dir <manuscript>/midia
Writes maal_architecture_compact_{en,pt}.{pdf,png}.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

TXT = {
    "en": dict(x="input $x$\n$3{\\times}H{\\times}W$", enc="shared encoder (ResNet-50)",
               proj="1×1 conv\n+ resize", fuse="1×1 fusion\n$S=\\sum_l v_l A_l$",
               cls="MAAL, MAAL-S\n$z=W\\,\\mathrm{GAP}(F_4)+b_c$",
               clsf="MAAL-F\n$z_1=\\overline{S}+b,\\ z_0=0$",
               lcls="$\\mathcal{L}_{\\mathrm{cls}}$",
               align="$\\mathcal{L}_{\\mathrm{align}}(\\tilde S, M)$\nBCE + Dice, positives",
               tilde="$\\tilde S=S$ (MAAL)\n$\\tilde S=sS,\\ s=e^{\\rho}$ (MAAL-S, -F)",
               dec="segmentation decoder $\\mathcal{D}\\ \\rightarrow\\ \\hat Y$",
               lseg="$\\mathcal{L}_{\\mathrm{seg}}$", notread="S is not read\nby this classifier"),
    "pt": dict(x="entrada $x$\n$3{\\times}H{\\times}W$", enc="encoder compartilhado (ResNet-50)",
               proj="conv 1×1\n+ reamostra", fuse="fusão 1×1\n$S=\\sum_l v_l A_l$",
               cls="MAAL, MAAL-S\n$z=W\\,\\mathrm{GAP}(F_4)+b_c$",
               clsf="MAAL-F\n$z_1=\\overline{S}+b,\\ z_0=0$",
               lcls="$\\mathcal{L}_{\\mathrm{cls}}$",
               align="$\\mathcal{L}_{\\mathrm{align}}(\\tilde S, M)$\nBCE + Dice, positivos",
               tilde="$\\tilde S=S$ (MAAL)\n$\\tilde S=sS,\\ s=e^{\\rho}$ (MAAL-S, -F)",
               dec="decodificador de segmentação $\\mathcal{D}\\ \\rightarrow\\ \\hat Y$",
               lseg="$\\mathcal{L}_{\\mathrm{seg}}$", notread="S não é lido\npor este classificador"),
}
C_ENC, C_MAP, C_CLS, C_CLSF, C_SEG, C_LOSS = "#dbe7f3", "#fde9c9", "#d9eed9", "#cfe3cf", "#e8e1f1", "#f6d5d5"
FS = 7


def box(ax, x, y, w, h, text, color, fs=FS, ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=color, ec="#333333", lw=0.8, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)


def arrow(ax, x0, y0, x1, y1, ls="-", color="#333333"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, linestyle=ls, shrinkA=0, shrinkB=0))


def draw(t):
    fig, ax = plt.subplots(figsize=(6.75, 2.15))
    ax.set_xlim(0, 27); ax.set_ylim(0, 8.6); ax.axis("off")
    # input and the four encoder stages (channels, stride)
    box(ax, 0.0, 5.6, 2.3, 1.6, t["x"], "white", fs=6.5)
    ax.text(8.5, 8.2, t["enc"], ha="center", va="center", fontsize=FS, style="italic")
    xs = [3.0, 5.85, 8.7, 11.55]
    W = 2.55
    for l, (x, c) in enumerate(zip(xs, [256, 512, 1024, 2048]), start=1):
        box(ax, x, 5.6, W, 1.6, f"$F_{l}$\n{c} ch, /{2 ** (l + 1)}", C_ENC, fs=6.5)
    arrow(ax, 2.3, 6.4, 3.0, 6.4)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, a + W, 6.4, b, 6.4)
    # per-stage maps A_l and the fusion S (bus below the maps)
    for l, x in enumerate(xs, start=1):
        box(ax, x, 3.5, W, 1.5, t["proj"] + f"\n$\\rightarrow A_{l}$", C_MAP, fs=6.3)
        arrow(ax, x + W / 2, 5.6, x + W / 2, 5.0)
        ax.plot([x + W / 2, x + W / 2], [3.5, 3.0], color="#333333", lw=0.8)
    ax.plot([xs[0] + W / 2, 14.0], [3.0, 3.0], color="#333333", lw=0.8)
    box(ax, 14.6, 2.3, 3.0, 1.5, t["fuse"], C_MAP, fs=6.5)
    arrow(ax, 14.0, 3.0, 14.6, 3.0)
    # MAAL / MAAL-S classifier: reads F4 only
    box(ax, 14.6, 5.6, 4.0, 1.6, t["cls"], C_CLS, fs=6.5)
    arrow(ax, xs[-1] + W, 6.4, 14.6, 6.4)
    box(ax, 19.4, 5.8, 1.5, 1.2, t["lcls"], C_LOSS)
    arrow(ax, 18.6, 6.4, 19.4, 6.4)
    ax.text(21.1, 6.4, t["notread"], ha="left", va="center", fontsize=6, color="#555555", style="italic")
    # MAAL-F head: the logit is the spatial mean of S
    box(ax, 18.6, 2.3, 3.6, 1.5, t["clsf"], C_CLSF, ls="--", fs=6.5)
    arrow(ax, 17.6, 3.05, 18.6, 3.05, ls="--")
    box(ax, 23.0, 2.45, 1.5, 1.2, t["lcls"], C_LOSS)
    arrow(ax, 22.2, 3.05, 23.0, 3.05, ls="--")
    # alignment loss on positives
    box(ax, 18.6, 0.2, 4.4, 1.5, t["align"], C_LOSS, fs=6.5)
    ax.plot([16.1, 16.1], [2.3, 0.95], color="#333333", lw=0.8)
    arrow(ax, 16.1, 0.95, 18.6, 0.95)
    ax.text(23.25, 0.95, t["tilde"], ha="left", va="center", fontsize=6.3)
    # segmentation decoder, fed by F1..F4
    box(ax, 3.0, 0.2, 10.0, 1.5, t["dec"], C_SEG)
    arrow(ax, 5.7, 6.4, 5.7, 1.7, color="#777777")
    ax.text(5.85, 2.35, "$F_1,\\dots,F_4$", fontsize=6, color="#555555", va="center")
    box(ax, 13.5, 0.35, 1.4, 1.2, t["lseg"], C_LOSS, fs=7)
    arrow(ax, 13.0, 0.95, 13.5, 0.95)
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for lang, t in TXT.items():
        fig = draw(t)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"maal_architecture_compact_{lang}.{ext}", dpi=220, bbox_inches="tight")
        plt.close(fig)
        print("wrote", out / f"maal_architecture_compact_{lang}.pdf")


if __name__ == "__main__":
    main()
