#!/usr/bin/env python3
"""
scripts/paper/make_architecture_figure_compact.py  (new file, H-019; legibility and labels revised in H-027)
=====================================================================
Compact one-panel architecture figure for the main body of the paper (the detailed two-panel figure of
make_architecture_figure_detailed.py moves to the appendix). It encodes only what the code computes:

  src/utils/common.py       shared ResNet-50 encoder, stages F1..F4 (256/512/1024/2048 channels, strides 4/8/16/32);
                            segmentation decoder D(F1..F4) -> Y_hat (L_seg, BCE)
  src/models/maal.py        per-stage 1x1 conv without bias -> bilinear resize to H/4 -> A_l;
                            1x1 fusion conv without bias -> S = sum_l v_l A_l;
                            classifier z = W GAP(F4) + b_c (does not read S);
                            L_align: map upsampled to HxW, BCE + (1 - Dice), positive patches only
  src/models/maal_scaled.py MAAL-S: same classifier as MAAL, aligned map s*S, s = exp(rho)
  src/models/maal_faithful.py MAAL-F: no linear classifier, z1 = mean(S) + b, z0 = 0; aligned map s*S
  total loss                L = L_cls + L_seg + 0.05 L_align

The figure is drawn at its printed size (6.75 in, \\textwidth of the ICML template), so the font sizes below are
the printed sizes (at least 7 pt). After drawing, every box label is checked to fit inside its box.

Usage:  python scripts/paper/make_architecture_figure_compact.py --out-dir <manuscript>/midia
Writes maal_architecture_compact_{en,pt}.{pdf,png}.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix"})

TXT = {
    "en": dict(x="input $x$\n$3{\\times}H{\\times}W$", enc="shared encoder (ResNet-50)", ch="ch",
               proj="1×1 conv\n+ resize", fuse="1×1 fusion\n$S=\\sum_l v_l A_l$",
               cls="MAAL, MAAL-S\n$z=W\\,\\mathrm{GAP}(F_4)+b_c$",
               clsf="MAAL-F\n$z_1=\\overline{S}+b,\\ z_0=0$",
               lcls="$\\mathcal{L}_{\\mathrm{cls}}$",
               align="$\\mathcal{L}_{\\mathrm{align}}(\\hat S, M)$\nBCE + (1−Dice), positives",
               tilde="$\\hat S$: $\\tilde S$ upsampled to $H{\\times}W$\n$\\tilde S=S$ (MAAL)\n$\\tilde S=sS,\\ s=e^{\\rho}$ (MAAL-S, -F)",
               dec="segmentation decoder $\\mathcal{D}\\ \\rightarrow\\ \\hat Y$",
               lseg="$\\mathcal{L}_{\\mathrm{seg}}$", notread="$S$ is not read\nby this classifier"),
    "pt": dict(x="entrada $x$\n$3{\\times}H{\\times}W$", enc="encoder compartilhado (ResNet-50)", ch="can.",
               proj="conv 1×1\n+ reamostra", fuse="fusão 1×1\n$S=\\sum_l v_l A_l$",
               cls="MAAL, MAAL-S\n$z=W\\,\\mathrm{GAP}(F_4)+b_c$",
               clsf="MAAL-F\n$z_1=\\overline{S}+b,\\ z_0=0$",
               lcls="$\\mathcal{L}_{\\mathrm{cls}}$",
               align="$\\mathcal{L}_{\\mathrm{align}}(\\hat S, M)$\nBCE + (1−Dice), positivos",
               tilde="$\\hat S$: $\\tilde S$ ampliado para $H{\\times}W$\n$\\tilde S=S$ (MAAL)\n$\\tilde S=sS,\\ s=e^{\\rho}$ (MAAL-S, -F)",
               dec="decodificador de segmentação $\\mathcal{D}\\ \\rightarrow\\ \\hat Y$",
               lseg="$\\mathcal{L}_{\\mathrm{seg}}$", notread="$S$ não é lido\npor este classificador"),
}
C_ENC, C_MAP, C_CLS, C_CLSF, C_SEG, C_LOSS = "#dbe7f3", "#fde9c9", "#d9eed9", "#cfe3cf", "#e8e1f1", "#f6d5d5"
FS = 7          # printed size in pt; no text is smaller
BOXES = []      # (patch, text) pairs, checked by check_fit()


def box(ax, x, y, w, h, text, color, fs=FS, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                       fc=color, ec="#333333", lw=0.8, linestyle=ls)
    ax.add_patch(p)
    t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)
    BOXES.append((p, t))


def arrow(ax, x0, y0, x1, y1, ls="-", color="#333333"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, linestyle=ls, shrinkA=0, shrinkB=0))


def check_fit(fig):
    """Returns the labels that do not fit inside their box (printed extents)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = []
    for p, t in BOXES:
        bb_t, bb_p = t.get_window_extent(r), p.get_window_extent(r)
        if bb_t.x0 < bb_p.x0 or bb_t.x1 > bb_p.x1 or bb_t.y0 < bb_p.y0 or bb_t.y1 > bb_p.y1:
            bad.append(t.get_text().replace("\n", " | "))
    return bad


def draw(t):
    BOXES.clear()
    fig, ax = plt.subplots(figsize=(6.75, 2.35))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 27); ax.set_ylim(0, 9.0); ax.axis("off")
    # input and the four encoder stages (channels, stride)
    box(ax, 0.0, 6.0, 2.3, 1.7, t["x"], "white")
    ax.text(8.5, 8.6, t["enc"], ha="center", va="center", fontsize=FS, style="italic")
    xs = [3.0, 5.85, 8.7, 11.55]
    W = 2.55
    for l, (x, c) in enumerate(zip(xs, [256, 512, 1024, 2048]), start=1):
        box(ax, x, 6.0, W, 1.7, f"$F_{l}$\n{c} {t['ch']}, /{2 ** (l + 1)}", C_ENC)
    arrow(ax, 2.3, 6.85, 3.0, 6.85)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, a + W, 6.85, b, 6.85)
    # every stage feeds the decoder: grey bus below the stages, down to the decoder on the left
    for x in xs:
        ax.plot([x + 0.3, x + 0.3], [6.0, 5.65], color="#888888", lw=0.7)
    ax.plot([2.65, xs[-1] + 0.3], [5.65, 5.65], color="#888888", lw=0.7)
    ax.plot([2.65, 2.65], [5.65, 1.0], color="#888888", lw=0.7)
    arrow(ax, 2.65, 1.0, 3.0, 1.0, color="#888888")
    ax.text(2.45, 3.7, "$F_1,\\dots,F_4$", fontsize=FS, color="#555555", va="center", ha="right", rotation=90)
    # per-stage maps A_l and the fusion S (bus below the maps)
    for l, x in enumerate(xs, start=1):
        box(ax, x, 3.6, W, 1.75, t["proj"] + f"\n$\\rightarrow A_{l}$", C_MAP)
        arrow(ax, x + W / 2, 6.0, x + W / 2, 5.35)
        ax.plot([x + W / 2, x + W / 2], [3.6, 3.1], color="#333333", lw=0.8)
    ax.plot([xs[0] + W / 2, 14.0], [3.1, 3.1], color="#333333", lw=0.8)
    box(ax, 14.6, 2.3, 3.2, 1.6, t["fuse"], C_MAP)
    arrow(ax, 14.0, 3.1, 14.6, 3.1)
    # MAAL / MAAL-S classifier: reads F4 only
    box(ax, 14.6, 6.0, 4.3, 1.7, t["cls"], C_CLS)
    arrow(ax, xs[-1] + W, 6.85, 14.6, 6.85)
    box(ax, 19.6, 6.25, 1.5, 1.2, t["lcls"], C_LOSS)
    arrow(ax, 18.9, 6.85, 19.6, 6.85)
    ax.text(21.3, 6.85, t["notread"], ha="left", va="center", fontsize=FS, color="#555555", style="italic")
    # MAAL-F head: the logit is the spatial mean of S
    box(ax, 18.7, 2.3, 4.0, 1.6, t["clsf"], C_CLSF, ls="--")
    arrow(ax, 17.8, 3.1, 18.7, 3.1, ls="--")
    box(ax, 23.4, 2.5, 1.5, 1.2, t["lcls"], C_LOSS)
    arrow(ax, 22.7, 3.1, 23.4, 3.1, ls="--")
    # alignment loss on positives
    box(ax, 15.2, 0.1, 5.6, 1.6, t["align"], C_LOSS)
    arrow(ax, 16.2, 2.3, 16.2, 1.7)
    ax.text(21.1, 0.9, t["tilde"], ha="left", va="center", fontsize=FS)
    # segmentation decoder, fed by F1..F4
    box(ax, 3.0, 0.2, 9.6, 1.6, t["dec"], C_SEG)
    box(ax, 13.2, 0.4, 1.4, 1.2, t["lseg"], C_LOSS)
    arrow(ax, 12.6, 1.0, 13.2, 1.0)
    return fig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", required=True)
    a = p.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ok = True
    for lang, t in TXT.items():
        fig = draw(t)
        bad = check_fit(fig)
        for b in bad:
            print(f"[{lang}] label does not fit its box: {b}", file=sys.stderr)
        ok &= not bad
        for ext in ("pdf", "png"):
            fig.savefig(out / f"maal_architecture_compact_{lang}.{ext}", dpi=300)
        plt.close(fig)
        print("wrote", out / f"maal_architecture_compact_{lang}.pdf")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
