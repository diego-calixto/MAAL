#!/usr/bin/env python3
"""
scripts/paper/make_architecture_figure_detailed.py  (new file, H-010)
====================================================================
Detailed data-path diagram of MAAL (src/models/maal.py) and MAAL-F (src/models/maal_faithful.py), with tensor
shapes for H = W = 384 (IMAGE_SIZE in src/utils/common.py) and parameter counts measured on the implementation.
Every box corresponds to a module or tensor of the code:

  CrackDataset           : 224x224 patch -> cv2.resize to 384x384, ImageNet normalisation; mask resized (nearest)
  SharedEncoder          : stem (conv1,bn1,relu,maxpool) 64x96x96 -> layer1 F1 256x96x96 -> layer2 F2 512x48x48
                           -> layer3 F3 1024x24x24 -> layer4 F4 2048x12x12            (23,508,032 parameters)
  saliency_heads[l]      : Conv2d(C_l, 1, 1, bias=False) -> F.interpolate to 96x96 (bilinear, align_corners) -> A_l
  fusion_conv            : Conv2d(4, 1, 1, bias=False) -> S (1x96x96)                    (4 parameters)
  MAAL  classifier       : fc(GAP(F4)) -> logits (2)                                      (4,098 parameters)
  MAAL-F decision        : z_1 = mean(S) + b ; z = (0, z_1) ; aligned map s*S, s = exp(rho) (2 parameters: b, rho)
  MultiTaskLoss          : S (or s*S) upsampled to 384x384 (bilinear), BCE + (1 - Dice) on positive patches only
  SegmentationDecoder    : up4([F4, F3->12x12]) 1024x24x24 ; up3([d4, F2->24x24]) 512x48x48 ;
                           up2([d3, F1->48x48]) 256x96x96 ; head conv3x3->64, ReLU, Dropout2d, x4 up, conv1x1 -> 1x384x384
                           (37,311,873 parameters). The encoder stage is resized DOWN to the decoder resolution.
Totals: MAAL 60,827,847 ; MAAL-F 60,823,751.

Usage: python scripts/paper/make_architecture_figure_detailed.py --out-dir <dir>
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

C_IN, C_ENC, C_MAP, C_CLS, C_SEG, C_LOSS = "#ffffff", "#dbe7f3", "#fde9c9", "#d9eed9", "#e8e1f1", "#f6d5d5"

T = {
    "en": dict(
        title_a="(a) MAAL — the aligned map $S$ is an auxiliary output; the classifier reads GAP($F_4$)   [60,827,847 parameters]",
        title_b="(b) MAAL-F — the aligned map $S$ is the decision: $z_1=\\overline{S}+b$   [60,823,751 parameters]",
        inp="patch 224×224\n→ resize 384×384\nImageNet norm.\n$x$: 3×384×384",
        stem="stem\nconv7×7/2, BN,\nReLU, maxpool\n64×96×96",
        F=["$F_1$ (layer1)\n256×96×96", "$F_2$ (layer2)\n512×48×48", "$F_3$ (layer3)\n1024×24×24", "$F_4$ (layer4)\n2048×12×12"],
        enc="shared ResNet-50 encoder (ImageNet init., fine-tuned) — 23,508,032 parameters",
        head=["1×1 conv $w_1$\n(256 p.)", "1×1 conv $w_2$\n(512 p.)", "1×1 conv $w_3$\n(1,024 p.)", "1×1 conv $w_4$\n(2,048 p.)"],
        up=["(already 96×96)\n$A_1$ 1×96×96", "bilinear ↑\n$A_2$ 1×96×96", "bilinear ↑\n$A_3$ 1×96×96", "bilinear ↑\n$A_4$ 1×96×96"],
        fuse="1×1 fusion (no bias)\n$S=\\sum_l v_l A_l$\n1×96×96  (4 p.)",
        gap="GAP\n2048", fc="FC\n2048→2\n(4,098 p.)", lcls="$\\mathcal{L}_{cls}$\nCE vs $y$",
        mean="spatial mean\n$z_1=\\overline{S}+b$\n$z=(0,\\,z_1)$\n($b$: 1 p.)",
        scale="$s\\cdot S$\n$s=e^{\\rho}$\n($\\rho$: 1 p.)",
        up384="bilinear ↑\n1×384×384",
        align="$\\mathcal{L}_{align}$\nBCE + (1−Dice)\npositives only",
        mask="mask $M$\n1×384×384",
        dec=["head: conv3×3→64,\nReLU, Drop, ×4 ↑,\nconv1×1 → $\\hat Y$", "up2: [$d_3$ ⊕ $F_1$↓48]\n↑×2, conv3×3, BN,\nReLU, Drop → 256×96²",
             "up3: [$d_4$ ⊕ $F_2$↓24]\n↑×2, conv3×3, BN,\nReLU, Drop → 512×48²", "up4: [$F_4$ ⊕ $F_3$↓12]\n↑×2, conv3×3, BN,\nReLU, Drop → 1024×24²"],
        decname="segmentation decoder $\\mathcal{D}$ — 37,311,873 parameters (same in every model)",
        yhat="$\\hat Y$\n1×384×384", lseg="$\\mathcal{L}_{seg}$\nBCE vs $M$\n(all patches)",
        total="$\\mathcal{L}=\\mathcal{L}_{cls}+\\mathcal{L}_{seg}+0.05\\,\\mathcal{L}_{align}$",
    ),
    "pt": dict(
        title_a="(a) MAAL — o mapa alinhado $S$ é uma saída auxiliar; o classificador lê GAP($F_4$)   [60.827.847 parâmetros]",
        title_b="(b) MAAL-F — o mapa alinhado $S$ é a decisão: $z_1=\\overline{S}+b$   [60.823.751 parâmetros]",
        inp="patch 224×224\n→ redimens. 384×384\nnorm. ImageNet\n$x$: 3×384×384",
        stem="stem\nconv7×7/2, BN,\nReLU, maxpool\n64×96×96",
        F=["$F_1$ (layer1)\n256×96×96", "$F_2$ (layer2)\n512×48×48", "$F_3$ (layer3)\n1024×24×24", "$F_4$ (layer4)\n2048×12×12"],
        enc="encoder ResNet-50 compartilhado (inic. ImageNet, ajustado) — 23.508.032 parâmetros",
        head=["conv 1×1 $w_1$\n(256 p.)", "conv 1×1 $w_2$\n(512 p.)", "conv 1×1 $w_3$\n(1.024 p.)", "conv 1×1 $w_4$\n(2.048 p.)"],
        up=["(já 96×96)\n$A_1$ 1×96×96", "bilinear ↑\n$A_2$ 1×96×96", "bilinear ↑\n$A_3$ 1×96×96", "bilinear ↑\n$A_4$ 1×96×96"],
        fuse="fusão 1×1 (sem viés)\n$S=\\sum_l v_l A_l$\n1×96×96  (4 p.)",
        gap="GAP\n2048", fc="FC\n2048→2\n(4.098 p.)", lcls="$\\mathcal{L}_{cls}$\nEC vs $y$",
        mean="média espacial\n$z_1=\\overline{S}+b$\n$z=(0,\\,z_1)$\n($b$: 1 p.)",
        scale="$s\\cdot S$\n$s=e^{\\rho}$\n($\\rho$: 1 p.)",
        up384="bilinear ↑\n1×384×384",
        align="$\\mathcal{L}_{align}$\nBCE + (1−Dice)\nsó positivas",
        mask="máscara $M$\n1×384×384",
        dec=["cabeça: conv3×3→64,\nReLU, Drop, ×4 ↑,\nconv1×1 → $\\hat Y$", "up2: [$d_3$ ⊕ $F_1$↓48]\n↑×2, conv3×3, BN,\nReLU, Drop → 256×96²",
             "up3: [$d_4$ ⊕ $F_2$↓24]\n↑×2, conv3×3, BN,\nReLU, Drop → 512×48²", "up4: [$F_4$ ⊕ $F_3$↓12]\n↑×2, conv3×3, BN,\nReLU, Drop → 1024×24²"],
        decname="decodificador de segmentação $\\mathcal{D}$ — 37.311.873 parâmetros (igual em todos os modelos)",
        yhat="$\\hat Y$\n1×384×384", lseg="$\\mathcal{L}_{seg}$\nBCE vs $M$\n(todos)",
        total="$\\mathcal{L}=\\mathcal{L}_{cls}+\\mathcal{L}_{seg}+0{,}05\\,\\mathcal{L}_{align}$",
    ),
}


def box(ax, x, y, w, h, text, color, fs=7, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=color, ec="#333333", lw=0.8))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def arrow(ax, x0, y0, x1, y1, ls="-", color="#333333"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.8, color=color, linestyle=ls, shrinkA=0, shrinkB=0))


def line(ax, xs, ys, color="#333333"):
    ax.plot(xs, ys, color=color, lw=0.8)


# column x positions of F1..F4 (stage boxes are W wide)
COLS = [4.6, 7.4, 10.2, 13.0]
W, H = 2.2, 1.1
Y_ENC, Y_HEAD, Y_UP, Y_DEC = 8.0, 6.3, 4.8, 0.9


def panel(ax, t, variant):
    ax.set_xlim(0, 24.5); ax.set_ylim(-0.4, 10.2); ax.axis("off")
    ax.text(0.05, 10.0, t["title_a"] if variant == "maal" else t["title_b"], fontsize=9.5, fontweight="bold", va="top")
    # input and stem
    box(ax, 0.05, Y_ENC - 0.25, 1.9, 1.6, t["inp"], C_IN, fs=6.5)
    box(ax, 2.3, Y_ENC, 1.9, H, t["stem"], C_ENC, fs=6)
    arrow(ax, 1.95, Y_ENC + H / 2, 2.3, Y_ENC + H / 2)
    arrow(ax, 4.2, Y_ENC + H / 2, COLS[0], Y_ENC + H / 2)
    ax.text(2.3, Y_ENC + H + 0.25, t["enc"], fontsize=6.5, style="italic", color="#335")
    for l, cx in enumerate(COLS):
        box(ax, cx, Y_ENC, W, H, t["F"][l], C_ENC, fs=7)
        if l < 3:
            arrow(ax, cx + W, Y_ENC + H / 2, COLS[l + 1], Y_ENC + H / 2)
        # saliency head and resize (narrower boxes, left part of the column)
        hw = 1.55
        box(ax, cx, Y_HEAD, hw, 0.95, t["head"][l], C_MAP, fs=6)
        arrow(ax, cx + hw / 2, Y_ENC, cx + hw / 2, Y_HEAD + 0.95)
        box(ax, cx, Y_UP, hw, 0.95, t["up"][l], C_MAP, fs=6)
        arrow(ax, cx + hw / 2, Y_HEAD, cx + hw / 2, Y_UP + 0.95)
        # bus to the fusion
        line(ax, [cx + hw / 2, cx + hw / 2], [Y_UP, 4.35])
        # decoder feed (right part of the column)
        fx = cx + 1.95
        line(ax, [fx, fx], [Y_ENC, 3.1])
        # F_l feeds the decoder block of column l+1 (F4 feeds up4 in its own column)
        tgt = COLS[min(l + 1, 3)] + (0.55 if l < 3 else 1.6)
        arrow(ax, fx, 3.1, tgt, Y_DEC + 1.45)
    line(ax, [COLS[0] + 0.775, 16.0], [4.35, 4.35])
    arrow(ax, 16.0, 4.35, 16.0, 4.6)
    box(ax, 15.6, 4.6, 2.5, 1.3, t["fuse"], C_MAP, fs=6.5)

    # decoder row (data flows right to left: up4 -> up3 -> up2 -> head -> Y_hat)
    for l, cx in enumerate(COLS):
        box(ax, cx - 0.1, Y_DEC, 2.6, 1.45, t["dec"][l], C_SEG, fs=5.6)
        if l > 0:
            arrow(ax, cx - 0.1, Y_DEC + 0.72, COLS[l - 1] + 2.5, Y_DEC + 0.72)
    ax.text(COLS[0], Y_DEC - 0.35, t["decname"], fontsize=6.5, style="italic", color="#435")
    box(ax, 2.3, Y_DEC + 0.2, 1.6, 1.05, t["yhat"], C_SEG, fs=6.5)
    arrow(ax, COLS[0] - 0.1, Y_DEC + 0.72, 3.9, Y_DEC + 0.72)
    box(ax, 0.3, Y_DEC + 0.2, 1.5, 1.05, t["lseg"], C_LOSS, fs=7)
    arrow(ax, 2.3, Y_DEC + 0.72, 1.8, Y_DEC + 0.72)

    # alignment branch
    xs = 18.6
    if variant == "maalf":
        box(ax, xs, 4.6, 1.6, 1.3, t["scale"], C_MAP, fs=6.5)
        arrow(ax, 18.1, 5.25, xs, 5.25)
        src_x = xs + 1.6
    else:
        src_x = 18.1
    box(ax, 20.6, 4.6, 1.6, 1.3, t["up384"], C_MAP, fs=6.5)
    arrow(ax, src_x, 5.25, 20.6, 5.25)
    box(ax, 22.55, 4.45, 1.9, 1.6, t["align"], C_LOSS, fs=6.5)
    arrow(ax, 22.2, 5.25, 22.55, 5.25)
    ax.text(23.5, 3.25, t["mask"], fontsize=6.5, ha="center", va="center")
    arrow(ax, 23.5, 3.6, 23.5, 4.45)

    # classifier
    if variant == "maal":
        cx4 = COLS[3]
        box(ax, 16.0, Y_ENC, 1.3, H, t["gap"], C_CLS, fs=7)
        arrow(ax, cx4 + W, Y_ENC + H / 2, 16.0, Y_ENC + H / 2)
        box(ax, 17.7, Y_ENC, 1.6, H, t["fc"], C_CLS, fs=6.5)
        arrow(ax, 17.3, Y_ENC + H / 2, 17.7, Y_ENC + H / 2)
        box(ax, 19.8, Y_ENC, 1.3, H, t["lcls"], C_LOSS, fs=7)
        arrow(ax, 19.3, Y_ENC + H / 2, 19.8, Y_ENC + H / 2)
    else:
        box(ax, 16.0, Y_ENC - 0.2, 2.4, 1.5, t["mean"], C_CLS, fs=6.5)
        arrow(ax, 16.85, 5.9, 16.85, Y_ENC - 0.2)
        box(ax, 19.8, Y_ENC, 1.3, H, t["lcls"], C_LOSS, fs=7)
        arrow(ax, 18.4, Y_ENC + H / 2, 19.8, Y_ENC + H / 2)
    box(ax, 18.4, 0.95, 6.0, 1.0, t["total"], "white", fs=7.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for lang, t in T.items():
        fig, axes = plt.subplots(2, 1, figsize=(17, 14))
        panel(axes[0], t, "maal"); panel(axes[1], t, "maalf")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(out / f"maal_architecture_detailed_{lang}.{ext}", dpi=170, bbox_inches="tight")
        plt.close(fig)
    print("written to", out)


if __name__ == "__main__":
    main()
