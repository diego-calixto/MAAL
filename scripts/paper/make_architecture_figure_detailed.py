#!/usr/bin/env python3
"""
scripts/paper/make_architecture_figure_detailed.py  (new file, H-010; redrawn at printed size in H-027)
====================================================================
Detailed data-path diagram of MAAL (src/models/maal.py), MAAL-S (src/models/maal_scaled.py) and MAAL-F
(src/models/maal_faithful.py), with tensor shapes for H = W = 384 (IMAGE_SIZE in src/utils/common.py) and parameter
counts measured on the implementation. Every box corresponds to a module or tensor of the code:

  CrackDataset           : 224x224 patch -> cv2.resize to 384x384, ImageNet normalisation; mask resized (nearest)
  SharedEncoder          : stem (conv1,bn1,relu,maxpool) 64x96x96 -> layer1 F1 256x96x96 -> layer2 F2 512x48x48
                           -> layer3 F3 1024x24x24 -> layer4 F4 2048x12x12            (23,508,032 parameters)
  saliency_heads[l]      : Conv2d(C_l, 1, 1, bias=False) -> F.interpolate to 96x96 (bilinear, align_corners) -> A_l
  fusion_conv            : Conv2d(4, 1, 1, bias=False) -> S (1x96x96)                    (4 parameters)
  MAAL  classifier       : fc(GAP(F4)) -> logits (2)                                      (4,098 parameters)
  MAAL-S                 : MAAL with the aligned map s*S, s = exp(rho)                    (+1 parameter: rho)
  MAAL-F decision        : z_1 = mean(S) + b ; z = (0, z_1) ; aligned map s*S, s = exp(rho) (2 parameters: b, rho)
  MultiTaskLoss          : S (or s*S) upsampled to 384x384 (bilinear), BCE + (1 - Dice) on positive patches only
  SegmentationDecoder    : up4([F4, F3->12x12]) 1024x24x24 ; up3([d4, F2->24x24]) 512x48x48 ;
                           up2([d3, F1->48x48]) 256x96x96 ; head conv3x3->64, ReLU, Dropout2d, x4 up, conv1x1 -> 1x384x384
                           (37,311,873 parameters). The encoder stage is resized DOWN to the decoder resolution.
Totals: MAAL 60,827,847 ; MAAL-S 60,827,848 ; MAAL-F 60,823,751.

The figure is drawn at its printed size (6.75 in, \\textwidth of the ICML template): the font sizes are the printed
sizes (at least 7 pt), and every box label is checked to fit inside its box.

Usage: python scripts/paper/make_architecture_figure_detailed.py --out-dir <dir>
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

C_IN, C_ENC, C_MAP, C_CLS, C_SEG, C_LOSS = "#ffffff", "#dbe7f3", "#fde9c9", "#d9eed9", "#e8e1f1", "#f6d5d5"
FS = 7            # printed size in pt; no text is smaller

T = {
    "en": dict(
        title_a="(a) MAAL: the aligned map $S$ is an auxiliary output; the classifier reads GAP($F_4$)  [60,827,847 p.]",
        note_s="MAAL-S: $s\\cdot S$, $s=e^{\\rho}$, is aligned here (+1 p., $\\rho$)",
        title_b="(b) MAAL-F: the fused map $S$ is the decision, $z_1=\\overline{S}+b$  [60,823,751 p.]",
        inp="$x$\n3×384×384", stem="stem\n64×96×96",
        F=["$F_1$\n256×96×96", "$F_2$\n512×48×48", "$F_3$\n1024×24×24", "$F_4$\n2048×12×12"],
        enc="shared ResNet-50 encoder (ImageNet init.), 23,508,032 p.",
        head=["1×1 conv\n(256 p.)", "1×1 conv\n(512 p.)", "1×1 conv\n(1,024 p.)", "1×1 conv\n(2,048 p.)"],
        up=["$A_1$\n(96×96)", "↑ $A_2$\n96×96", "↑ $A_3$\n96×96", "↑ $A_4$\n96×96"],
        fuse="1×1 fusion\n$S=\\Sigma_l\\, v_l A_l$\n96×96 (4 p.)",
        gap="GAP", fc="FC\n(4,098 p.)", lcls="$\\mathcal{L}_{cls}$",
        mean="$z_1=\\overline{S}+b$\n$z_0=0$  ($b$: 1 p.)",
        scale="$s\\cdot S$\n$s=e^{\\rho}$", up384="↑ 384²",
        align="$\\mathcal{L}_{align}$: BCE\n+ (1−Dice), pos.", mask="mask $M$",
        dec=["head\n→ $\\hat Y$ 384²", "up2 [$d_3\\oplus F_1$]\n256×96²", "up3 [$d_4\\oplus F_2$]\n512×48²", "up4 [$F_4\\oplus F_3$]\n1024×24²"],
        decname="segmentation decoder $\\mathcal{D}$ (same in every model), 37,311,873 p.",
        lseg="$\\mathcal{L}_{seg}$",
        total="$\\mathcal{L}=\\mathcal{L}_{cls}+\\mathcal{L}_{seg}+0.05\\,\\mathcal{L}_{align}$",
    ),
    "pt": dict(
        title_a="(a) MAAL: o mapa alinhado $S$ é uma saída auxiliar; o classificador lê GAP($F_4$)  [60.827.847 p.]",
        note_s="MAAL-S: $s\\cdot S$, $s=e^{\\rho}$, é alinhado aqui (+1 p., $\\rho$)",
        title_b="(b) MAAL-F: o mapa fundido $S$ é a decisão, $z_1=\\overline{S}+b$  [60.823.751 p.]",
        inp="$x$\n3×384×384", stem="stem\n64×96×96",
        F=["$F_1$\n256×96×96", "$F_2$\n512×48×48", "$F_3$\n1024×24×24", "$F_4$\n2048×12×12"],
        enc="encoder ResNet-50 compartilhado (inic. ImageNet), 23.508.032 p.",
        head=["conv 1×1\n(256 p.)", "conv 1×1\n(512 p.)", "conv 1×1\n(1.024 p.)", "conv 1×1\n(2.048 p.)"],
        up=["$A_1$\n(96×96)", "↑ $A_2$\n96×96", "↑ $A_3$\n96×96", "↑ $A_4$\n96×96"],
        fuse="fusão 1×1\n$S=\\Sigma_l\\, v_l A_l$\n96×96 (4 p.)",
        gap="GAP", fc="FC\n(4.098 p.)", lcls="$\\mathcal{L}_{cls}$",
        mean="$z_1=\\overline{S}+b$\n$z_0=0$  ($b$: 1 p.)",
        scale="$s\\cdot S$\n$s=e^{\\rho}$", up384="↑ 384²",
        align="$\\mathcal{L}_{align}$: BCE\n+ (1−Dice), pos.", mask="máscara $M$",
        dec=["cabeça\n→ $\\hat Y$ 384²", "up2 [$d_3\\oplus F_1$]\n256×96²", "up3 [$d_4\\oplus F_2$]\n512×48²", "up4 [$F_4\\oplus F_3$]\n1024×24²"],
        decname="decodificador de segmentação $\\mathcal{D}$ (igual em todos os modelos), 37.311.873 p.",
        lseg="$\\mathcal{L}_{seg}$",
        total="$\\mathcal{L}=\\mathcal{L}_{cls}+\\mathcal{L}_{seg}+0{,}05\\,\\mathcal{L}_{align}$",
    ),
}
BOXES = []


def box(ax, x, y, w, h, text, color, ls="-"):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                       fc=color, ec="#333333", lw=0.7, linestyle=ls)
    ax.add_patch(p)
    t = ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=FS, linespacing=1.15)
    BOXES.append((p, t))


def arrow(ax, x0, y0, x1, y1, ls="-", color="#333333"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", lw=0.7, color=color, linestyle=ls, shrinkA=0, shrinkB=0,
                                mutation_scale=7))


def line(ax, xs, ys, color="#333333"):
    ax.plot(xs, ys, color=color, lw=0.7)


def check_fit(fig):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    bad = []
    for p, t in BOXES:
        bt, bp = t.get_window_extent(r), p.get_window_extent(r)
        if bt.x0 < bp.x0 or bt.x1 > bp.x1 or bt.y0 < bp.y0 or bt.y1 > bp.y1:
            bad.append(t.get_text().replace("\n", " | "))
    return bad


# layout (data units; the panel is 26 units wide = 6.75 in)
COLS = [4.4, 7.6, 10.8, 14.0]          # x of F1..F4
W, H = 2.9, 1.5                         # stage box
Y_ENC, Y_HEAD, Y_UP, Y_BUS, Y_DEC = 9.2, 6.9, 4.9, 4.3, 1.2


def panel(ax, t, variant):
    ax.set_xlim(-0.1, 26); ax.set_ylim(0, 12.4); ax.axis("off")
    ax.text(0.0, 12.2, t["title_a"] if variant == "maal" else t["title_b"], fontsize=FS + 1, fontweight="bold", va="top")
    # input, stem and the four stages
    box(ax, 0.0, Y_ENC, 1.9, H, t["inp"], C_IN)
    box(ax, 2.2, Y_ENC, 1.9, H, t["stem"], C_ENC)
    arrow(ax, 1.9, Y_ENC + H / 2, 2.2, Y_ENC + H / 2)
    arrow(ax, 4.1, Y_ENC + H / 2, COLS[0], Y_ENC + H / 2)
    ax.text(COLS[0], Y_ENC + H + 0.25, t["enc"], fontsize=FS, style="italic", color="#335")
    hw = 2.0                                       # saliency boxes: left part of each column
    for l, cx in enumerate(COLS):
        box(ax, cx, Y_ENC, W, H, t["F"][l], C_ENC)
        if l < 3:
            arrow(ax, cx + W, Y_ENC + H / 2, COLS[l + 1], Y_ENC + H / 2)
        box(ax, cx, Y_HEAD, hw, 1.4, t["head"][l], C_MAP)
        arrow(ax, cx + hw / 2, Y_ENC, cx + hw / 2, Y_HEAD + 1.4)
        box(ax, cx, Y_UP, hw, 1.4, t["up"][l], C_MAP)
        arrow(ax, cx + hw / 2, Y_HEAD, cx + hw / 2, Y_UP + 1.4)
        line(ax, [cx + hw / 2, cx + hw / 2], [Y_UP, Y_BUS])
        # decoder feed (right part of the column): F_l goes down to its decoder block
        fx = cx + 2.55
        tgt = COLS[min(l + 1, 3)] + (0.4 if l < 3 else 2.4)
        line(ax, [fx, fx], [Y_ENC, 3.0], color="#888888")
        arrow(ax, fx, 3.0, tgt, Y_DEC + 1.5, color="#888888")
    line(ax, [COLS[0] + hw / 2, 17.6], [Y_BUS, Y_BUS])
    arrow(ax, 17.6, Y_BUS, 17.6, 4.7)
    box(ax, 17.1, 4.7, 2.8, 2.0, t["fuse"], C_MAP)

    # decoder row (right to left: up4 -> up3 -> up2 -> head)
    for l, cx in enumerate(COLS):
        box(ax, cx - 0.2, Y_DEC, 3.1, 1.5, t["dec"][l], C_SEG)
        if l > 0:
            arrow(ax, cx - 0.2, Y_DEC + 0.75, COLS[l - 1] + 2.9, Y_DEC + 0.75)
    ax.text(COLS[0] - 0.2, Y_DEC - 0.55, t["decname"], fontsize=FS, style="italic", color="#435")
    box(ax, 2.2, Y_DEC + 0.2, 1.6, 1.1, t["lseg"], C_LOSS)
    arrow(ax, COLS[0] - 0.2, Y_DEC + 0.75, 3.8, Y_DEC + 0.75)

    # alignment branch: (s*S) -> upsample -> L_align <- mask
    if variant == "maalf":
        box(ax, 20.3, 4.9, 1.6, 1.6, t["scale"], C_MAP)
        arrow(ax, 19.9, 5.7, 20.3, 5.7)
        src = 21.9
    else:
        src = 19.9
    box(ax, 22.3, 5.05, 1.5, 1.3, t["up384"], C_MAP)
    arrow(ax, src, 5.7, 22.3, 5.7)
    box(ax, 21.4, 2.3, 4.5, 1.6, t["align"], C_LOSS)
    arrow(ax, 23.05, 5.05, 23.05, 3.9)
    ax.text(25.9, 4.6, t["mask"], fontsize=FS, ha="right", va="center")
    arrow(ax, 25.4, 4.3, 25.4, 3.9)
    if variant == "maal":
        ax.text(17.1, 7.45, t["note_s"], fontsize=FS, ha="left", va="center", style="italic", color="#555555",
                wrap=False)

    # classifier
    if variant == "maal":
        cx4 = COLS[3]
        box(ax, 17.5, Y_ENC, 1.6, H, t["gap"], C_CLS)
        arrow(ax, cx4 + W, Y_ENC + H / 2, 17.5, Y_ENC + H / 2)
        box(ax, 19.5, Y_ENC, 2.4, H, t["fc"], C_CLS)
        arrow(ax, 19.1, Y_ENC + H / 2, 19.5, Y_ENC + H / 2)
        box(ax, 22.3, Y_ENC + 0.15, 1.5, 1.2, t["lcls"], C_LOSS)
        arrow(ax, 21.9, Y_ENC + H / 2, 22.3, Y_ENC + H / 2)
    else:
        box(ax, 17.3, Y_ENC - 0.1, 4.0, 1.7, t["mean"], C_CLS)
        arrow(ax, 18.5, 6.7, 18.5, Y_ENC - 0.1)
        box(ax, 22.3, Y_ENC + 0.15, 1.5, 1.2, t["lcls"], C_LOSS)
        arrow(ax, 21.3, Y_ENC + H / 2, 22.3, Y_ENC + H / 2)
    ax.text(25.9, 0.6, t["total"], fontsize=FS, ha="right", va="center")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    ok = True
    for lang, t in T.items():
        BOXES.clear()
        fig, axes = plt.subplots(2, 1, figsize=(6.75, 6.6))
        fig.subplots_adjust(left=0.005, right=0.995, bottom=0.005, top=0.995, hspace=0.06)
        panel(axes[0], t, "maal"); panel(axes[1], t, "maalf")
        bad = check_fit(fig)
        for b in bad:
            print(f"[{lang}] label does not fit its box: {b}", file=sys.stderr)
        ok &= not bad
        for ext in ("pdf", "png"):
            fig.savefig(out / f"maal_architecture_detailed_{lang}.{ext}", dpi=300)
        plt.close(fig)
    print("written to", out)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
