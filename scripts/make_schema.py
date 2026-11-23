"""Dessine le schema d'architecture (U-Net ResNet34 et SegFormer B0) -> docs/architecture_schema.png.

Les dimensions sont celles mesurees par scripts/print_shapes.py (entree 352x352).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from src.utils import ROOT


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec="#333", lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8)


def arrow(ax, p, q, style="-|>", ls="-", color="#333", rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=10, ls=ls, color=color,
                                 connectionstyle=f"arc3,rad={rad}", lw=1.1))


def draw_unet(ax):
    ax.set_title("U-Net + encodeur ResNet34 (CNN)", fontsize=11, weight="bold")
    enc = [("Entree\n3x352x352", "#dfe9f5"), ("Etage 1\n64x176x176", "#bcd4ee"), ("Etage 2\n64x88x88", "#bcd4ee"),
           ("Etage 3\n128x44x44", "#bcd4ee"), ("Etage 4\n256x22x22", "#bcd4ee"), ("Goulot\n512x11x11", "#8fb8e6")]
    dec = [("Bloc 1\n256x22x22", "#f5dcc2"), ("Bloc 2\n128x44x44", "#f5dcc2"), ("Bloc 3\n64x88x88", "#f5dcc2"),
           ("Bloc 4\n32x176x176", "#f5dcc2"), ("Bloc 5\n16x352x352", "#f5dcc2")]
    for i, (t, c) in enumerate(enc):
        box(ax, 0.2, 9.2 - 1.55 * i, 2.6, 1.0, t, c)
        if i:
            arrow(ax, (1.5, 9.2 - 1.55 * (i - 1)), (1.5, 9.2 - 1.55 * i + 1.0))
    for i, (t, c) in enumerate(dec):
        y = 1.45 + 1.55 * i
        box(ax, 5.6, y, 2.6, 1.0, t, c)
        if i:
            arrow(ax, (6.9, y - 0.55), (6.9, y))
    # skip connections (etages 4,3,2,1 -> blocs 1..4) et goulot -> bloc 1
    arrow(ax, (2.8, 1.7), (5.6, 1.95), rad=0.0)
    for k, (ey, dy) in enumerate([(9.2 - 1.55 * 4 + 0.5, 1.95), (9.2 - 1.55 * 3 + 0.5, 3.5), (9.2 - 1.55 * 2 + 0.5, 5.05), (9.2 - 1.55 + 0.5, 6.6)]):
        arrow(ax, (2.8, ey), (5.6, dy), ls="--", color="#2a7")
    box(ax, 5.6, 9.2, 2.6, 1.0, "Tete 1x1\n1x352x352 (logits)", "#c9e8c9")
    arrow(ax, (6.9, 8.65), (6.9, 9.2))
    ax.text(4.2, 0.5, "traits verts : connexions de saut (concatenation)", fontsize=7, color="#2a7", ha="center")
    ax.set(xlim=(0, 8.6), ylim=(0, 10.6)); ax.axis("off")


def draw_segformer(ax):
    ax.set_title("SegFormer MiT-B0 (Transformer)", fontsize=11, weight="bold")
    items = [("Entree\n3x352x352", "#dfe9f5"), ("Etage 2 (patchs 1/4)\n32x88x88", "#bcd4ee"),
             ("Etage 3 (1/8)\n64x44x44", "#bcd4ee"), ("Etage 4 (1/16)\n160x22x22", "#bcd4ee"),
             ("Etage 5 (1/32)\n256x11x11", "#8fb8e6"), ("Decodeur MLP : projection + fusion\n256x88x88", "#f5dcc2"),
             ("Tete + surechantillonnage x4\n1x352x352 (logits)", "#c9e8c9")]
    for i, (t, c) in enumerate(items):
        y = 9.2 - 1.45 * i
        box(ax, 1.0, y, 5.6, 1.0, t, c)
        if i:
            arrow(ax, (3.8, y + 1.45), (3.8, y + 1.0))
    ax.text(3.8, 0.1, "attention auto-reduite (efficient self-attention) dans chaque etage", fontsize=7, ha="center")
    ax.set(xlim=(0, 7.6), ylim=(-0.4, 10.6)); ax.axis("off")


def main():
    fig, axes = plt.subplots(1, 2, figsize=(14, 8.5))
    draw_unet(axes[0]); draw_segformer(axes[1])
    fig.suptitle("Perte : L = 0,5 x BCEWithLogits + 0,5 x Dice   |   entree RGB normalisee ImageNet -> logits -> sigmoide -> seuil 0,5 -> masque",
                 fontsize=9, y=0.02)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(ROOT / "docs" / "architecture_schema.png", dpi=130); plt.close(fig)
    print("docs/architecture_schema.png")


if __name__ == "__main__":
    main()
