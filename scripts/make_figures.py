"""Figures d'analyse a partir de results/metrics.csv et results/per_image/*.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.dataset import load_split, read_image, read_mask
from src.models import build_model
from src.predict import predict_mask
from src.utils import ROOT, load_config

FIG = ROOT / "results" / "figures"
EXPS = {"e1_unet_noaug": "E1 U-Net sans aug.", "e2_unet_aug": "E2 U-Net + aug.",
        "e3_unet_bce": "E3 U-Net BCE", "e4_segformer_aug": "E4 SegFormer"}


def barres(m):
    t = m[(m.split == "test") & m.experiment.isin(EXPS)]
    fig, ax = plt.subplots(figsize=(8, 4))
    x = np.arange(len(t)); w = 0.38
    ax.bar(x - w / 2, t.dice_mean, w, yerr=t.dice_std / np.sqrt(t.n), label="Dice")
    ax.bar(x + w / 2, t.iou_mean, w, yerr=t.iou_std / np.sqrt(t.n), label="IoU")
    ax.set_xticks(x, [EXPS[e] for e in t.experiment], rotation=15); ax.set_ylim(0.6, 1)
    ax.axhline(0.85, ls="--", c="gray", lw=.8); ax.set_title("Kvasir-SEG test (barres d'erreur = ecart-type / sqrt(n))"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "comparaison_modeles.png", dpi=120); plt.close(fig)


def predire(exp):
    cfg = load_config(ROOT / "configs" / f"{exp}.yaml", inference=True); dev = torch.device(cfg["device"])
    model = build_model(cfg["model"], pretrained=False).to(dev)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / exp / "best.pth", map_location=dev))
    return model, cfg["img_size"], dev


def grille(exp="e2_unet_aug"):
    pi = pd.read_csv(ROOT / "results" / "per_image" / f"{exp}_test.csv").sort_values("dice")
    model, size, dev = predire(exp)
    df = load_split("test").set_index("name")
    sel = list(pi.name.iloc[-4:][::-1]) + list(pi.name.iloc[:4])
    labels = ["meilleur"] * 4 + ["pire"] * 4
    fig, ax = plt.subplots(8, 4, figsize=(12, 24))
    for r, (n, lab) in enumerate(zip(sel, labels)):
        img, gt = read_image(df.loc[n, "image_path"]), read_mask(df.loc[n, "mask_path"])
        pred, _, _ = predict_mask(model, img, size, dev)
        over = img.copy(); over[pred == 1] = (0.55 * over[pred == 1] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
        err = np.zeros((*gt.shape, 3), np.uint8)
        err[(pred == 1) & (gt == 1)] = (0, 200, 0); err[(pred == 1) & (gt == 0)] = (220, 0, 0); err[(pred == 0) & (gt == 1)] = (0, 0, 255)
        d = pi.set_index("name").loc[n, "dice"]
        for c, (im, t) in enumerate([(img, f"{lab} - image"), (gt, "verite terrain"), (over, f"prediction (Dice {d:.2f})"), (err, "erreurs: VP vert, FP rouge, FN bleu")]):
            ax[r, c].imshow(im, cmap="gray"); ax[r, c].set_title(t, fontsize=8); ax[r, c].axis("off")
    fig.tight_layout(); fig.savefig(FIG / "meilleurs_pires_cas.png", dpi=80); plt.close(fig)


def dice_vs_taille():
    fig, ax = plt.subplots(figsize=(7, 4))
    for exp in ("e2_unet_aug", "e4_segformer_aug"):
        d = pd.read_csv(ROOT / "results" / "per_image" / f"{exp}_test.csv")
        ax.scatter(d.gt_area_pct, d.dice, s=14, alpha=.6, label=EXPS[exp])
    ax.axvline(5, ls="--", c="gray"); ax.set(xscale="log", xlabel="surface du polype (% image, echelle log)", ylabel="Dice", title="Dice selon la taille du polype (test)"); ax.legend()
    fig.tight_layout(); fig.savefig(FIG / "dice_vs_taille.png", dpi=120); plt.close(fig)
    for exp in ("e2_unet_aug", "e4_segformer_aug"):
        d = pd.read_csv(ROOT / "results" / "per_image" / f"{exp}_test.csv")
        small, big = d[d.gt_area_pct < 5].dice, d[d.gt_area_pct >= 5].dice
        print(f"{exp}: petits (<5%) n={len(small)} Dice={small.mean():.3f} | grands n={len(big)} Dice={big.mean():.3f}")


if __name__ == "__main__":
    m = pd.read_csv(ROOT / "results" / "metrics.csv")
    barres(m); dice_vs_taille(); grille()
    print(m[["experiment", "split", "n", "tta", "min_area", "dice_mean", "dice_std", "iou_mean", "precision", "recall", "time_ms"]].round(4).to_string())
