"""Exploration de Kvasir-SEG : exemples, resolutions, surface des polypes. Sorties dans results/."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.dataset import kvasir_pairs, read_image, read_mask
from src.utils import ROOT

FIG = ROOT / "results" / "figures"


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    pairs = kvasir_pairs()
    rows = []
    for ip, mp in pairs:
        m = read_mask(mp)
        h, w = m.shape
        rows.append(dict(name=ip.name, h=h, w=w, area_pct=100 * m.mean()))
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / "kvasir_stats.csv", index=False)

    stats = dict(n=len(df), h_min=int(df.h.min()), h_max=int(df.h.max()),
                 w_min=int(df.w.min()), w_max=int(df.w.max()),
                 area_mean=float(df.area_pct.mean()), area_median=float(df.area_pct.median()),
                 small_lt5_pct=float(100 * (df.area_pct < 5).mean()),
                 empty_masks=int((df.area_pct == 0).sum()))
    (ROOT / "results" / "kvasir_stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)

    # Grille de 8 exemples
    sel = np.random.RandomState(0).choice(len(pairs), 8, replace=False)
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for a, i in zip(ax.ravel(), sel):
        img, m = read_image(pairs[i][0]), read_mask(pairs[i][1])
        over = img.copy()
        over[m == 1] = (0.55 * over[m == 1] + 0.45 * np.array([255, 0, 0])).astype(np.uint8)
        a.imshow(over); a.set_title(pairs[i][0].name, fontsize=8); a.axis("off")
    fig.tight_layout(); fig.savefig(FIG / "exemples_kvasir.png", dpi=120); plt.close(fig)

    # Histogrammes
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].scatter(df.w, df.h, alpha=0.4); ax[0].set(xlabel="largeur (px)", ylabel="hauteur (px)", title="Resolutions des images")
    ax[1].hist(df.area_pct, bins=40); ax[1].axvline(5, color="r", ls="--", label="5 %")
    ax[1].set(xlabel="surface du polype (% de l'image)", ylabel="nb d'images", title="Surface des polypes"); ax[1].legend()
    fig.tight_layout(); fig.savefig(FIG / "histogrammes_kvasir.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
