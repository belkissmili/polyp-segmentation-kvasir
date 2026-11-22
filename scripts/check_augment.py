"""Verification visuelle : 8 exemples augmentes avec masque (couleurs, alignement)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.dataset import SegDataset, load_split
from src.transforms import MEAN, STD, get_train_transform
from src.utils import ROOT, seed_everything


def main():
    seed_everything(42)
    ds = SegDataset(load_split("train"), get_train_transform(352, augment=True))
    fig, ax = plt.subplots(2, 4, figsize=(16, 8))
    for a, i in zip(ax.ravel(), range(8)):
        x, y = ds[i]
        img = (x.permute(1, 2, 0).numpy() * np.array(STD) + np.array(MEAN)).clip(0, 1)
        a.imshow(img); a.contour(y[0].numpy(), levels=[0.5], colors="lime", linewidths=1.5)
        a.set_title(f"{tuple(x.shape)} / {tuple(y.shape)}", fontsize=8); a.axis("off")
        assert x.shape == (3, 352, 352) and y.shape == (1, 352, 352)
        assert set(y.unique().tolist()) <= {0.0, 1.0}
    fig.tight_layout(); fig.savefig(ROOT / "results" / "figures" / "augmentations_check.png", dpi=110)
    print("OK : formes et valeurs de masque correctes")


if __name__ == "__main__":
    main()
