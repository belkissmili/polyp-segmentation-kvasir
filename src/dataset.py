"""Datasets Kvasir-SEG et CVC-ClinicDB (lecture OpenCV, masques binaires {0,1})."""
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .utils import CVC_DIR, KVASIR_DIR, SPLITS_DIR


def read_image(path) -> np.ndarray:
    """Lit une image en RGB (OpenCV lit en BGR, on convertit)."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def read_mask(path) -> np.ndarray:
    """Lit un masque en niveaux de gris, seuil 127 -> {0,1} (uint8).

    Seuil necessaire : les masques JPEG de Kvasir contiennent des valeurs
    intermediaires dues a la compression.
    """
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(path)
    return (m > 127).astype(np.uint8)


def kvasir_pairs() -> list[tuple[Path, Path]]:
    imgs = sorted((KVASIR_DIR / "images").glob("*.jpg"))
    return [(p, KVASIR_DIR / "masks" / p.name) for p in imgs]


def cvc_pairs() -> list[tuple[Path, Path]]:
    imgs = sorted((CVC_DIR / "Original").glob("*.png"), key=lambda p: int(p.stem))
    return [(p, CVC_DIR / "Ground Truth" / p.name) for p in imgs]


class SegDataset(Dataset):
    """Retourne image [3,H,W] float32 et masque [1,H,W] float32.

    `df` : DataFrame avec colonnes image_path, mask_path.
    """

    def __init__(self, df: pd.DataFrame, transform=None, return_meta: bool = False):
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, i: int):
        row = self.df.iloc[i]
        image = read_image(row.image_path)
        mask = read_mask(row.mask_path)
        if self.transform is not None:
            out = self.transform(image=image, mask=mask)
            image, mask = out["image"], out["mask"]
        mask = mask.float().unsqueeze(0) if torch.is_tensor(mask) else torch.from_numpy(mask).float().unsqueeze(0)
        if self.return_meta:
            return image, mask, row.image_path
        return image, mask


def load_split(name: str, dataset: str = "kvasir") -> pd.DataFrame:
    """Charge data/splits/<dataset>_<name>.csv avec chemins absolus."""
    df = pd.read_csv(SPLITS_DIR / f"{dataset}_{name}.csv")
    base = KVASIR_DIR if dataset == "kvasir" else CVC_DIR
    if dataset == "kvasir":
        df["image_path"] = df.name.map(lambda n: str(base / "images" / n))
        df["mask_path"] = df.name.map(lambda n: str(base / "masks" / n))
    else:
        df["image_path"] = df.name.map(lambda n: str(base / "Original" / n))
        df["mask_path"] = df.name.map(lambda n: str(base / "Ground Truth" / n))
    return df
