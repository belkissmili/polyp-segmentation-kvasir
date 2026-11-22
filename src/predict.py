"""Inference : image RGB de taille quelconque -> masque binaire a la taille d'origine."""
import time

import cv2
import numpy as np
import torch

from .transforms import get_eval_transform


@torch.no_grad()
def predict_mask(model, image_rgb: np.ndarray, size: int, device, thr: float = 0.5,
                 tta: bool = False, min_area: int = 0):
    """Retourne (masque {0,1} uint8 a la taille d'origine, probabilites float, temps en s).

    tta : moyenne sur 3 variantes (original, flip horizontal, flip vertical).
    min_area : supprime les composantes connexes plus petites (en pixels, taille d'origine).
    """
    h, w = image_rgb.shape[:2]
    x = get_eval_transform(size)(image=image_rgb, mask=np.zeros((h, w), np.uint8))["image"].unsqueeze(0).to(device)
    t0 = time.perf_counter()
    model.eval()
    probs = torch.sigmoid(model(x))
    if tta:
        probs = probs + torch.sigmoid(model(x.flip(-1))).flip(-1) + torch.sigmoid(model(x.flip(-2))).flip(-2)
        probs = probs / 3
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    p = probs[0, 0].float().cpu().numpy()
    p = cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)  # retour a la taille d'origine
    mask = (p > thr).astype(np.uint8)
    if min_area > 0:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        for k in range(1, n):
            if stats[k, cv2.CC_STAT_AREA] < min_area:
                mask[lab == k] = 0
    return mask, p, dt
