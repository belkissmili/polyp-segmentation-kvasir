"""Metriques par image : Dice, IoU, precision, rappel (masques binaires)."""
import numpy as np
import torch

EPS = 1e-7


def binary_metrics(pred: np.ndarray, gt: np.ndarray) -> dict:
    """pred, gt : tableaux {0,1} de meme forme. Retourne dice, iou, precision, recall."""
    pred, gt = pred.astype(bool), gt.astype(bool)
    tp = (pred & gt).sum(); fp = (pred & ~gt).sum(); fn = (~pred & gt).sum()
    return dict(dice=(2 * tp + EPS) / (2 * tp + fp + fn + EPS),
                iou=(tp + EPS) / (tp + fp + fn + EPS),
                precision=(tp + EPS) / (tp + fp + EPS),
                recall=(tp + EPS) / (tp + fn + EPS))


@torch.no_grad()
def batch_dice_iou(logits: torch.Tensor, target: torch.Tensor, thr: float = 0.5):
    """Dice et IoU moyens d'un batch (utilise pendant l'entrainement/validation)."""
    p = (torch.sigmoid(logits) > thr).float()
    inter = (p * target).sum((1, 2, 3)); ps = p.sum((1, 2, 3)); ts = target.sum((1, 2, 3))
    dice = (2 * inter + EPS) / (ps + ts + EPS)
    iou = (inter + EPS) / (ps + ts - inter + EPS)
    return dice.mean().item(), iou.mean().item()
