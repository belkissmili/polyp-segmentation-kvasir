"""Perte combinee : L = 0,5 * BCEWithLogits + 0,5 * Dice."""
import segmentation_models_pytorch as smp
import torch.nn as nn


class BCEDiceLoss(nn.Module):
    """BCE (precision pixel) + Dice (gere le desequilibre fond/polype)."""

    def __init__(self, bce_w: float = 0.5, dice_w: float = 0.5):
        super().__init__()
        self.bce, self.dice = nn.BCEWithLogitsLoss(), smp.losses.DiceLoss(mode="binary", from_logits=True)
        self.bce_w, self.dice_w = bce_w, dice_w

    def forward(self, logits, target):
        return self.bce_w * self.bce(logits, target) + self.dice_w * self.dice(logits, target)


def build_loss(name: str) -> nn.Module:
    if name == "bce_dice":
        return BCEDiceLoss()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    raise ValueError(name)
