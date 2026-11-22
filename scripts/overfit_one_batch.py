"""Test de sante : surapprendre un seul batch, la loss doit tendre vers 0."""
import torch

from src.dataset import SegDataset, load_split
from src.losses import build_loss
from src.models import build_model
from src.transforms import get_eval_transform
from src.utils import get_device, seed_everything


def main(steps: int = 60):
    seed_everything(42)
    dev = get_device()
    ds = SegDataset(load_split("train").head(4), get_eval_transform(256))
    x = torch.stack([ds[i][0] for i in range(4)]).to(dev)
    y = torch.stack([ds[i][1] for i in range(4)]).to(dev)
    for name in ("unet_resnet34", "segformer_b0"):
        model = build_model(name).to(dev).train()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        loss_fn = build_loss("bce_dice")
        for s in range(steps):
            opt.zero_grad(); loss = loss_fn(model(x), y); loss.backward(); opt.step()
            if s % 10 == 0 or s == steps - 1:
                print(f"{name} step {s:02d} loss {loss.item():.4f}")


if __name__ == "__main__":
    main()
