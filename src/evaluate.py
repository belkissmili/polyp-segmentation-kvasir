"""Evaluation : python -m src.evaluate --config configs/<exp>.yaml --split test|val|cvc [--tta --min-area N]

Les predictions sont remises a la taille d'origine puis comparees au masque d'origine.
Ajoute une ligne a results/metrics.csv et ecrit le detail par image.
"""
import argparse

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .dataset import load_split, read_image, read_mask
from .metrics import binary_metrics
from .models import build_model
from .predict import predict_mask
from .utils import ROOT, load_config, seed_everything


def evaluate(cfg, split, tta=False, min_area=0, tag=""):
    seed_everything(42)
    device = torch.device(cfg["device"])
    dataset, part = ("cvc", "test") if split == "cvc" else ("kvasir", split)
    df = load_split(part, dataset)
    model = build_model(cfg["model"], pretrained=False).to(device)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / cfg["name"] / "best.pth", map_location=device))
    rows = []
    # echauffement GPU pour une mesure de temps fiable
    img0 = read_image(df.image_path[0]); predict_mask(model, img0, cfg["img_size"], device)
    for r in tqdm(df.itertuples(), total=len(df), leave=False):
        img, gt = read_image(r.image_path), read_mask(r.mask_path)
        pred, _, dt = predict_mask(model, img, cfg["img_size"], device, tta=tta, min_area=min_area)
        m = binary_metrics(pred, gt)
        m.update(name=r.name, gt_area_pct=100 * gt.mean(), time_ms=1000 * dt)
        rows.append(m)
    d = pd.DataFrame(rows)
    exp = cfg["name"] + tag
    out = ROOT / "results" / "per_image"; out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / f"{exp}_{split}.csv", index=False)
    summary = dict(experiment=exp, split=split, n=len(d), tta=tta, min_area=min_area,
                   dice_mean=d.dice.mean(), dice_std=d.dice.std(), iou_mean=d.iou.mean(), iou_std=d.iou.std(),
                   precision=d.precision.mean(), recall=d.recall.mean(), time_ms=d.time_ms.mean())
    mp = ROOT / "results" / "metrics.csv"
    new = pd.concat([pd.read_csv(mp), pd.DataFrame([summary])]) if mp.exists() else pd.DataFrame([summary])
    new.to_csv(mp, index=False)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary.items()})
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test", choices=["val", "test", "cvc"])
    ap.add_argument("--tta", action="store_true")
    ap.add_argument("--min-area", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    evaluate(load_config(a.config, inference=True), a.split, a.tta, a.min_area, a.tag)


if __name__ == "__main__":
    main()
