"""Segmente une video : sortie MP4 avec superposition et FPS."""
import argparse
import time

import cv2
import numpy as np
import torch

from src.models import build_model
from src.predict import predict_mask
from src.utils import ROOT, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=str(ROOT / "results" / "cvc_input.mp4"))
    ap.add_argument("--output", default=str(ROOT / "results" / "cvc_prediction.mp4"))
    ap.add_argument("--exp", default="e2_unet_aug")
    a = ap.parse_args()
    cfg = load_config(ROOT / "configs" / f"{a.exp}.yaml", inference=True); dev = torch.device(cfg["device"])
    model = build_model(cfg["model"], pretrained=False).to(dev)
    model.load_state_dict(torch.load(ROOT / "checkpoints" / a.exp / "best.pth", map_location=dev))
    cap = cv2.VideoCapture(a.input)
    fps_in = cap.get(cv2.CAP_PROP_FPS); w = int(cap.get(3)); h = int(cap.get(4))
    out = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    n, t_tot = 0, 0.0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter(); mask, _, _ = predict_mask(model, rgb, cfg["img_size"], dev); t_tot += time.perf_counter() - t0
        n += 1
        over = bgr.copy(); over[mask == 1] = (0.6 * over[mask == 1] + 0.4 * np.array([0, 0, 255])).astype(np.uint8)
        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(over, cnts, -1, (0, 255, 0), 2)
        cv2.putText(over, f"FPS: {n / t_tot:.1f}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        out.write(over)
    cap.release(); out.release()
    print(f"{n} images, {n / t_tot:.1f} FPS d'inference -> {a.output}")


if __name__ == "__main__":
    main()
