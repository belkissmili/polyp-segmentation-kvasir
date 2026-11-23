"""Entrainement : python -m src.train --config configs/<exp>.yaml"""
import argparse
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import SegDataset, load_split
from .losses import build_loss
from .metrics import batch_dice_iou
from .models import build_model
from .transforms import get_eval_transform, get_train_transform
from .utils import ROOT, load_config, seed_everything


def run_epoch(model, loader, loss_fn, device, optimizer=None, scaler=None, amp=False):
    """Une epoque. Si optimizer est None -> validation (sans gradient)."""
    train = optimizer is not None
    model.train(train)
    tot_loss = tot_dice = tot_iou = n = 0
    for x, y in tqdm(loader, leave=False, disable=not train and False):
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast(device.type, enabled=amp):
            logits = model(x)
            loss = loss_fn(logits.float(), y)
        if train:
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer); scaler.update()
        d, i = batch_dice_iou(logits.float(), y)
        b = x.size(0)
        tot_loss += loss.item() * b; tot_dice += d * b; tot_iou += i * b; n += b
    return tot_loss / n, tot_dice / n, tot_iou / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()
    cfg = load_config(args.config)
    seed_everything(cfg.get("seed", 42))
    device = torch.device(cfg["device"])
    exp = cfg["name"]
    ckpt_dir = ROOT / "checkpoints" / exp; ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "logs").mkdir(parents=True, exist_ok=True)

    size = cfg["img_size"]
    (ckpt_dir / "meta.json").write_text(json.dumps({"model": cfg["model"], "img_size": size}), encoding="utf-8")
    tr = SegDataset(load_split("train"), get_train_transform(size, cfg["augment"]))
    va = SegDataset(load_split("val"), get_eval_transform(size))
    nw = cfg["num_workers"]
    tl = DataLoader(tr, cfg["batch_size"], shuffle=True, num_workers=nw, drop_last=True,
                    pin_memory=device.type == "cuda", persistent_workers=nw > 0)
    vl = DataLoader(va, cfg["batch_size"], shuffle=False, num_workers=nw)

    model = build_model(cfg["model"]).to(device)
    loss_fn = build_loss(cfg["loss"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-4), weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])
    amp = cfg["amp"] and device.type == "cuda"
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    log, best, bad, t_start = [], -1.0, 0, time.time()
    for ep in range(1, cfg["epochs"] + 1):
        t0 = time.time()
        trl, trd, _ = run_epoch(model, tl, loss_fn, device, opt, scaler, amp)
        vl_, vd, vi = run_epoch(model, vl, loss_fn, device, amp=amp)
        sched.step()
        dt = time.time() - t0
        log.append(dict(epoch=ep, train_loss=trl, train_dice=trd, val_loss=vl_, val_dice=vd, val_iou=vi,
                        lr=opt.param_groups[0]["lr"], seconds=dt))
        pd.DataFrame(log).to_csv(ROOT / "results" / "logs" / f"{exp}.csv", index=False)
        print(f"[{exp}] ep {ep:02d} loss {trl:.4f}/{vl_:.4f} dice val {vd:.4f} iou {vi:.4f} ({dt:.0f}s)", flush=True)
        if ep == 1:
            print(f"  -> duree totale estimee (max {cfg['epochs']} ep.) : {dt * cfg['epochs'] / 60:.0f} min", flush=True)
        torch.save(model.state_dict(), ckpt_dir / "last.pth")
        if vd > best:
            best, bad = vd, 0
            torch.save(model.state_dict(), ckpt_dir / "best.pth")
        else:
            bad += 1
            if bad >= cfg["patience"]:
                print(f"Early stopping (patience {cfg['patience']})."); break
    print(f"Meilleur Dice val : {best:.4f} | duree : {(time.time() - t_start) / 60:.1f} min")

    df = pd.DataFrame(log)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(df.epoch, df.train_loss, label="train"); ax[0].plot(df.epoch, df.val_loss, label="val"); ax[0].set(title="Loss", xlabel="epoque"); ax[0].legend()
    ax[1].plot(df.epoch, df.train_dice, label="train"); ax[1].plot(df.epoch, df.val_dice, label="val"); ax[1].set(title="Dice", xlabel="epoque"); ax[1].legend()
    fig.tight_layout(); fig.savefig(ROOT / "results" / "figures" / f"courbes_{exp}.png", dpi=110)


if __name__ == "__main__":
    main()
