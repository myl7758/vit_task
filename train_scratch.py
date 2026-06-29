from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torch import nn
from tqdm import tqdm

from vit_course.data import DataConfig, build_loaders
from vit_course.models.vit_scratch import ViTConfig, SimpleViT
from vit_course.utils import (
    AverageMeter, accuracy, append_csv, count_parameters, ensure_dir,
    get_device, save_checkpoint, save_json, set_seed,
)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, amp=False):
    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    pbar = tqdm(loader, desc=f"train {epoch}", leave=False)
    for images, targets in pbar:
        images, targets = images.to(device), targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=amp):
            logits = model(images)
            loss = criterion(logits, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        bs = images.size(0)
        loss_meter.update(loss.item(), bs)
        acc_meter.update(accuracy(logits.detach(), targets), bs)
        pbar.set_postfix(loss=f"{loss_meter.avg:.4f}", acc=f"{acc_meter.avg:.4f}")
    return loss_meter.avg, acc_meter.avg


@torch.no_grad()
def evaluate(model, loader, criterion, device, name="val"):
    model.eval()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    for images, targets in tqdm(loader, desc=name, leave=False):
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        bs = images.size(0)
        loss_meter.update(loss.item(), bs)
        acc_meter.update(accuracy(logits, targets), bs)
    return loss_meter.avg, acc_meter.avg


def run(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    set_seed(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))
    out_dir = ensure_dir(cfg.get("out_dir", "results/scratch"))
    log_path = out_dir / "metrics.csv"
    if log_path.exists():
        log_path.unlink()

    data_cfg = DataConfig(**cfg["data"])
    train_loader, val_loader, test_loader, in_chans, num_classes = build_loaders(data_cfg)

    model_cfg = dict(cfg["model"])
    model_cfg.update({"in_chans": in_chans, "num_classes": num_classes, "img_size": data_cfg.img_size})
    model = SimpleViT(ViTConfig(**model_cfg)).to(device)

    criterion = nn.CrossEntropyLoss()
    opt_name = cfg.get("optimizer", {}).get("name", "adamw").lower()
    lr = float(cfg.get("optimizer", {}).get("lr", 3e-4))
    weight_decay = float(cfg.get("optimizer", {}).get("weight_decay", 0.05))
    if opt_name == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    epochs = int(cfg.get("epochs", 50))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    amp = bool(cfg.get("amp", False)) and device.type == "cuda"
    best_val_acc = -1.0
    best_epoch = -1

    meta = {
        "config_path": config_path,
        "device": str(device),
        "num_parameters": count_parameters(model),
        "model": model_cfg,
        "data": cfg["data"],
    }
    save_json(meta, out_dir / "run_meta.json")

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, epoch, amp)
        val_loss, val_acc = evaluate(model, val_loader, criterion, device, name="val")
        scheduler.step()
        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
        }
        append_csv(log_path, row)
        print(f"epoch={epoch:03d} train_loss={train_loss:.4f} train_acc={train_acc:.4f} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            save_checkpoint(model, optimizer, epoch, row, out_dir / "best.pt")

    # load best checkpoint for final test
    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device, name="test")
    summary = {
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
    }
    save_json(summary, out_dir / "summary.json")
    print("summary:", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a from-scratch SimpleViT on MNIST/CIFAR.")
    parser.add_argument("--config", type=str, default="configs/scratch_cifar10.yaml")
    args = parser.parse_args()
    run(args.config)
