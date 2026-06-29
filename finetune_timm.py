from __future__ import annotations

import argparse
from pathlib import Path

import torch
import yaml
from torch import nn
from tqdm import tqdm

try:
    import timm
except ImportError as e:
    raise SystemExit("Please install timm first: pip install timm") from e

from vit_course.data import DataConfig, build_loaders
from vit_course.utils import (
    AverageMeter, accuracy, append_csv, count_parameters, ensure_dir,
    get_device, save_checkpoint, save_json, set_seed,
)


def train_one_epoch(model, loader, criterion, optimizer, device, epoch, amp=False):
    model.train()
    loss_meter, acc_meter = AverageMeter(), AverageMeter()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)

    for images, targets in tqdm(loader, desc=f"finetune train {epoch}", leave=False):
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


def _load_local_checkpoint(model: nn.Module, checkpoint_path: str):
    checkpoint_path = str(checkpoint_path)
    path = Path(checkpoint_path)

    if not path.exists():
        raise FileNotFoundError(f"Local checkpoint not found: {checkpoint_path}")

    print(f"Loading local checkpoint: {checkpoint_path}")

    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as e:
            raise SystemExit("Please install safetensors: pip install safetensors") from e
        state_dict = load_file(checkpoint_path, device="cpu")
    else:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(ckpt, dict):
            state_dict = ckpt.get("state_dict", ckpt.get("model", ckpt))
        else:
            state_dict = ckpt

    # Remove common prefixes.
    cleaned = {}
    for k, v in state_dict.items():
        if k.startswith("module."):
            k = k[len("module."):]
        if k.startswith("model."):
            k = k[len("model."):]
        cleaned[k] = v
    state_dict = cleaned

    model_state = model.state_dict()
    filtered = {}

    skipped = []
    for k, v in state_dict.items():
        if k not in model_state:
            skipped.append(k)
            continue
        if tuple(v.shape) != tuple(model_state[k].shape):
            skipped.append(k)
            continue
        filtered[k] = v

    missing, unexpected = model.load_state_dict(filtered, strict=False)

    print(f"Loaded tensors: {len(filtered)}")
    print(f"Skipped tensors because of missing name or shape mismatch: {len(skipped)}")
    if missing:
        print(f"Missing tensors in checkpoint: {len(missing)}")
    if unexpected:
        print(f"Unexpected tensors: {len(unexpected)}")

    return model


def build_timm_model(
    model_name: str,
    num_classes: int,
    pretrained: bool,
    img_size: int,
    checkpoint_path: str | None = None,
):
    # Offline path: create model without network access, then manually load local weights.
    # Classifier head is intentionally skipped when its shape does not match CIFAR classes.
    try:
        model = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
            img_size=img_size,
        )
    except TypeError:
        model = timm.create_model(
            model_name,
            pretrained=False,
            num_classes=num_classes,
        )

    if checkpoint_path:
        model = _load_local_checkpoint(model, checkpoint_path)
    elif pretrained:
        # Online path. This may fail if Hugging Face is unreachable.
        try:
            model = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=num_classes,
                img_size=img_size,
            )
        except TypeError:
            model = timm.create_model(
                model_name,
                pretrained=True,
                num_classes=num_classes,
            )

    return model


def run_one(
    cfg: dict,
    model_name: str,
    pretrained: bool,
    out_dir: Path,
    checkpoint_path: str | None = None,
):
    data_cfg = DataConfig(**cfg["data"])
    train_loader, val_loader, test_loader, in_chans, num_classes = build_loaders(data_cfg)

    if in_chans != 3:
        raise ValueError(
            "timm pretrained ViT fine-tuning in this project expects RGB datasets, e.g., CIFAR10/CIFAR100."
        )

    device = get_device(cfg.get("device", "auto"))

    model = build_timm_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=pretrained,
        img_size=data_cfg.img_size,
        checkpoint_path=checkpoint_path,
    ).to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg.get("label_smoothing", 0.0)))

    lr = float(cfg.get("optimizer", {}).get("lr", 5e-5))
    wd = float(cfg.get("optimizer", {}).get("weight_decay", 0.05))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)

    epochs = int(cfg.get("epochs", 10))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    amp = bool(cfg.get("amp", False)) and device.type == "cuda"

    ensure_dir(out_dir)
    log_path = out_dir / "metrics.csv"
    if log_path.exists():
        log_path.unlink()

    save_json(
        {
            "model_name": model_name,
            "pretrained": pretrained,
            "checkpoint_path": checkpoint_path,
            "num_parameters": count_parameters(model),
            "data": cfg["data"],
            "device": str(device),
        },
        out_dir / "run_meta.json",
    )

    best_val_acc = -1.0
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch, amp
        )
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

        print(
            f"[{model_name} pretrained={pretrained} checkpoint={checkpoint_path}] "
            f"epoch={epoch:03d} train_acc={train_acc:.4f} val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            save_checkpoint(model, optimizer, epoch, row, out_dir / "best.pt")

    ckpt = torch.load(out_dir / "best.pt", map_location=device)
    model.load_state_dict(ckpt["model"])

    test_loss, test_acc = evaluate(model, test_loader, criterion, device, name="test")

    summary = {
        "model_name": model_name,
        "pretrained": pretrained,
        "checkpoint_path": checkpoint_path,
        "best_epoch": best_epoch,
        "best_val_acc": best_val_acc,
        "test_loss": test_loss,
        "test_acc": test_acc,
    }

    save_json(summary, out_dir / "summary.json")
    return summary


def run(config_path: str):
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    set_seed(cfg.get("seed", 42))

    base_dir = ensure_dir(cfg.get("out_dir", "results/finetune_timm"))
    all_summaries = []

    for item in cfg["experiments"]:
        model_name = item["model_name"]
        pretrained = bool(item.get("pretrained", True))
        checkpoint_path = item.get("checkpoint_path")

        tag = "local_pretrained" if checkpoint_path else ("pretrained" if pretrained else "scratch")
        safe_name = model_name.replace("/", "_").replace(".", "_") + "_" + tag

        summary = run_one(
            cfg=cfg,
            model_name=model_name,
            pretrained=pretrained,
            out_dir=base_dir / safe_name,
            checkpoint_path=checkpoint_path,
        )
        all_summaries.append(summary)

    save_json({"experiments": all_summaries}, base_dir / "comparison_summary.json")
    print("comparison_summary:", all_summaries)

    return all_summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune timm pretrained ViT models.")
    parser.add_argument("--config", type=str, default="configs/finetune_cifar10.yaml")
    args = parser.parse_args()
    run(args.config)
