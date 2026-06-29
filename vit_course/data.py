from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


@dataclass
class DataConfig:
    dataset: str = "CIFAR10"
    data_dir: str = "./data"
    img_size: int = 32
    batch_size: int = 128
    num_workers: int = 4
    val_ratio: float = 0.1
    seed: int = 42
    download: bool = True
    augment: bool = True


def _stats(dataset: str):
    name = dataset.upper()
    if name == "MNIST":
        return (0.1307,), (0.3081,), 1, 10
    if name == "CIFAR10":
        return (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616), 3, 10
    if name == "CIFAR100":
        return (0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761), 3, 100
    raise ValueError(f"Unsupported dataset: {dataset}")


def build_transforms(dataset: str, img_size: int, train: bool, augment: bool = True):
    mean, std, _, _ = _stats(dataset)
    name = dataset.upper()
    ops = []

    if train and augment:
        if name.startswith("CIFAR"):
            # CIFAR images are 32x32. For ViT fine-tuning at 224x224, use RandomResizedCrop
            # instead of RandomCrop(224), otherwise crop size is larger than the input image.
            if img_size > 32:
                ops.extend([
                    transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
                    transforms.RandomHorizontalFlip(),
                ])
            else:
                ops.extend([
                    transforms.RandomCrop(img_size, padding=4),
                    transforms.RandomHorizontalFlip(),
                ])
        elif name == "MNIST":
            ops.extend([
                transforms.RandomRotation(10),
                transforms.RandomAffine(degrees=0, translate=(0.08, 0.08)),
            ])

    # Validation/test and non-augmented training: deterministic resize.
    default_size = 28 if name == "MNIST" else 32
    if img_size != default_size and not (train and augment and name.startswith("CIFAR") and img_size > 32):
        ops.append(transforms.Resize((img_size, img_size)))

    ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    return transforms.Compose(ops)


def build_datasets(cfg: DataConfig):
    dataset = cfg.dataset.upper()
    root = Path(cfg.data_dir)
    train_tf = build_transforms(dataset, cfg.img_size, True, cfg.augment)
    test_tf = build_transforms(dataset, cfg.img_size, False, False)
    if dataset == "MNIST":
        full_train = datasets.MNIST(root, train=True, transform=train_tf, download=cfg.download)
        test_set = datasets.MNIST(root, train=False, transform=test_tf, download=cfg.download)
    elif dataset == "CIFAR10":
        full_train = datasets.CIFAR10(root, train=True, transform=train_tf, download=cfg.download)
        test_set = datasets.CIFAR10(root, train=False, transform=test_tf, download=cfg.download)
    elif dataset == "CIFAR100":
        full_train = datasets.CIFAR100(root, train=True, transform=train_tf, download=cfg.download)
        test_set = datasets.CIFAR100(root, train=False, transform=test_tf, download=cfg.download)
    else:
        raise ValueError(f"Unsupported dataset: {cfg.dataset}")

    val_len = int(len(full_train) * cfg.val_ratio)
    train_len = len(full_train) - val_len
    train_set, val_set = random_split(
        full_train,
        [train_len, val_len],
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    return train_set, val_set, test_set


def build_loaders(cfg: DataConfig) -> Tuple[DataLoader, DataLoader, DataLoader, int, int]:
    train_set, val_set, test_set = build_datasets(cfg)
    mean, std, in_chans, num_classes = _stats(cfg.dataset)
    pin = torch.cuda.is_available()
    train_loader = DataLoader(
        train_set, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=pin,
    )
    val_loader = DataLoader(
        val_set, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin,
    )
    test_loader = DataLoader(
        test_set, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, pin_memory=pin,
    )
    return train_loader, val_loader, test_loader, in_chans, num_classes
