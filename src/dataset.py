"""
dataset.py
==========
Data loading utilities for CIFAR-10.

Provides:
  - get_cifar10_loaders(): Returns train / val / test DataLoaders.
  - CIFAR10_CLASSES: Human-readable class names.
"""

from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


# ─── Class names ──────────────────────────────────────────────────────────────
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


# ─── Transforms ───────────────────────────────────────────────────────────────

def _get_transforms(augment: bool = True):
    """
    Return train and test transforms.

    Train transform adds light augmentation (random crop + horizontal flip)
    before normalising with CIFAR-10 channel statistics.

    Args:
        augment: Whether to apply augmentation for training.

    Returns:
        (train_transform, test_transform)
    """
    # CIFAR-10 channel-wise mean and std (per-channel, computed on training set)
    mean = (0.4914, 0.4822, 0.4465)
    std  = (0.2023, 0.1994, 0.2010)

    if augment:
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])

    return train_transform, test_transform


# ─── DataLoader factory ───────────────────────────────────────────────────────

def get_cifar10_loaders(
    root: str = "./data",
    batch_size: int = 256,
    train_split: float = 0.9,
    num_workers: int = 2,
    augment: bool = True,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Download (if needed) and return CIFAR-10 DataLoaders.

    Args:
        root:        Directory to store downloaded data.
        batch_size:  Mini-batch size for all loaders.
        train_split: Fraction of training data used for training
                     (remainder is used as validation set).
        num_workers: DataLoader worker processes.
        augment:     Apply training augmentation.
        seed:        RNG seed for reproducible train/val split.

    Returns:
        train_loader, val_loader, test_loader
    """
    train_tf, test_tf = _get_transforms(augment=augment)

    # ── Download datasets ─────────────────────────────────────────────
    full_train = datasets.CIFAR10(root=root, train=True,  download=True, transform=train_tf)
    test_set   = datasets.CIFAR10(root=root, train=False, download=True, transform=test_tf)

    # ── Train / val split ─────────────────────────────────────────────
    n_train = int(len(full_train) * train_split)
    n_val   = len(full_train) - n_train
    generator = torch.Generator().manual_seed(seed)
    train_set, val_set = random_split(full_train, [n_train, n_val], generator=generator)

    # ── DataLoaders ───────────────────────────────────────────────────
    common = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    train_loader = DataLoader(train_set, shuffle=True,  **common)
    val_loader   = DataLoader(val_set,   shuffle=False, **common)
    test_loader  = DataLoader(test_set,  shuffle=False, **common)

    print(
        f"[Dataset] CIFAR-10 | "
        f"Train: {n_train:,} | Val: {n_val:,} | Test: {len(test_set):,} | "
        f"Batch size: {batch_size}"
    )
    return train_loader, val_loader, test_loader
