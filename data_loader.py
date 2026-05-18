"""Dataset loading for CIFAR-10, CIFAR-100, MNIST, and FashionMNIST."""

import os

import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

DATASET_CONFIG = {
    "cifar10": {
        "num_classes": 10,
        "in_channels": 3,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
    },
    "cifar100": {
        "num_classes": 100,
        "in_channels": 3,
        "mean": (0.5071, 0.4865, 0.4409),
        "std": (0.2673, 0.2564, 0.2762),
    },
    "mnist": {
        "num_classes": 10,
        "in_channels": 1,
        "mean": (0.1307,),
        "std": (0.3081,),
    },
    "fashionmnist": {
        "num_classes": 10,
        "in_channels": 1,
        "mean": (0.2860,),
        "std": (0.3530,),
    },
}

# Common AutoDL paths where datasets may already be downloaded
_AUTODL_DATA_ROOTS = [
    "/root/autodl-tmp/data",
    "/root/autodl-tmp",
    "/root/autodl-tmp/datasets",
    "/root/autodl-pub",
    "/root/.cache/torchvision/datasets",
]

_AUTODL_SUBDIRS = {
    "cifar10": "cifar-10-batches-py",
    "cifar100": "cifar-100-python",
    "mnist": "MNIST",
    "fashionmnist": "FashionMNIST",
}


def _resolve_data_root(dataset_name: str, user_root: str) -> str:
    """Probe AutoDL paths when user_root lacks the dataset."""
    subdir = _AUTODL_SUBDIRS.get(dataset_name)
    if subdir is None:
        return user_root

    if os.path.isdir(os.path.join(user_root, subdir)):
        return user_root

    for candidate in _AUTODL_DATA_ROOTS:
        if os.path.isdir(os.path.join(candidate, subdir)):
            print(f"[data_loader] Found {dataset_name} data at {candidate}")
            return candidate

    return user_root


def _get_transforms(dataset_name: str, image_size: int, augment: bool):
    """Build train/test transform pipelines."""
    cfg = DATASET_CONFIG[dataset_name]
    in_channels = cfg["in_channels"]
    mean = cfg["mean"]
    std = cfg["std"]

    if in_channels == 1:
        # Grayscale -> RGB by repeating channels
        base = [
            transforms.Grayscale(num_output_channels=3),
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean * 3, std * 3),
        ]
    else:
        base = [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]

    if augment:
        aug = [
            transforms.RandomCrop(image_size, padding=4),
            transforms.RandomHorizontalFlip(),
        ]
        return transforms.Compose(aug + base)
    return transforms.Compose(base)


def get_dataloaders(
    dataset_name: str,
    batch_size: int = 128,
    image_size: int = 32,
    num_workers: int = 4,
    data_root: str = "./data",
):
    """Return train_loader, test_loader, num_classes for the given dataset."""
    dataset_name = dataset_name.lower()
    if dataset_name not in DATASET_CONFIG:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. "
            f"Choose from: {list(DATASET_CONFIG.keys())}"
        )

    data_root = _resolve_data_root(dataset_name, data_root)

    if dataset_name in ("cifar10", "cifar100"):
        dataset_cls = (
            torchvision.datasets.CIFAR10
            if dataset_name == "cifar10"
            else torchvision.datasets.CIFAR100
        )
    elif dataset_name == "mnist":
        dataset_cls = torchvision.datasets.MNIST
    elif dataset_name == "fashionmnist":
        dataset_cls = torchvision.datasets.FashionMNIST

    train_transform = _get_transforms(dataset_name, image_size, augment=True)
    test_transform = _get_transforms(dataset_name, image_size, augment=False)

    train_set = dataset_cls(
        root=data_root, train=True, download=True, transform=train_transform
    )
    test_set = dataset_cls(
        root=data_root, train=False, download=True, transform=test_transform
    )

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    return train_loader, test_loader, DATASET_CONFIG[dataset_name]["num_classes"]
