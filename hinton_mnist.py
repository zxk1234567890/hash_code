"""MNIST MLPs and data pipeline for Hinton et al. (2015) Section 3."""

import os
from typing import Iterable, List, Optional, Sequence

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset


def mnist_jitter_transform(jitter_pixels: int = 2):
    """Translate MNIST by up to ``jitter_pixels`` (paper: jitter up to 2px)."""

    class RandomTranslate:
        def __init__(self, max_shift: int):
            self.max_shift = max_shift

        def __call__(self, img):
            import random

            dx = random.randint(-self.max_shift, self.max_shift)
            dy = random.randint(-self.max_shift, self.max_shift)
            return transforms.functional.affine(
                img, angle=0, translate=(dx, dy), scale=1.0, shear=0.0
            )

    return transforms.Compose(
        [
            transforms.ToTensor(),
            RandomTranslate(jitter_pixels),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )


def get_mnist_loaders(
    batch_size: int = 128,
    num_workers: int = 4,
    data_root: str = "./data",
    jitter_pixels: int = 2,
    train_subset: Optional[Sequence[int]] = None,
    exclude_class: Optional[int] = None,
):
    """28x28 grayscale MNIST (784-dim MLP input).

    Args:
        train_subset: optional list of sample indices for transfer set.
        exclude_class: if set, drop training samples with this label (paper: omit 3).
    """
    train_tf = mnist_jitter_transform(jitter_pixels) if jitter_pixels > 0 else transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )
    test_tf = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.1307,), (0.3081,))]
    )

    train_set = torchvision.datasets.MNIST(
        root=data_root, train=True, download=True, transform=train_tf
    )
    test_set = torchvision.datasets.MNIST(
        root=data_root, train=False, download=True, transform=test_tf
    )

    if exclude_class is not None:
        indices = [
            i for i, (_, y) in enumerate(train_set) if y != exclude_class
        ]
        train_set = Subset(train_set, indices)

    if train_subset is not None:
        train_set = Subset(train_set, list(train_subset))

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
    return train_loader, test_loader


class HintonMLP(nn.Module):
    """Fully-connected ReLU net (Section 3: two hidden layers)."""

    def __init__(
        self,
        hidden_sizes: Sequence[int] = (1200, 1200),
        num_classes: int = 10,
        dropout: float = 0.0,
    ):
        super().__init__()
        layers: List[nn.Module] = []
        in_dim = 28 * 28
        for h in hidden_sizes:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ReLU(inplace=True))
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = h
        layers.append(nn.Linear(in_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


def apply_max_norm_(model: HintonMLP, max_norm: float):
    """Max-norm constraint on hidden layers (not the final classifier)."""
    linears = [m for m in model.net if isinstance(m, nn.Linear)]
    for linear in linears[:-1]:
        w = linear.weight
        norm = w.norm(2, dim=0, keepdim=True).clamp(min=1e-8)
        w.data *= (max_norm / norm).clamp(max=1.0)


def count_test_errors(model: nn.Module, loader, device) -> int:
    model.eval()
    errors = 0
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)
            pred = model(inputs).argmax(dim=1)
            errors += (pred != targets).sum().item()
    return errors
