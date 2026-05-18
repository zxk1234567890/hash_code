"""Main entry point for model training.

Usage examples:
    python train.py --dataset cifar10 --model resnet18
    python train.py --dataset cifar100 --model mobilenet_v2 --epochs 200
    python train.py --dataset mnist --model vgg16 --image-size 32 --batch-size 256
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR

from data_loader import get_dataloaders
from model_factory import create_model, MODEL_CHOICES
from trainer import Trainer


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a vision model on standard datasets."
    )
    # Dataset
    parser.add_argument(
        "--dataset", type=str, required=True,
        choices=["cifar10", "cifar100", "mnist", "fashionmnist"],
        help="Dataset name.",
    )
    parser.add_argument(
        "--data-root", type=str, default="./data",
        help="Root directory for datasets.",
    )
    parser.add_argument(
        "--image-size", type=int, default=32,
        help="Input image size. <= 64 triggers CIFAR-style stem adaptation.",
    )
    # Model
    parser.add_argument(
        "--model", type=str, required=True,
        choices=MODEL_CHOICES,
        help="Model architecture.",
    )
    parser.add_argument(
        "--pretrained", action="store_true",
        help="Use ImageNet pretrained weights.",
    )
    # Training
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--scheduler", type=str, default="cosine",
                        choices=["cosine", "multistep"])
    parser.add_argument("--milestones", type=int, nargs="+",
                        default=[60, 120, 160],
                        help="Epoch milestones for MultiStepLR.")
    # System
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0,
                        help="GPU id. -1 for CPU.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="./checkpoints")
    parser.add_argument("--log-dir", type=str, default="./logs")
    parser.add_argument("--resume", type=str, default="",
                        help="Resume from checkpoint path.")
    return parser.parse_args()


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu"
    )
    print(f"Device: {device}")
    print(f"Dataset: {args.dataset} | Model: {args.model} | Image size: {args.image_size}")

    # --- Data ---
    train_loader, test_loader, num_classes = get_dataloaders(
        args.dataset, args.batch_size, args.image_size, args.num_workers, args.data_root
    )
    print(f"Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")
    print(f"Num classes: {num_classes}")

    # --- Model ---
    model = create_model(
        args.model, num_classes, args.image_size, args.pretrained
    )
    model = model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Parameters: {total_params / 1e6:.2f}M")

    # --- Loss, optimizer, scheduler ---
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    if args.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = MultiStepLR(optimizer, milestones=args.milestones, gamma=0.1)

    # --- Trainer ---
    trainer = Trainer(model, device, args.save_dir, args.log_dir)
    best_acc = 0.0
    start_epoch = 0

    if args.resume:
        start_epoch, best_acc = trainer.load_checkpoint(
            args.resume, optimizer, scheduler
        )
        print(f"Resumed from epoch {start_epoch}, best_acc={best_acc:.2f}%")

    # --- Training loop ---
    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")

        train_loss, train_acc = trainer.train_one_epoch(
            epoch, train_loader, criterion, optimizer, scheduler
        )
        test_loss, test_acc = trainer.evaluate(epoch, test_loader, criterion)

        is_best = test_acc > best_acc
        if is_best:
            best_acc = test_acc
            trainer.save_checkpoint(epoch, optimizer, scheduler, best_acc, "best.pth")
            print(f"  >> New best model saved (acc={best_acc:.2f}%)")

        if (epoch + 1) % 50 == 0:
            trainer.save_checkpoint(
                epoch, optimizer, scheduler, best_acc, f"epoch_{epoch + 1}.pth"
            )

    print(f"\n{'=' * 60}")
    print(f"Training finished. Best test accuracy: {best_acc:.2f}%")
    trainer.save_checkpoint(args.epochs - 1, optimizer, scheduler, best_acc, "last.pth")
    trainer.close()


if __name__ == "__main__":
    main()
