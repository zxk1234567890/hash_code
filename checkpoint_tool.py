"""Inspect and use saved checkpoints.

Usage:
    python checkpoint_tool.py checkpoints/cifar10_resnet18/best.pth        # inspect
    python checkpoint_tool.py checkpoints/cifar10_resnet18/best.pth --test # evaluate on test set
"""

import os
import argparse
import torch
from data_loader import get_dataloaders
from model_factory import create_model
from trainer import accuracy


def inspect(checkpoint_path: str):
    """Print checkpoint contents and metadata."""
    if not os.path.exists(checkpoint_path):
        print(f"[error] File not found: {checkpoint_path}")
        return

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"  Epoch:        {ckpt.get('epoch', 'N/A')}")
    print(f"  Best acc:     {ckpt.get('best_acc', 'N/A'):.2f}%")
    print(f"  Model keys:   {len(ckpt.get('model_state_dict', {}))} layers")
    print(f"  Optimizer:    {'yes' if ckpt.get('optimizer_state_dict') else 'no'}")
    print(f"  Scheduler:    {'yes' if ckpt.get('scheduler_state_dict') else 'no'}")
    total_params = sum(v.numel() for v in ckpt.get('model_state_dict', {}).values())
    file_size = os.path.getsize(checkpoint_path) / (1024 * 1024)
    print(f"  Params:       {total_params / 1e6:.2f}M")
    print(f"  File size:    {file_size:.1f} MB")


def evaluate(checkpoint_path: str, dataset: str, model_name: str,
             batch_size: int = 128, image_size: int = 32, device: str = "cuda:0"):
    """Load checkpoint and evaluate on test set."""
    print(f"Evaluating {model_name} on {dataset} ...")

    _, test_loader, num_classes = get_dataloaders(
        dataset, batch_size=batch_size, image_size=image_size
    )

    model = create_model(model_name, num_classes, image_size)
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)
    model.eval()

    criterion = torch.nn.CrossEntropyLoss()
    total_loss = 0.0
    total = 0
    top1_correct = 0

    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            total_loss += criterion(outputs, targets).item() * inputs.size(0)
            total += inputs.size(0)
            acc1, _ = accuracy(outputs, targets, topk=(1, 5))
            top1_correct += (acc1.item() / 100) * inputs.size(0)

    print(f"  Test Loss:    {total_loss / total:.4f}")
    print(f"  Test Acc@1:   {top1_correct / total * 100:.2f}%")
    print(f"  (Saved best:  {ckpt.get('best_acc', 0):.2f}%)")


def main():
    parser = argparse.ArgumentParser(description="Inspect or evaluate a checkpoint file.")
    parser.add_argument("checkpoint", help="Path to .pth file")
    parser.add_argument("--test", action="store_true", help="Evaluate on test set")
    parser.add_argument("--dataset", default="cifar10",
                        choices=["cifar10", "cifar100", "mnist", "fashionmnist"])
    parser.add_argument("--model", default="resnet18")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()

    if args.test:
        device = f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu"
        evaluate(args.checkpoint, args.dataset, args.model,
                 args.batch_size, args.image_size, device)
    else:
        inspect(args.checkpoint)


if __name__ == "__main__":
    main()
