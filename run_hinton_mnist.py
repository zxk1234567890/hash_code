"""Reproduce Hinton et al. (2015) arXiv:1503.02531 — Section 3 MNIST experiments.

Paper setup (Section 3):
  - Teacher: 2 x 1200 ReLU, dropout + weight constraints, ±2px jitter → ~67 test errors
  - Student baseline: 2 x 800 ReLU, no regularization → ~146 test errors
  - Student + distillation (T=20): → ~74 test errors

Usage:
  # 1) Train cumbersome teacher
  python run_hinton_mnist.py train-teacher --save-dir ./hinton_ckpt/teacher

  # 2) Train small student without distillation (baseline)
  python run_hinton_mnist.py train-student --hidden 800 800 --save-dir ./hinton_ckpt/student_baseline

  # 3) Distill into student (paper: T=20)
  python run_hinton_mnist.py distill \\
      --teacher-checkpoint ./hinton_ckpt/teacher/best.pth \\
      --hidden 800 800 --temperature 20 --save-dir ./hinton_ckpt/student_distill

  # Optional: 30-unit student, T in [2.5, 4] (paper)
  python run_hinton_mnist.py distill --hidden 30 30 --temperature 3.5 ...

  # Optional: omit digit 3 from transfer set (paper ablation)
  python run_hinton_mnist.py distill --exclude-class 3 ...
"""

import argparse
import os
import time

import torch
import torch.nn as nn
import torch.optim as optim

from hinton_distillation import HintonDistillationLoss
from hinton_mnist import (
    HintonMLP,
    apply_max_norm_,
    count_test_errors,
    get_mnist_loaders,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Reproduce arXiv:1503.02531 MNIST distillation (Section 3)."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p):
        p.add_argument("--batch-size", type=int, default=128)
        p.add_argument("--epochs", type=int, default=60)
        p.add_argument("--lr", type=float, default=0.003)
        p.add_argument("--momentum", type=float, default=0.9)
        p.add_argument("--data-root", type=str, default="./data")
        p.add_argument("--num-workers", type=int, default=4)
        p.add_argument("--gpu", type=int, default=0)
        p.add_argument("--seed", type=int, default=42)
        p.add_argument("--save-dir", type=str, default="./hinton_ckpt")
        p.add_argument("--hidden", type=int, nargs="+", default=[800, 800])

    # train-teacher
    p_teacher = sub.add_parser("train-teacher", help="Cumbersome net (2x1200 + dropout)")
    add_common(p_teacher)
    p_teacher.add_argument("--dropout", type=float, default=0.5)
    p_teacher.add_argument("--max-norm", type=float, default=4.0)
    p_teacher.add_argument("--weight-decay", type=float, default=1e-4)
    p_teacher.set_defaults(hidden=[1200, 1200], epochs=60)

    # train-student baseline
    p_student = sub.add_parser("train-student", help="Small net, hard labels only")
    add_common(p_student)
    p_student.add_argument("--weight-decay", type=float, default=0.0)

    # distill
    p_distill = sub.add_parser("distill", help="Train student on soft + hard targets")
    add_common(p_distill)
    p_distill.add_argument("--teacher-checkpoint", type=str, required=True)
    p_distill.add_argument("--temperature", type=float, default=20.0)
    p_distill.add_argument("--w-soft", type=float, default=1.0)
    p_distill.add_argument("--w-hard", type=float, default=0.1)
    p_distill.add_argument("--exclude-class", type=int, default=-1,
                           help="Drop this class from transfer set (paper: 3). -1 = use all.")
    p_distill.add_argument("--weight-decay", type=float, default=0.0)

    return parser.parse_args()


def get_device(gpu: int):
    if gpu >= 0 and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    return torch.device("cpu")


def save_ckpt(path, model, epoch, test_errors, extra=None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "test_errors": test_errors,
        "paper": "1503.02531",
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def load_ckpt(path, model, device):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    return ckpt


def train_epoch_hard(model, loader, criterion, optimizer, device, max_norm=0.0):
    model.train()
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        loss = criterion(model(inputs), targets)
        loss.backward()
        optimizer.step()
        if max_norm > 0:
            apply_max_norm_(model, max_norm)


def train_epoch_distill(
    student, teacher, loader, criterion, optimizer, device
):
    student.train()
    teacher.eval()
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        with torch.no_grad():
            t_logits = teacher(inputs)
        s_logits = student(inputs)
        loss, _, _ = criterion(s_logits, t_logits, targets)
        loss.backward()
        optimizer.step()


def run_train_teacher(args):
    device = get_device(args.gpu)
    torch.manual_seed(args.seed)

    train_loader, test_loader = get_mnist_loaders(
        args.batch_size, args.num_workers, args.data_root, jitter_pixels=2
    )
    model = HintonMLP(args.hidden, dropout=args.dropout).to(device)
    print(f"Teacher MLP: hidden={args.hidden}, dropout={args.dropout}, params="
          f"{sum(p.numel() for p in model.parameters())/1e6:.2f}M")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    best_errors = 10**9
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        t0 = time.time()
        train_epoch_hard(
            model, train_loader, criterion, optimizer, device, args.max_norm
        )
        errors = count_test_errors(model, test_loader, device)
        print(
            f"Epoch {epoch+1}/{args.epochs} | {time.time()-t0:.1f}s | "
            f"test errors: {errors} (paper teacher ~67)"
        )
        if errors < best_errors:
            best_errors = errors
            save_ckpt(
                os.path.join(args.save_dir, "best.pth"),
                model,
                epoch,
                errors,
                {"role": "teacher", "hidden": args.hidden},
            )

    print(f"Best test errors: {best_errors} (paper: 67)")


def run_train_student(args):
    device = get_device(args.gpu)
    torch.manual_seed(args.seed)

    train_loader, test_loader = get_mnist_loaders(
        args.batch_size, args.num_workers, args.data_root, jitter_pixels=0
    )
    model = HintonMLP(args.hidden, dropout=0.0).to(device)
    print(f"Student baseline: hidden={args.hidden}, no reg (paper ~146 errors)")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    best_errors = 10**9
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        train_epoch_hard(model, train_loader, criterion, optimizer, device)
        errors = count_test_errors(model, test_loader, device)
        print(f"Epoch {epoch+1}/{args.epochs} | test errors: {errors}")
        if errors < best_errors:
            best_errors = errors
            save_ckpt(
                os.path.join(args.save_dir, "best.pth"),
                model,
                epoch,
                errors,
                {"role": "student_baseline", "hidden": args.hidden},
            )

    print(f"Best test errors: {best_errors} (paper baseline: 146)")


def run_distill(args):
    device = get_device(args.gpu)
    torch.manual_seed(args.seed)

    exclude = None if args.exclude_class < 0 else args.exclude_class
    train_loader, test_loader = get_mnist_loaders(
        args.batch_size,
        args.num_workers,
        args.data_root,
        jitter_pixels=0,
        exclude_class=exclude,
    )

    teacher = HintonMLP([1200, 1200], dropout=0.0).to(device)
    load_ckpt(args.teacher_checkpoint, teacher, device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad = False

    student = HintonMLP(args.hidden, dropout=0.0).to(device)
    print(
        f"Distill student hidden={args.hidden}, T={args.temperature}, "
        f"w_soft={args.w_soft}, w_hard={args.w_hard}"
    )
    if exclude is not None:
        print(f"Transfer set excludes class {exclude} (paper ablation)")

    criterion = HintonDistillationLoss(
        temperature=args.temperature,
        w_soft=args.w_soft,
        w_hard=args.w_hard,
    )
    optimizer = optim.SGD(
        student.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    best_errors = 10**9
    os.makedirs(args.save_dir, exist_ok=True)

    for epoch in range(args.epochs):
        train_epoch_distill(
            student, teacher, train_loader, criterion, optimizer, device
        )
        errors = count_test_errors(student, test_loader, device)
        print(
            f"Epoch {epoch+1}/{args.epochs} | test errors: {errors} "
            f"(paper distilled 2x800 @ T=20: ~74)"
        )
        if errors < best_errors:
            best_errors = errors
            save_ckpt(
                os.path.join(args.save_dir, "best.pth"),
                student,
                epoch,
                errors,
                {
                    "role": "student_distilled",
                    "hidden": args.hidden,
                    "temperature": args.temperature,
                    "teacher_checkpoint": args.teacher_checkpoint,
                },
            )

    print(f"Best test errors: {best_errors}")


def main():
    args = parse_args()
    if args.command == "train-teacher":
        run_train_teacher(args)
    elif args.command == "train-student":
        run_train_student(args)
    elif args.command == "distill":
        run_distill(args)


if __name__ == "__main__":
    main()
