"""Knowledge distillation training: large teacher -> small student.

Usage examples:
    # 1) Train teacher first
    python train.py --dataset cifar10 --model resnet50 --save-dir ./checkpoints/teacher

    # 2) Distill into a smaller student
    python distill_train.py \\
        --dataset cifar10 \\
        --teacher-model resnet50 \\
        --teacher-checkpoint ./checkpoints/teacher/best.pth \\
        --student-model mobilenet_v2 \\
        --temperature 4.0 --alpha 0.7
"""

import argparse
import os

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR, MultiStepLR

from data_loader import get_dataloaders
from hinton_distillation import HintonDistillationLoss, KnowledgeDistillationLoss
from distill_trainer import DistillationTrainer
from model_factory import MODEL_CHOICES, create_model


def parse_args():
    parser = argparse.ArgumentParser(
        description="Knowledge distillation: train a student with a frozen teacher."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        choices=["cifar10", "cifar100", "mnist", "fashionmnist"],
    )
    parser.add_argument("--data-root", type=str, default="./data")
    parser.add_argument("--image-size", type=int, default=32)

    parser.add_argument(
        "--teacher-model",
        type=str,
        required=True,
        choices=MODEL_CHOICES,
        help="Teacher architecture (usually larger).",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=str,
        required=True,
        help="Path to trained teacher weights (.pth).",
    )
    parser.add_argument(
        "--student-model",
        type=str,
        required=True,
        choices=MODEL_CHOICES,
        help="Student architecture (usually smaller).",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=4.0,
        help="Softmax temperature T (paper MNIST: 20; speech: try 2–10).",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.7,
        help="Soft-term weight w_soft (paper: hard term considerably smaller).",
    )
    parser.add_argument(
        "--w-hard",
        type=float,
        default=None,
        help="Hard CE weight w_hard. Default: 1-alpha when using --alpha.",
    )
    parser.add_argument(
        "--paper-loss",
        action="store_true",
        help="Use arXiv:1503.02531 loss: w_soft=1, w_hard=0.1, explicit CE soft targets.",
    )

    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=["cosine", "multistep"],
    )
    parser.add_argument(
        "--milestones",
        type=int,
        nargs="+",
        default=[60, 120, 160],
    )

    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-dir", type=str, default="./checkpoints_distill")
    parser.add_argument("--log-dir", type=str, default="./logs_distill")
    parser.add_argument("--resume", type=str, default="")
    return parser.parse_args()


def load_teacher_weights(teacher: torch.nn.Module, checkpoint_path: str, device: torch.device):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    teacher.load_state_dict(state)
    best_acc = ckpt.get("best_acc", None)
    return best_acc


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(
        f"cuda:{args.gpu}" if args.gpu >= 0 and torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")
    print(f"Dataset: {args.dataset}")
    print(f"Teacher: {args.teacher_model} <- {args.teacher_checkpoint}")
    print(f"Student: {args.student_model}")
    print(f"T={args.temperature}, alpha={args.alpha}")

    train_loader, test_loader, num_classes = get_dataloaders(
        args.dataset,
        args.batch_size,
        args.image_size,
        args.num_workers,
        args.data_root,
    )

    teacher = create_model(
        args.teacher_model, num_classes, args.image_size, pretrained=False
    ).to(device)
    teacher_acc = load_teacher_weights(teacher, args.teacher_checkpoint, device)
    if teacher_acc is not None:
        print(f"Teacher checkpoint best_acc: {teacher_acc:.2f}%")

    student = create_model(
        args.student_model, num_classes, args.image_size, pretrained=False
    ).to(device)

    teacher_params = sum(p.numel() for p in teacher.parameters()) / 1e6
    student_params = sum(p.numel() for p in student.parameters()) / 1e6
    print(f"Teacher params: {teacher_params:.2f}M | Student params: {student_params:.2f}M")

    if args.paper_loss:
        w_hard = args.w_hard if args.w_hard is not None else 0.1
        criterion = HintonDistillationLoss(
            temperature=args.temperature, w_soft=1.0, w_hard=w_hard
        )
        print(f"Loss: paper (1503.02531) w_soft=1.0, w_hard={w_hard}")
    else:
        w_hard = args.w_hard
        if w_hard is not None:
            criterion = HintonDistillationLoss(
                temperature=args.temperature,
                w_soft=args.alpha,
                w_hard=w_hard,
            )
        else:
            criterion = KnowledgeDistillationLoss(
                temperature=args.temperature, alpha=args.alpha
            )
    optimizer = optim.SGD(
        student.parameters(),
        lr=args.lr,
        momentum=args.momentum,
        weight_decay=args.weight_decay,
    )

    if args.scheduler == "cosine":
        scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)
    else:
        scheduler = MultiStepLR(optimizer, milestones=args.milestones, gamma=0.1)

    trainer = DistillationTrainer(
        student, teacher, device, args.save_dir, args.log_dir
    )
    best_acc = 0.0
    start_epoch = 0

    if args.resume:
        start_epoch, best_acc = trainer.load_checkpoint(
            args.resume, optimizer, scheduler
        )
        print(f"Resumed student from epoch {start_epoch}, best_acc={best_acc:.2f}%")

    meta = {
        "teacher_model": args.teacher_model,
        "student_model": args.student_model,
        "teacher_checkpoint": args.teacher_checkpoint,
        "temperature": args.temperature,
        "alpha": args.alpha,
        "dataset": args.dataset,
    }

    for epoch in range(start_epoch, args.epochs):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch + 1}/{args.epochs}")

        trainer.train_one_epoch(
            epoch, train_loader, criterion, optimizer, scheduler
        )
        _, test_acc = trainer.evaluate(epoch, test_loader)

        if test_acc > best_acc:
            best_acc = test_acc
            trainer.save_checkpoint(
                epoch, optimizer, scheduler, best_acc, "best.pth", extra=meta
            )
            print(f"  >> New best student saved (acc={best_acc:.2f}%)")

        if (epoch + 1) % 50 == 0:
            trainer.save_checkpoint(
                epoch,
                optimizer,
                scheduler,
                best_acc,
                f"epoch_{epoch + 1}.pth",
                extra=meta,
            )

    print(f"\n{'=' * 60}")
    print(f"Distillation finished. Best student accuracy: {best_acc:.2f}%")
    trainer.save_checkpoint(
        args.epochs - 1, optimizer, scheduler, best_acc, "last.pth", extra=meta
    )
    trainer.close()


if __name__ == "__main__":
    main()
