"""Training loop for knowledge distillation (teacher -> student)."""

import os
import time

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from trainer import AverageMeter, accuracy


class DistillationTrainer:
    def __init__(
        self,
        student: nn.Module,
        teacher: nn.Module,
        device: torch.device,
        save_dir: str = "./checkpoints_distill",
        log_dir: str = "./logs_distill",
    ):
        self.student = student
        self.teacher = teacher
        self.device = device
        self.save_dir = save_dir
        self.writer = SummaryWriter(log_dir)
        os.makedirs(save_dir, exist_ok=True)

        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

    def train_one_epoch(
        self,
        epoch: int,
        train_loader,
        criterion: nn.Module,
        optimizer,
        scheduler=None,
        print_freq: int = 100,
    ):
        self.student.train()
        self.teacher.eval()

        losses = AverageMeter()
        soft_losses = AverageMeter()
        hard_losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()
        batch_time = AverageMeter()

        t_start = time.time()
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)

            optimizer.zero_grad()
            with torch.no_grad():
                teacher_logits = self.teacher(inputs)
            student_logits = self.student(inputs)

            loss, soft_loss, hard_loss = criterion(
                student_logits, teacher_logits, targets
            )
            loss.backward()
            optimizer.step()

            acc1, acc5 = accuracy(student_logits, targets, topk=(1, 5))
            losses.update(loss.item(), inputs.size(0))
            soft_losses.update(soft_loss.item(), inputs.size(0))
            hard_losses.update(hard_loss.item(), inputs.size(0))
            top1.update(acc1.item(), inputs.size(0))
            top5.update(acc5.item(), inputs.size(0))
            batch_time.update(time.time() - t_start)
            t_start = time.time()

            if batch_idx % print_freq == 0:
                lr = optimizer.param_groups[0]["lr"]
                print(
                    f"Epoch {epoch:3d} [{batch_idx:4d}/{len(train_loader)}] "
                    f"LR: {lr:.5f} | Time: {batch_time.avg:.3f}s "
                    f"| Loss: {losses.avg:.3f} "
                    f"(soft: {soft_losses.avg:.3f}, hard: {hard_losses.avg:.3f}) "
                    f"| Acc@1: {top1.avg:.2f}% "
                    f"| Acc@5: {top5.avg:.2f}%"
                )

        if scheduler:
            scheduler.step()

        self.writer.add_scalar("train/loss", losses.avg, epoch)
        self.writer.add_scalar("train/soft_loss", soft_losses.avg, epoch)
        self.writer.add_scalar("train/hard_loss", hard_losses.avg, epoch)
        self.writer.add_scalar("train/acc@1", top1.avg, epoch)
        self.writer.add_scalar("train/acc@5", top5.avg, epoch)
        self.writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

        return losses.avg, top1.avg

    @torch.no_grad()
    def evaluate(self, epoch: int, test_loader, criterion: nn.Module = None):
        self.student.eval()
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()
        ce = nn.CrossEntropyLoss()

        for inputs, targets in test_loader:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
            outputs = self.student(inputs)
            loss = ce(outputs, targets)

            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), inputs.size(0))
            top1.update(acc1.item(), inputs.size(0))
            top5.update(acc5.item(), inputs.size(0))

        self.writer.add_scalar("test/loss", losses.avg, epoch)
        self.writer.add_scalar("test/acc@1", top1.avg, epoch)
        self.writer.add_scalar("test/acc@5", top5.avg, epoch)

        print(
            f"  >> Test  epoch={epoch:3d} "
            f"Loss: {losses.avg:.3f} "
            f"Acc@1: {top1.avg:.2f}% "
            f"Acc@5: {top5.avg:.2f}%"
        )
        return losses.avg, top1.avg

    def save_checkpoint(
        self,
        epoch: int,
        optimizer,
        scheduler,
        best_acc: float,
        filename: str = "checkpoint.pth",
        extra: dict = None,
    ):
        payload = {
            "epoch": epoch,
            "model_state_dict": self.student.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
            "best_acc": best_acc,
        }
        if extra:
            payload.update(extra)
        torch.save(payload, os.path.join(self.save_dir, filename))

    def load_checkpoint(self, path: str, optimizer=None, scheduler=None):
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)
        self.student.load_state_dict(checkpoint["model_state_dict"])
        if optimizer:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        return checkpoint.get("epoch", 0), checkpoint.get("best_acc", 0.0)

    def close(self):
        self.writer.close()
