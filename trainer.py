"""Training and evaluation loop with checkpointing and logging."""

import os
import time
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter


class AverageMeter:
    """Track running averages of scalar values."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def accuracy(output, target, topk=(1,)):
    """Compute top-k accuracy."""
    with torch.no_grad():
        maxk = max(topk)
        batch_size = target.size(0)
        _, pred = output.topk(maxk, 1, True, True)
        pred = pred.t()
        correct = pred.eq(target.view(1, -1).expand_as(pred))
        res = []
        for k in topk:
            correct_k = correct[:k].reshape(-1).float().sum(0)
            res.append(correct_k.mul_(100.0 / batch_size))
        return res


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        device: torch.device,
        save_dir: str = "./checkpoints",
        log_dir: str = "./logs",
    ):
        self.model = model
        self.device = device
        self.save_dir = save_dir
        self.writer = SummaryWriter(log_dir)
        os.makedirs(save_dir, exist_ok=True)

    def train_one_epoch(
        self,
        epoch: int,
        train_loader,
        criterion,
        optimizer,
        scheduler=None,
        print_freq: int = 100,
    ):
        self.model.train()
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()
        batch_time = AverageMeter()

        t_start = time.time()
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(self.device), targets.to(self.device)

            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), inputs.size(0))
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
                    f"| Acc@1: {top1.avg:.2f}% "
                    f"| Acc@5: {top5.avg:.2f}%"
                )

        if scheduler:
            scheduler.step()

        train_loss = losses.avg
        train_acc1 = top1.avg
        self.writer.add_scalar("train/loss", train_loss, epoch)
        self.writer.add_scalar("train/acc@1", train_acc1, epoch)
        self.writer.add_scalar("train/acc@5", top5.avg, epoch)
        self.writer.add_scalar("train/lr", optimizer.param_groups[0]["lr"], epoch)

        return train_loss, train_acc1

    @torch.no_grad()
    def evaluate(self, epoch: int, test_loader, criterion):
        self.model.eval()
        losses = AverageMeter()
        top1 = AverageMeter()
        top5 = AverageMeter()

        for inputs, targets in test_loader:
            inputs, targets = inputs.to(self.device), targets.to(self.device)
            outputs = self.model(inputs)
            loss = criterion(outputs, targets)

            acc1, acc5 = accuracy(outputs, targets, topk=(1, 5))
            losses.update(loss.item(), inputs.size(0))
            top1.update(acc1.item(), inputs.size(0))
            top5.update(acc5.item(), inputs.size(0))

        test_loss = losses.avg
        test_acc1 = top1.avg
        self.writer.add_scalar("test/loss", test_loss, epoch)
        self.writer.add_scalar("test/acc@1", test_acc1, epoch)
        self.writer.add_scalar("test/acc@5", top5.avg, epoch)

        print(
            f"  >> Test  epoch={epoch:3d} "
            f"Loss: {test_loss:.3f} "
            f"Acc@1: {test_acc1:.2f}% "
            f"Acc@5: {top5.avg:.2f}%"
        )
        return test_loss, test_acc1

    def save_checkpoint(self, epoch: int, optimizer, scheduler, best_acc: float, filename: str = "checkpoint.pth"):
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                "best_acc": best_acc,
            },
            os.path.join(self.save_dir, filename),
        )

    def load_checkpoint(self, path: str, optimizer=None, scheduler=None):
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if optimizer:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if scheduler and checkpoint.get("scheduler_state_dict"):
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        return checkpoint.get("epoch", 0), checkpoint.get("best_acc", 0.0)

    def close(self):
        self.writer.close()
