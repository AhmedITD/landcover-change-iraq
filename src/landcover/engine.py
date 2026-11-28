"""Training and evaluation loops (same structure as the Lab 6-7 MNIST loop,
with mIoU instead of accuracy as the model-selection metric)."""
from __future__ import annotations

import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from .metrics import confusion_matrix, scores


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_one_epoch(model, loader: DataLoader, loss_fn, optimizer, device) -> float:
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


@torch.no_grad()
def evaluate(model, loader: DataLoader, loss_fn, device, n_classes: int, names: list[str], ignore: int = 255):
    model.eval()
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += loss_fn(logits, y).item() * x.size(0)
        n += x.size(0)
        cm += confusion_matrix(logits.argmax(1).cpu().numpy(), y.cpu().numpy(), n_classes, ignore)
    result = scores(cm, names)
    result["loss"] = total / max(n, 1)
    return result, cm


def fit(model, train_loader, val_loader, loss_fn, optimizer, scheduler, device, epochs: int,
        n_classes: int, names: list[str], ignore: int, on_best=None, log=print) -> list[dict]:
    history, best = [], -1.0
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, loss_fn, optimizer, device)
        val, _ = evaluate(model, val_loader, loss_fn, device, n_classes, names, ignore)
        if scheduler is not None:
            scheduler.step()
        row = {"epoch": epoch, "train_loss": round(train_loss, 4), "val_loss": round(val["loss"], 4),
               "val_mIoU": round(val["mIoU"], 4), "val_OA": round(val["overall_accuracy"], 4),
               "lr": optimizer.param_groups[0]["lr"], "seconds": round(time.time() - t0, 1)}
        history.append(row)
        improved = val["mIoU"] > best
        if improved:
            best = val["mIoU"]
            if on_best:
                on_best(epoch, val)
        log(f"epoch {epoch:3d}/{epochs}  train {train_loss:.4f}  val {val['loss']:.4f}  "
            f"mIoU {val['mIoU']:.4f}  OA {val['overall_accuracy']:.4f}{'  *best' if improved else ''}")
    return history
