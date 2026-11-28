"""Cross-entropy (as in the labs) + Dice. Dice is added because classes are
imbalanced (little water, lots of bare land): CE alone lets rare classes be ignored."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class DiceCELoss(nn.Module):
    def __init__(self, n_classes: int, ignore_index: int = 255, dice_weight: float = 1.0,
                 class_weights: torch.Tensor | None = None, eps: float = 1.0):
        super().__init__()
        self.n = n_classes
        self.ignore = ignore_index
        self.dice_weight = dice_weight
        self.eps = eps
        self.register_buffer("class_weights", class_weights if class_weights is not None else None)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        valid = target != self.ignore
        if not valid.any():
            return logits.sum() * 0.0
        ce = F.cross_entropy(logits, target, weight=self.class_weights, ignore_index=self.ignore)
        if self.dice_weight == 0:
            return ce

        probs = logits.softmax(dim=1)
        t = target.clone()
        t[~valid] = 0
        onehot = F.one_hot(t, self.n).permute(0, 3, 1, 2).float()
        m = valid.unsqueeze(1).float()
        probs, onehot = probs * m, onehot * m
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        denom = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.eps) / (denom + self.eps)
        present = onehot.sum(dims) > 0  # only classes present in the batch
        dice_loss = 1 - dice[present].mean()
        return ce + self.dice_weight * dice_loss
