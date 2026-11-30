import torch
from torch import nn


def multilabel_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    if logits.shape != targets.shape:
        raise ValueError("logits and targets must have matching shapes")
    return nn.functional.binary_cross_entropy_with_logits(logits, targets)
