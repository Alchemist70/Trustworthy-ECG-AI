from typing import Callable

import torch
from torch import nn
from torch.utils.data import DataLoader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    pos_weight: torch.Tensor | None = None,
    on_optimizer_step: Callable[[], None] | None = None,
) -> float:
    model.train()
    running_loss = 0.0
    num_examples = 0
    for signals, targets in loader:
        signals = signals.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(signals)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, targets, pos_weight=pos_weight
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("training loss became non-finite")
        loss.backward()
        optimizer.step()
        if on_optimizer_step is not None:
            on_optimizer_step()
        batch_size = targets.shape[0]
        running_loss += float(loss.item()) * batch_size
        num_examples += batch_size
    if num_examples == 0:
        raise ValueError("training loader contains no batches")
    return running_loss / num_examples
