import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from ecg_trustworthy_ai.models.baseline import ECGConvBaseline
from ecg_trustworthy_ai.reproducibility import seed_everything
from ecg_trustworthy_ai.training.losses import multilabel_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/processed/smoke"))
    args = parser.parse_args()

    seed_everything(2026)
    signals = torch.randn(8, 12, 1000)
    targets = torch.randint(0, 2, (8, 5), dtype=torch.float32)
    loader = DataLoader(TensorDataset(signals, targets), batch_size=4)
    model = ECGConvBaseline(num_labels=5)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    losses = []
    model.train()
    for batch_signals, batch_targets in loader:
        optimizer.zero_grad(set_to_none=True)
        logits = model(batch_signals)
        loss = multilabel_loss(logits, batch_targets)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))

    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "pytorch_version": torch.__version__,
        "device": "cpu",
        "batches": len(loader),
        "batch_losses": losses,
        "final_loss": losses[-1],
        "output_tensor_shape": list(model(signals[:2]).shape),
    }
    with (args.output / "smoke_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
