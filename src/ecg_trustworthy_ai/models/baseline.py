import torch
from torch import nn


class ECGConvBaseline(nn.Module):
    def __init__(self, num_labels: int = 5) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(12, 32, kernel_size=7, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(64, num_labels)

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        if signal.ndim != 3 or signal.shape[1] != 12:
            raise ValueError("signal must have shape (batch, 12, time)")
        features = self.features(signal).flatten(1)
        return self.head(features)
