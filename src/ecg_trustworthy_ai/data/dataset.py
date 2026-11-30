from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

PTBXL_LEAD_NAMES = (
    "I", "II", "III", "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)


class PTBXLDataset:
    def __init__(
        self,
        metadata: pd.DataFrame,
        root: Path,
        targets: np.ndarray,
        sampling_rate: int = 100,
        standardizer: Optional["LeadwiseStandardizer"] = None,
    ) -> None:
        if sampling_rate not in (100, 500):
            raise ValueError("sampling_rate must be 100 or 500")
        if targets.shape[0] != len(metadata):
            raise ValueError("targets and metadata must have equal lengths")
        self.metadata = metadata.copy()
        self.root = root
        self.targets = targets
        self.sampling_rate = sampling_rate
        self.standardizer = standardizer

    def __len__(self) -> int:
        return len(self.metadata)

    def __getitem__(self, index: int):
        try:
            import torch
            import wfdb
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch and wfdb are required to read PTB-XL waveforms"
            ) from exc

        ecg_id = int(self.metadata.iloc[index].name)
        relative_path = str(self.metadata.iloc[index]["filename_lr" if self.sampling_rate == 100 else "filename_hr"])
        record = wfdb.rdrecord(str(self.root / relative_path))
        signal = np.asarray(record.p_signal, dtype=np.float32)
        if not np.isfinite(signal).all():
            raise ValueError(f"recording ecg_id {ecg_id} contains NaN or infinite values")
        if tuple(record.sig_name) != PTBXL_LEAD_NAMES:
            raise ValueError(
                f"unexpected lead order for ecg_id {ecg_id}: {record.sig_name}"
            )
        if abs(float(record.fs) - float(self.sampling_rate)) > 1e-6:
            raise ValueError(
                f"unexpected sampling frequency for ecg_id {ecg_id}: {record.fs}"
            )
        if signal.shape != (1000, 12) and self.sampling_rate == 100:
            raise ValueError(f"unexpected 100 Hz waveform shape for ecg_id {ecg_id}: {signal.shape}")
        if signal.shape != (5000, 12) and self.sampling_rate == 500:
            raise ValueError(f"unexpected 500 Hz waveform shape for ecg_id {ecg_id}: {signal.shape}")

        if self.standardizer is not None:
            signal = self.standardizer.transform(signal)

        return torch.from_numpy(signal.transpose(1, 0).copy()), torch.from_numpy(
            self.targets[index].astype(np.float32)
        )
