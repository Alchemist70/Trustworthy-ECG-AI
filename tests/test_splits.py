import pandas as pd
import pytest

from src.ecg_trustworthy_ai.data.splits import (
    patient_level_partition,
)


def test_patient_level_partition_has_no_overlap() -> None:
    metadata = pd.DataFrame({
        "patient_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        "strat_fold": list(range(1, 11)),
    })
    partition = patient_level_partition(metadata)
    assert len(partition.train) == 8
    assert len(partition.calibration) == 1
    assert len(partition.test) == 1


def test_patient_overlap_is_rejected() -> None:
    metadata = pd.DataFrame({
        "patient_id": [1, 2, 3, 4, 5, 6, 7, 8, 9, 1],
        "strat_fold": list(range(1, 11)),
    })
    with pytest.raises(ValueError, match="patient leakage"):
        patient_level_partition(metadata)
