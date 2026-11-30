import numpy as np
import pytest

from ecg_trustworthy_ai.evaluation.metrics import multilabel_metrics
from ecg_trustworthy_ai.data.preprocessing_standardizer import LeadwiseStandardizer
from ecg_trustworthy_ai.training.train import train_one_epoch


def test_streaming_standardizer_matches_combined_training_records() -> None:
    records = [
        np.full((12, 3), 1.0, dtype=np.float32),
        np.full((12, 2), 3.0, dtype=np.float32),
    ]
    standardizer = LeadwiseStandardizer.fit_from_records(iter(records))
    assert standardizer.mean[0] == pytest.approx(1.8)
    assert standardizer.std[0] == pytest.approx(0.9797959)


def test_metrics_mark_undefined_class_metrics_explicitly() -> None:
    targets = np.array([[0, 0], [0, 1], [0, 0]])
    probabilities = np.array([[0.1, 0.2], [0.2, 0.8], [0.3, 0.4]])

    metrics = multilabel_metrics(targets, probabilities, ["absent", "present"])

    assert metrics.per_label_auroc["absent"] is None
    assert metrics.per_label_average_precision["absent"] is None
    assert metrics.per_label_auroc["present"] == pytest.approx(1.0)
    assert metrics.per_label_average_precision["present"] == pytest.approx(1.0)
    assert metrics.per_label_threshold_metrics["present"]["recall"] == pytest.approx(1.0)
    assert metrics.macro_auroc == pytest.approx(1.0)


def test_metrics_reject_non_binary_targets_and_invalid_threshold() -> None:
    with pytest.raises(ValueError, match="binary"):
        multilabel_metrics(
            np.array([[0, 2]]),
            np.array([[0.1, 0.9]]),
            ["A", "B"],
        )
    with pytest.raises(ValueError, match="threshold"):
        multilabel_metrics(
            np.array([[0, 1]]),
            np.array([[0.1, 0.9]]),
            ["A", "B"],
            threshold=1.1,
        )


def test_training_epoch_applies_class_weights_and_counts_optimizer_steps() -> None:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    model = nn.Linear(2, 2)
    loader = DataLoader(
        TensorDataset(
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
            torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        ),
        batch_size=2,
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    steps = 0

    def count_step() -> None:
        nonlocal steps
        steps += 1

    loss = train_one_epoch(
        model,
        loader,
        optimizer,
        torch.device("cpu"),
        pos_weight=torch.tensor([2.0, 1.0]),
        on_optimizer_step=count_step,
    )

    assert np.isfinite(loss)
    assert steps == 2


def test_waveform_cache_resumes_a_verified_partial_prefix(tmp_path) -> None:
    import torch

    from ecg_trustworthy_ai.training.experiment import _cache_recordings

    class Source:
        def __len__(self) -> int:
            return 4

        def __getitem__(self, index: int):
            return torch.full((12, 1000), float(index + 1)), torch.zeros(5)

    cache_path = tmp_path / "train.npy"
    cache = np.lib.format.open_memmap(
        cache_path,
        mode="w+",
        dtype=np.float32,
        shape=(4, 12, 1000),
    )
    cache[0] = 1.0
    cache[1] = 2.0
    cache.flush()
    cache._mmap.close()

    _cache_recordings(Source(), cache_path, workers=2)

    result = np.load(cache_path, mmap_mode="r")
    np.testing.assert_array_equal(result[:, 0, 0], [1.0, 2.0, 3.0, 4.0])
    progress = __import__("json").loads(
        cache_path.with_suffix(".progress.json").read_text(encoding="utf-8")
    )
    assert progress["completed_records"] == 4
    assert progress["total_records"] == 4
    assert progress["record_ids_sha256"]
