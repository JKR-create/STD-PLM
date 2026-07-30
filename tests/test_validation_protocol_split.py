import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "code" / "STD-PLM" / "src"
sys.path.insert(0, str(ROOT))

from data.data import split_validation_set


def test_validation_split_is_chronological_and_disjoint():
    dataset = torch.utils.data.TensorDataset(torch.arange(10))

    selection, calibration = split_validation_set(dataset, 0.6)

    assert [int(selection[index][0]) for index in range(len(selection))] == list(range(6))
    assert [int(calibration[index][0]) for index in range(len(calibration))] == list(range(6, 10))


def test_full_validation_fraction_preserves_original_dataset():
    dataset = torch.utils.data.TensorDataset(torch.arange(4))

    selection, calibration = split_validation_set(dataset, 1.0)

    assert selection is dataset
    assert calibration is None


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.1])
def test_invalid_validation_fraction_is_rejected(fraction):
    dataset = torch.utils.data.TensorDataset(torch.arange(10))

    with pytest.raises(ValueError):
        split_validation_set(dataset, fraction)
