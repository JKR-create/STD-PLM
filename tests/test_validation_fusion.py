import sys
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code" / "STD-PLM"))

from fit_validation_fusion import (
    align_candidate_samples,
    fit_node_horizon_bias,
    fuse,
)


def test_fixed_fusion_uses_candidate_weight():
    baseline = np.zeros((3, 2, 1, 1), dtype=np.float32)
    candidate = np.full_like(baseline, 4.0)

    prediction = fuse(baseline, candidate, candidate_weight=0.5)

    assert np.allclose(prediction, 2.0)


def test_candidate_predictions_are_reordered_with_shuffled_targets():
    targets = np.arange(24, dtype=np.float32).reshape(3, 2, 2, 2)
    predicts = targets + 100
    mask = np.ones_like(targets, dtype=bool)
    permutation = [2, 0, 1]

    aligned_targets, aligned_predicts, aligned_mask = align_candidate_samples(
        targets,
        targets[permutation],
        predicts[permutation],
        mask[permutation],
    )

    assert np.array_equal(aligned_targets, targets)
    assert np.array_equal(aligned_predicts, predicts)
    assert np.array_equal(aligned_mask, mask)


def test_node_horizon_bias_removes_systematic_residual_median():
    predicts = np.zeros((4, 2, 2, 1), dtype=np.float32)
    expected_bias = np.array(
        [[[1.0], [-2.0]], [[3.0], [0.5]]], dtype=np.float32
    )
    targets = predicts + expected_bias
    mask = np.ones_like(targets, dtype=bool)

    bias = fit_node_horizon_bias(predicts, targets, mask)

    assert np.allclose(bias, expected_bias)
    assert np.allclose(predicts + bias, targets)
