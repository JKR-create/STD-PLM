"""Utilities for fixed complementary fusion and held-out residual calibration."""

from pathlib import Path

import numpy as np


def align_candidate_samples(
    reference_targets,
    candidate_targets,
    candidate_predicts,
    candidate_mask,
):
    """Restore sample order when independently exported caches are shuffled."""

    def sample_keys(values, full_sequence=False):
        selected = values if full_sequence else values[:, :1]
        rows = np.ascontiguousarray(selected).reshape(selected.shape[0], -1)
        return [row.tobytes() for row in rows]

    for full_sequence in (False, True):
        reference_keys = sample_keys(reference_targets, full_sequence)
        candidate_keys = sample_keys(candidate_targets, full_sequence)
        candidate_lookup = {key: index for index, key in enumerate(candidate_keys)}
        if len(candidate_lookup) != len(candidate_keys):
            continue
        try:
            order = np.asarray(
                [candidate_lookup[key] for key in reference_keys], dtype=np.int64
            )
        except KeyError:
            continue
        aligned_targets = candidate_targets[order]
        if np.array_equal(reference_targets, aligned_targets):
            return (
                aligned_targets,
                candidate_predicts[order],
                candidate_mask[order],
            )
    raise ValueError("Baseline and candidate samples cannot be aligned")


def load_pair(baseline_path: Path, candidate_path: Path):
    baseline = np.load(baseline_path)
    candidate = np.load(candidate_path)
    targets = baseline["targets"]
    mask = baseline["mask"].astype(bool)
    candidate_targets = candidate["targets"]
    candidate_predicts = candidate["predicts"]
    candidate_mask = candidate["mask"].astype(bool)
    if not np.array_equal(targets, candidate_targets):
        candidate_targets, candidate_predicts, candidate_mask = align_candidate_samples(
            targets,
            candidate_targets,
            candidate_predicts,
            candidate_mask,
        )
    if not np.array_equal(mask, candidate_mask):
        raise ValueError("Baseline and candidate masks differ")
    if baseline["predicts"].shape != candidate_predicts.shape:
        raise ValueError("Baseline and candidate prediction shapes differ")
    return targets, mask, baseline["predicts"], candidate_predicts


def metrics(predicts, targets, mask):
    error = predicts - targets
    mape_mask = mask & (targets > 1e-6)
    return {
        "mae": float(np.abs(error)[mask].mean()),
        "rmse": float(np.sqrt(np.square(error)[mask].mean())),
        "mape": float(np.abs(error[mape_mask] / targets[mape_mask]).mean()),
    }


def fuse(baseline, candidate, candidate_weight=0.5):
    if not 0.0 <= candidate_weight <= 1.0:
        raise ValueError("candidate_weight must be between zero and one")
    return baseline + candidate_weight * (candidate - baseline)


def fit_node_horizon_bias(predicts, targets, mask):
    residual = targets - predicts
    masked_residual = np.where(mask, residual, np.nan)
    bias = np.nanmedian(masked_residual, axis=0)
    return np.nan_to_num(bias, nan=0.0).astype(np.float32)
