"""Leakage-audited analysis for the strict paper protocol.

The calibration file and test file are separate raw prediction caches. The
test labels are used only once, after all calibration parameters are fixed.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from fit_validation_fusion import fit_node_horizon_bias, fuse, metrics


def load_cache(path):
    data = np.load(path)
    required = {"targets", "predicts", "mask"}
    missing = required.difference(data.files)
    if missing:
        raise ValueError(f"{path} is missing {sorted(missing)}")
    return data["targets"], data["predicts"], data["mask"]


def masked_mean(values, mask, axes):
    numerator = np.where(mask, values, 0.0).sum(axis=axes)
    denominator = mask.sum(axis=axes)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 0,
    )


def sample_mae(values, mask):
    axes = tuple(range(1, values.ndim))
    return masked_mean(np.abs(values), mask, axes)


def horizon_mae(prediction, target, mask):
    return masked_mean(np.abs(prediction - target), mask, (0, 2, 3)).tolist()


def node_mae(prediction, target, mask):
    return masked_mean(np.abs(prediction - target), mask, (0, 1, 3))


def complementarity_statistics(baseline, candidate, target, mask):
    valid = mask.astype(bool)
    baseline_error = (baseline - target)[valid]
    candidate_error = (candidate - target)[valid]
    baseline_absolute_error = np.abs(baseline_error)
    candidate_absolute_error = np.abs(candidate_error)
    return {
        "signed_error_correlation": float(
            np.corrcoef(baseline_error, candidate_error)[0, 1]
        ),
        "absolute_error_correlation": float(
            np.corrcoef(baseline_absolute_error, candidate_absolute_error)[0, 1]
        ),
        "candidate_pointwise_win_fraction": float(
            (candidate_absolute_error < baseline_absolute_error).mean()
        ),
        "opposite_signed_error_fraction": float(
            (np.sign(baseline_error) != np.sign(candidate_error)).mean()
        ),
        "mean_absolute_prediction_disagreement": float(
            np.abs(baseline - candidate)[valid].mean()
        ),
    }


def paired_statistics(baseline_error, method_error, seed=2026, samples=20000):
    gain = baseline_error - method_error
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, gain.size, size=(samples, gain.size))
    bootstrap = gain[indices].mean(axis=1)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(samples, gain.size))
    permutation = (gain[None, :] * signs).mean(axis=1)
    exceedances = int((np.abs(permutation) >= abs(gain.mean())).sum())
    return {
        "unit": "sample_window",
        "n": int(gain.size),
        "mean_gain": float(gain.mean()),
        "median_gain": float(np.median(gain)),
        "bootstrap_ci95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "permutation_p_two_sided": float((exceedances + 1) / (samples + 1)),
        "positive_gain_fraction": float((gain > 0).mean()),
        "bootstrap_samples": samples,
        "seed": seed,
    }


def temporal_block_statistics(
    baseline_error,
    method_error,
    block_size=288,
    seed=2026,
    samples=20000,
):
    """Paired inference that preserves approximately one day of dependence."""
    gain = np.asarray(baseline_error - method_error, dtype=np.float64)
    n = gain.size
    if not 1 <= block_size <= n:
        raise ValueError("block_size must be between one and the sample count")

    rng = np.random.default_rng(seed)
    blocks_per_draw = int(np.ceil(n / block_size))
    remainder = n - (blocks_per_draw - 1) * block_size
    circular = np.concatenate([gain, gain[:block_size]])
    prefix = np.concatenate([[0.0], np.cumsum(circular)])
    starts = rng.integers(0, n, size=(samples, blocks_per_draw))
    full_starts = starts[:, :-1]
    full_sums = (
        prefix[full_starts + block_size] - prefix[full_starts]
    ).sum(axis=1)
    last_starts = starts[:, -1]
    last_sums = prefix[last_starts + remainder] - prefix[last_starts]
    bootstrap = (full_sums + last_sums) / n

    complete_block_count = n // block_size
    complete_gain = gain[: complete_block_count * block_size]
    complete_block_means = complete_gain.reshape(
        complete_block_count, block_size
    ).mean(axis=1)
    if complete_block_count <= 20:
        states = np.arange(1 << complete_block_count, dtype=np.uint32)[:, None]
        bits = (states >> np.arange(complete_block_count, dtype=np.uint32)) & 1
        signs = bits.astype(np.float64) * 2.0 - 1.0
        null_distribution = (signs * complete_block_means).mean(axis=1)
        observed = complete_block_means.mean()
        p_value = float(
            (np.abs(null_distribution) >= abs(observed) - 1e-15).mean()
        )
        sign_flip_mode = "exact"
    else:
        signs = rng.choice(
            np.array([-1.0, 1.0]), size=(samples, complete_block_count)
        )
        null_distribution = (signs * complete_block_means).mean(axis=1)
        observed = complete_block_means.mean()
        exceedances = int(
            (np.abs(null_distribution) >= abs(observed) - 1e-15).sum()
        )
        p_value = float((exceedances + 1) / (samples + 1))
        sign_flip_mode = "monte_carlo"

    return {
        "unit": "circular_moving_time_block",
        "n_windows": int(n),
        "block_size_windows": int(block_size),
        "approximately_hours_per_block": float(block_size * 5 / 60),
        "bootstrap_effective_blocks": int(blocks_per_draw),
        "sign_flip_complete_blocks": int(complete_block_count),
        "sign_flip_windows_used": int(complete_gain.size),
        "mean_gain": float(gain.mean()),
        "bootstrap_ci95": [
            float(np.quantile(bootstrap, 0.025)),
            float(np.quantile(bootstrap, 0.975)),
        ],
        "block_sign_flip_p_two_sided": p_value,
        "sign_flip_mode": sign_flip_mode,
        "positive_complete_block_fraction": float(
            (complete_block_means > 0).mean()
        ),
        "bootstrap_samples": int(samples),
        "seed": int(seed),
    }


def analyze(calibration_baseline, calibration_candidate, test_baseline, test_candidate):
    cal_y, cal_base, cal_mask = load_cache(calibration_baseline)
    cal_y2, cal_candidate, cal_mask2 = load_cache(calibration_candidate)
    test_y, test_base, test_mask = load_cache(test_baseline)
    test_y2, test_candidate, test_mask2 = load_cache(test_candidate)
    for name, left, right in (
        ("calibration targets", cal_y, cal_y2),
        ("calibration masks", cal_mask, cal_mask2),
        ("test targets", test_y, test_y2),
        ("test masks", test_mask, test_mask2),
    ):
        if left.shape != right.shape or not np.array_equal(left, right):
            raise ValueError(f"paired {name} do not match")

    weight = 0.5
    cal_fused = fuse(cal_base, cal_candidate, weight)
    test_fused = fuse(test_base, test_candidate, weight)
    bias = fit_node_horizon_bias(cal_fused, cal_y, cal_mask)
    test_calibrated = test_fused + bias
    baseline_error = sample_mae(test_base - test_y, test_mask)
    method_error = sample_mae(test_calibrated - test_y, test_mask)
    node_gain = node_mae(test_base, test_y, test_mask) - node_mae(
        test_calibrated, test_y, test_mask
    )
    valid_node_gain = node_gain[np.isfinite(node_gain)]
    return {
        "protocol": {
            "calibration_samples": int(cal_y.shape[0]),
            "test_samples": int(test_y.shape[0]),
            "calibration_file_is_separate": True,
            "test_used_for_calibration": False,
            "fusion_weight": weight,
            "calibration_estimator": "node_horizon_median_residual",
        },
        "metrics": {
            "baseline": metrics(test_base, test_y, test_mask),
            "candidate": metrics(test_candidate, test_y, test_mask),
            "fixed_fusion": metrics(test_fused, test_y, test_mask),
            "calibrated_method": metrics(test_calibrated, test_y, test_mask),
        },
        "horizon_mae": {
            "baseline": horizon_mae(test_base, test_y, test_mask),
            "calibrated_method": horizon_mae(test_calibrated, test_y, test_mask),
        },
        "complementarity": complementarity_statistics(
            test_base, test_candidate, test_y, test_mask
        ),
        "node_analysis": {
            "valid_nodes": int(valid_node_gain.size),
            "improved_nodes": int((valid_node_gain > 0).sum()),
            "improved_fraction": float((valid_node_gain > 0).mean()),
            "mean_gain": float(valid_node_gain.mean()),
            "median_gain": float(np.median(valid_node_gain)),
            "largest_gain": float(valid_node_gain.max()),
            "largest_degradation": float(valid_node_gain.min()),
        },
        "statistics": paired_statistics(baseline_error, method_error),
        "temporal_block_statistics": temporal_block_statistics(
            baseline_error, method_error
        ),
        "calibration_bias": {
            "mean": float(bias.mean()),
            "mean_absolute": float(np.abs(bias).mean()),
            "maximum_absolute": float(np.abs(bias).max()),
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--calibration-baseline", type=Path, required=True)
    parser.add_argument("--calibration-candidate", type=Path, required=True)
    parser.add_argument("--test-baseline", type=Path, required=True)
    parser.add_argument("--test-candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = {"dataset": args.dataset, **analyze(
        args.calibration_baseline,
        args.calibration_candidate,
        args.test_baseline,
        args.test_candidate,
    )}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
