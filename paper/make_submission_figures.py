"""Generate submission figures and traceable source data for MCC-STD.

All visual output is generated with Python/Matplotlib from strict experiment
caches. No values are manually copied into the plots.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"
plt.rcParams["pdf.fonttype"] = 42


ROOT = Path(__file__).resolve().parents[1]
PAPER_DIR = ROOT / "paper"
CODE_DIR = ROOT / "code" / "STD-PLM"
FIGURE_DIR = PAPER_DIR / "figures"
SOURCE_DIR = PAPER_DIR / "figure_source_data"

COLORS = {
    "baseline": "#3F4A64",
    "candidate": "#7893B8",
    "fusion": "#3F8F87",
    "full": "#B24C49",
    "positive": "#2F855A",
    "negative": "#C44E52",
    "neutral": "#8A8F98",
    "light": "#E7E9ED",
    "ink": "#252A34",
    "grid": "#D9DDE3",
    "calibration": "#D39B3B",
}

RUNS = {
    "PeMS04": {
        "baseline": "20260728_142149_paper_strict_PEMS04_baseline_seed2026_huG7P3",
        "candidate": "20260728_175947_paper_strict_PEMS04_multiscale_seed2026_huG7P3",
    },
    "PeMS08": {
        "baseline": "20260727_153437_paper_strict_PEMS08_baseline_seed2026_huG7P3",
        "candidate": "20260728_091930_paper_strict_PEMS08_multiscale_seed2026_huG7P3",
    },
}


def apply_style() -> None:
    mpl.rcParams.update(
        {
            "font.size": 7.2,
            "axes.titlesize": 8.2,
            "axes.labelsize": 7.4,
            "xtick.labelsize": 6.7,
            "ytick.labelsize": 6.7,
            "legend.fontsize": 6.6,
            "axes.linewidth": 0.75,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": COLORS["ink"],
            "axes.labelcolor": COLORS["ink"],
            "xtick.color": COLORS["ink"],
            "ytick.color": COLORS["ink"],
            "text.color": COLORS["ink"],
            "legend.frameon": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def add_panel_label(ax, label: str, x: float = -0.12, y: float = 1.06) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        fontsize=8.5,
        fontweight="bold",
        va="top",
        ha="left",
    )


def save_figure(fig, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    svg_path = FIGURE_DIR / f"{stem}.svg"
    tiff_path = FIGURE_DIR / f"{stem}.tiff"
    fig.savefig(svg_path, bbox_inches="tight")
    fig.savefig(FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(
        tiff_path,
        dpi=600,
        bbox_inches="tight",
        pil_kwargs={"compression": "tiff_lzw"},
    )
    fig.savefig(FIGURE_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    svg_text = svg_path.read_text(encoding="utf-8")
    svg_path.write_text(
        "\n".join(line.rstrip() for line in svg_text.splitlines()) + "\n",
        encoding="utf-8",
    )
    with Image.open(tiff_path) as image:
        rgba = image.convert("RGBA")
        rgb = Image.new("RGB", rgba.size, "white")
        rgb.paste(rgba, mask=rgba.getchannel("A"))
        rgb.save(tiff_path, compression="tiff_lzw", dpi=(600, 600))


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_npz(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return (
            data["targets"].copy(),
            data["predicts"].copy(),
            data["mask"].astype(bool).copy(),
        )


def masked_mean(values: np.ndarray, mask: np.ndarray, axes) -> np.ndarray:
    numerator = np.where(mask, values, 0.0).sum(axis=axes)
    denominator = mask.sum(axis=axes)
    return np.divide(
        numerator,
        denominator,
        out=np.full_like(numerator, np.nan, dtype=np.float64),
        where=denominator > 0,
    )


def reconstruct_dataset(dataset: str) -> dict:
    run = RUNS[dataset]
    base_dir = CODE_DIR / "logs" / run["baseline"]
    candidate_dir = CODE_DIR / "logs" / run["candidate"]
    cal_y, cal_base, cal_mask = load_npz(base_dir / "calibration.npz")
    cal_y2, cal_candidate, cal_mask2 = load_npz(candidate_dir / "calibration.npz")
    test_y, test_base, test_mask = load_npz(base_dir / "test.npz")
    test_y2, test_candidate, test_mask2 = load_npz(candidate_dir / "test.npz")
    for left, right, name in (
        (cal_y, cal_y2, "calibration targets"),
        (cal_mask, cal_mask2, "calibration masks"),
        (test_y, test_y2, "test targets"),
        (test_mask, test_mask2, "test masks"),
    ):
        if left.shape != right.shape or not np.array_equal(left, right):
            raise ValueError(f"{dataset}: paired {name} do not match")

    cal_fused = 0.5 * (cal_base + cal_candidate)
    residual = np.where(cal_mask, cal_y - cal_fused, np.nan)
    bias = np.nanmedian(residual, axis=0, keepdims=True)
    bias = np.nan_to_num(bias, nan=0.0)
    test_fused = 0.5 * (test_base + test_candidate)
    test_full = test_fused + bias

    base_abs = np.abs(test_base - test_y)
    full_abs = np.abs(test_full - test_y)
    node_base = masked_mean(base_abs, test_mask, (0, 1, 3))
    node_full = masked_mean(full_abs, test_mask, (0, 1, 3))
    horizon_base = masked_mean(base_abs, test_mask, (0, 2, 3))
    horizon_full = masked_mean(full_abs, test_mask, (0, 2, 3))
    window_base = masked_mean(base_abs, test_mask, (1, 2, 3))
    window_full = masked_mean(full_abs, test_mask, (1, 2, 3))

    analysis_path = CODE_DIR / "results" / f"strict_paper_analysis_{dataset.lower()}.json"
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    efficiency_path = CODE_DIR / "results" / f"efficiency_statistics_{dataset.lower()}.json"
    efficiency = json.loads(efficiency_path.read_text(encoding="utf-8"))
    return {
        "analysis": analysis,
        "efficiency": efficiency,
        "node_gain": node_base - node_full,
        "horizon_gain": horizon_base - horizon_full,
        "window_gain": window_base - window_full,
    }


def rounded_box(
    ax,
    xy,
    width,
    height,
    text,
    facecolor,
    edgecolor,
    fontsize=7.0,
    fontweight="normal",
    textcolor=None,
    linewidth=0.9,
):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.018,rounding_size=0.025",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=fontweight,
        color=textcolor or COLORS["ink"],
        linespacing=1.25,
    )
    return patch


def arrow(ax, start, end, color=None, linewidth=1.0, mutation_scale=9):
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=mutation_scale,
            linewidth=linewidth,
            color=color or COLORS["neutral"],
            shrinkA=1.5,
            shrinkB=1.5,
        )
    )


def make_framework_figure() -> None:
    fig = plt.figure(figsize=(7.20, 4.05))
    gs = fig.add_gridspec(2, 1, height_ratios=[2.25, 1.0], hspace=0.22)
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 1.02, "a", fontsize=8.5, fontweight="bold", va="top")

    rounded_box(
        ax,
        (0.015, 0.37),
        0.13,
        0.25,
        "Historical flow\n+ road graph",
        "#F2F3F5",
        COLORS["neutral"],
        fontweight="bold",
    )

    rounded_box(
        ax,
        (0.205, 0.64),
        0.22,
        0.24,
        "Strict STD-PLM\nSpatial/temporal tokens\nGPT-2 + LoRA",
        "#E5E8EF",
        COLORS["baseline"],
        fontweight="bold",
    )
    rounded_box(
        ax,
        (0.205, 0.12),
        0.22,
        0.34,
        "Multiscale candidate\nAdaptive node-time token\n3/6/12-step statistics\nResidual decoder",
        "#E8EEF6",
        COLORS["candidate"],
        fontweight="bold",
    )
    ax.text(
        0.315,
        0.515,
        "independent training",
        ha="center",
        va="center",
        fontsize=6.3,
        color=COLORS["neutral"],
    )

    rounded_box(
        ax,
        (0.49, 0.38),
        0.145,
        0.24,
        "Fixed fusion\n0.5 / 0.5",
        "#E4F0EE",
        COLORS["fusion"],
        fontweight="bold",
    )
    rounded_box(
        ax,
        (0.69, 0.38),
        0.17,
        0.24,
        "Node-horizon\nmedian residual\ncalibration",
        "#F7EEDC",
        COLORS["calibration"],
        fontweight="bold",
    )
    rounded_box(
        ax,
        (0.91, 0.38),
        0.075,
        0.24,
        "Final\nforecast",
        "#F2E5E4",
        COLORS["full"],
        fontweight="bold",
    )

    arrow(ax, (0.145, 0.50), (0.205, 0.76))
    arrow(ax, (0.145, 0.50), (0.205, 0.29))
    arrow(ax, (0.425, 0.76), (0.49, 0.55), COLORS["baseline"])
    arrow(ax, (0.425, 0.29), (0.49, 0.45), COLORS["candidate"])
    arrow(ax, (0.635, 0.50), (0.69, 0.50), COLORS["fusion"])
    arrow(ax, (0.86, 0.50), (0.91, 0.50), COLORS["full"])
    ax.text(
        0.775,
        0.30,
        "bias fitted before test",
        fontsize=6.2,
        ha="center",
        color=COLORS["calibration"],
    )
    arrow(ax, (0.775, 0.36), (0.775, 0.38), COLORS["calibration"], mutation_scale=7)

    ax2 = fig.add_subplot(gs[1])
    ax2.set_xlim(0, 1)
    ax2.set_ylim(0, 1)
    ax2.axis("off")
    ax2.text(0.0, 1.02, "b", fontsize=8.5, fontweight="bold", va="top")
    segments = [
        (0.03, 0.60, "Training\nModel fitting", COLORS["baseline"]),
        (0.63, 0.10, "Model selection\nEarly stopping", COLORS["candidate"]),
        (0.73, 0.10, "Calibration\nMedian bias", COLORS["calibration"]),
        (0.83, 0.17, "Test\nFinal evaluation", COLORS["full"]),
    ]
    y, height = 0.38, 0.28
    for x, width, label, color in segments:
        ax2.add_patch(
            Rectangle(
                (x, y),
                width,
                height,
                facecolor=mpl.colors.to_rgba(color, 0.17),
                edgecolor=color,
                linewidth=0.9,
            )
        )
        ax2.text(
            x + width / 2,
            y + height / 2,
            label,
            ha="center",
            va="center",
            fontweight="bold",
            fontsize=5.8 if width <= 0.10 else 6.5,
            linespacing=1.15,
        )
    for x, label in ((0.03, "0%"), (0.63, "60%"), (0.73, "70%"), (0.83, "80%"), (1.0, "100%")):
        ax2.text(x, 0.25, label, ha="center", va="top", fontsize=6.1)
    ax2.text(
        0.515,
        0.82,
        "Chronological split; labels never flow backward",
        ha="center",
        va="center",
        fontsize=7.2,
        fontweight="bold",
    )
    arrow(ax2, (0.08, 0.14), (0.95, 0.14), COLORS["neutral"], mutation_scale=8)
    fig.subplots_adjust(left=0.025, right=0.985, top=0.96, bottom=0.06)
    save_figure(fig, "fig1_mcc_std_framework")


def make_performance_figure(data: dict[str, dict]) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.20, 4.95))
    ax_a, ax_b, ax_c, ax_d = axes.flat
    datasets = ["PeMS04", "PeMS08"]

    component_rows = []
    methods = ["candidate", "fixed_fusion", "calibrated_method"]
    method_labels = ["Candidate", "Fixed fusion", "MCC-STD"]
    method_colors = [COLORS["candidate"], COLORS["fusion"], COLORS["full"]]
    x = np.arange(len(datasets))
    width = 0.22
    for index, (method, label, color) in enumerate(
        zip(methods, method_labels, method_colors)
    ):
        values = []
        for dataset in datasets:
            metrics = data[dataset]["analysis"]["metrics"]
            gain = metrics["baseline"]["mae"] - metrics[method]["mae"]
            values.append(gain)
            component_rows.append(
                {"dataset": dataset, "method": label, "mae_gain": f"{gain:.8f}"}
            )
        offset = (index - 1) * width
        bars = ax_a.bar(x + offset, values, width, label=label, color=color, zorder=3)
        for bar, value in zip(bars, values):
            va = "bottom" if value >= 0 else "top"
            offset_y = 0.008 if value >= 0 else -0.008
            ax_a.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset_y,
                f"{value:+.3f}",
                ha="center",
                va=va,
                fontsize=5.8,
            )
    ax_a.axhline(0, color=COLORS["ink"], linewidth=0.8)
    ax_a.set_xticks(x, datasets)
    ax_a.set_ylabel("MAE gain vs. baseline")
    ax_a.set_title("Component-level effect", loc="left", fontweight="bold")
    ax_a.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    ax_a.grid(axis="y", color=COLORS["grid"], linewidth=0.45, zorder=0)
    add_panel_label(ax_a, "a")

    horizon_rows = []
    horizons = np.arange(1, 13)
    for dataset, color, marker in (
        ("PeMS04", COLORS["full"], "o"),
        ("PeMS08", COLORS["fusion"], "s"),
    ):
        gains = data[dataset]["horizon_gain"]
        ax_b.plot(
            horizons,
            gains,
            marker=marker,
            markersize=3.2,
            linewidth=1.5,
            color=color,
            label=dataset,
        )
        for horizon, gain in zip(horizons, gains):
            horizon_rows.append(
                {
                    "dataset": dataset,
                    "horizon": int(horizon),
                    "mae_gain": f"{gain:.8f}",
                }
            )
    ax_b.set_xticks([1, 3, 6, 9, 12])
    ax_b.set_xlabel("Forecast horizon (5-min steps)")
    ax_b.set_ylabel("MAE gain vs. baseline")
    ax_b.set_title("Gain increases with horizon", loc="left", fontweight="bold")
    ax_b.legend(loc="upper left")
    ax_b.grid(color=COLORS["grid"], linewidth=0.45)
    add_panel_label(ax_b, "b")

    complementarity_rows = []
    categories = ["Pointwise win", "Opposite sign", "Error correlation"]
    category_keys = [
        "candidate_pointwise_win_fraction",
        "opposite_signed_error_fraction",
        "signed_error_correlation",
    ]
    x_c = np.arange(len(categories))
    for idx, (dataset, color) in enumerate(
        (("PeMS04", COLORS["baseline"]), ("PeMS08", COLORS["candidate"]))
    ):
        comp = data[dataset]["analysis"]["complementarity"]
        values = [comp[key] for key in category_keys]
        ax_c.bar(
            x_c + (idx - 0.5) * 0.34,
            values,
            0.34,
            color=color,
            label=dataset,
            zorder=3,
        )
        for category, value in zip(categories, values):
            complementarity_rows.append(
                {"dataset": dataset, "measure": category, "value": f"{value:.8f}"}
            )
    ax_c.set_xticks(x_c, ["Candidate\nwin rate", "Opposite\nerror sign", "Signed error\ncorrelation"])
    ax_c.set_ylim(0, 1.05)
    ax_c.set_ylabel("Fraction / correlation")
    ax_c.set_title("High but imperfect agreement", loc="left", fontweight="bold")
    ax_c.legend(loc="upper center", ncols=2)
    ax_c.grid(axis="y", color=COLORS["grid"], linewidth=0.45, zorder=0)
    add_panel_label(ax_c, "c")

    decomposition_rows = []
    fusion_gain = []
    calibration_gain = []
    for dataset in datasets:
        metrics = data[dataset]["analysis"]["metrics"]
        fusion = metrics["baseline"]["mae"] - metrics["fixed_fusion"]["mae"]
        calibration = metrics["fixed_fusion"]["mae"] - metrics["calibrated_method"]["mae"]
        fusion_gain.append(fusion)
        calibration_gain.append(calibration)
        decomposition_rows.extend(
            [
                {"dataset": dataset, "source": "Fixed fusion", "mae_gain": f"{fusion:.8f}"},
                {
                    "dataset": dataset,
                    "source": "Calibration",
                    "mae_gain": f"{calibration:.8f}",
                },
            ]
        )
    ax_d.bar(x, fusion_gain, 0.52, color=COLORS["fusion"], label="Fixed fusion", zorder=3)
    ax_d.bar(
        x,
        calibration_gain,
        0.52,
        bottom=fusion_gain,
        color=COLORS["calibration"],
        label="Calibration",
        zorder=3,
    )
    for i, (fusion, calibration) in enumerate(zip(fusion_gain, calibration_gain)):
        ax_d.text(i, fusion / 2, f"{fusion:.3f}", ha="center", va="center", fontsize=6.0, color="white")
        ax_d.text(
            i,
            fusion + calibration + 0.008,
            f"total {fusion + calibration:.3f}",
            ha="center",
            va="bottom",
            fontsize=6.0,
            fontweight="bold",
        )
    ax_d.set_xticks(x, datasets)
    ax_d.set_ylabel("MAE gain vs. baseline")
    ax_d.set_title("Fusion provides the primary gain", loc="left", fontweight="bold")
    ax_d.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.17),
        ncols=2,
    )
    ax_d.grid(axis="y", color=COLORS["grid"], linewidth=0.45, zorder=0)
    add_panel_label(ax_d, "d")

    fig.subplots_adjust(left=0.085, right=0.98, top=0.94, bottom=0.12, hspace=0.48, wspace=0.30)
    save_figure(fig, "fig2_complementarity_performance")
    write_csv(
        SOURCE_DIR / "fig2a_component_mae_gain.csv",
        ["dataset", "method", "mae_gain"],
        component_rows,
    )
    write_csv(
        SOURCE_DIR / "fig2b_horizon_mae_gain.csv",
        ["dataset", "horizon", "mae_gain"],
        horizon_rows,
    )
    write_csv(
        SOURCE_DIR / "fig2c_complementarity.csv",
        ["dataset", "measure", "value"],
        complementarity_rows,
    )
    write_csv(
        SOURCE_DIR / "fig2d_gain_decomposition.csv",
        ["dataset", "source", "mae_gain"],
        decomposition_rows,
    )


def make_robustness_figure(data: dict[str, dict]) -> None:
    fig = plt.figure(figsize=(7.20, 4.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0], hspace=0.48, wspace=0.30)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    node_rows = []
    offset = 0
    tick_positions = []
    tick_labels = []
    for dataset in ("PeMS04", "PeMS08"):
        gains = np.sort(data[dataset]["node_gain"])[::-1]
        indices = np.arange(gains.size) + offset
        colors = np.where(gains >= 0, COLORS["positive"], COLORS["negative"])
        ax_a.bar(indices, gains, width=1.0, color=colors, linewidth=0)
        tick_positions.append(offset + (gains.size - 1) / 2)
        tick_labels.append(f"{dataset}\n(n={gains.size} sensors)")
        for rank, gain in enumerate(gains, start=1):
            node_rows.append(
                {
                    "dataset": dataset,
                    "rank_by_gain": rank,
                    "mae_gain": f"{gain:.8f}",
                }
            )
        offset += gains.size + 16
    ax_a.axhline(0, color=COLORS["ink"], linewidth=0.8)
    ax_a.set_xticks(tick_positions, tick_labels)
    ax_a.set_ylabel("Node-level MAE gain")
    ax_a.set_title("Most sensors improve, but negative cases remain visible", loc="left", fontweight="bold")
    ax_a.text(
        0.99,
        0.94,
        "93.49% improved (PeMS04)\n79.41% improved (PeMS08)",
        transform=ax_a.transAxes,
        ha="right",
        va="top",
        fontsize=6.5,
    )
    ax_a.grid(axis="y", color=COLORS["grid"], linewidth=0.45)
    add_panel_label(ax_a, "a", x=-0.055)

    block_rows = []
    positions = np.array([0, 1])
    for pos, dataset, color in zip(
        positions,
        ("PeMS04", "PeMS08"),
        (COLORS["full"], COLORS["fusion"]),
    ):
        gain = data[dataset]["window_gain"]
        block_size = 288
        complete = gain[: (gain.size // block_size) * block_size]
        block_means = complete.reshape(-1, block_size).mean(axis=1)
        jitter = np.linspace(-0.08, 0.08, block_means.size)
        ax_b.scatter(
            np.full(block_means.size, pos) + jitter,
            block_means,
            s=13,
            color=color,
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )
        stats = data[dataset]["analysis"]["temporal_block_statistics"]
        mean = stats["mean_gain"]
        low, high = stats["bootstrap_ci95"]
        ax_b.errorbar(
            pos,
            mean,
            yerr=[[mean - low], [high - mean]],
            fmt="D",
            color=COLORS["ink"],
            markerfacecolor="white",
            markersize=4.5,
            capsize=3,
            linewidth=1.0,
            zorder=4,
        )
        for index, value in enumerate(block_means, start=1):
            block_rows.append(
                {
                    "dataset": dataset,
                    "complete_block": index,
                    "block_size_windows": block_size,
                    "mean_mae_gain": f"{value:.8f}",
                }
            )
    ax_b.axhline(0, color=COLORS["ink"], linewidth=0.8)
    ax_b.set_xticks(positions, ["PeMS04", "PeMS08"])
    ax_b.set_ylabel("MAE gain per ~24 h block")
    ax_b.set_title("All complete time blocks are positive", loc="left", fontweight="bold")
    ax_b.grid(axis="y", color=COLORS["grid"], linewidth=0.45)
    add_panel_label(ax_b, "b")

    efficiency_rows = []
    labels = ["Baseline", "Candidate"]
    x_eff = np.arange(len(labels))
    width = 0.34
    for idx, (dataset, color) in enumerate(
        (("PeMS04", COLORS["baseline"]), ("PeMS08", COLORS["candidate"]))
    ):
        runtime = data[dataset]["efficiency"]["runtime_benchmarks"]
        latencies = [entry["mean_batch_latency_ms"] for entry in runtime]
        ax_c.bar(
            x_eff + (idx - 0.5) * width,
            latencies,
            width,
            color=color,
            label=dataset,
            zorder=3,
        )
        for model_label, entry in zip(labels, runtime):
            efficiency_rows.append(
                {
                    "dataset": dataset,
                    "model": model_label,
                    "mean_batch_latency_ms": f"{entry['mean_batch_latency_ms']:.8f}",
                    "peak_cuda_memory_mb": f"{entry['peak_cuda_memory_mb']:.8f}",
                }
            )
    ax_c.set_xticks(x_eff, labels)
    ax_c.set_ylabel("Single-model batch latency (ms)")
    ax_c.set_title("Accuracy requires a second PLM forward", loc="left", fontweight="bold")
    ax_c.set_ylim(0, 110)
    ax_c.legend(loc="upper left", ncols=2)
    ax_c.grid(axis="y", color=COLORS["grid"], linewidth=0.45, zorder=0)
    add_panel_label(ax_c, "c")

    fig.subplots_adjust(left=0.085, right=0.98, top=0.94, bottom=0.10)
    save_figure(fig, "fig3_robustness_efficiency")
    write_csv(
        SOURCE_DIR / "fig3a_node_mae_gain.csv",
        ["dataset", "rank_by_gain", "mae_gain"],
        node_rows,
    )
    write_csv(
        SOURCE_DIR / "fig3b_time_block_gain.csv",
        ["dataset", "complete_block", "block_size_windows", "mean_mae_gain"],
        block_rows,
    )
    write_csv(
        SOURCE_DIR / "fig3c_efficiency.csv",
        ["dataset", "model", "mean_batch_latency_ms", "peak_cuda_memory_mb"],
        efficiency_rows,
    )


def verify_exports() -> None:
    required_stems = [
        "fig1_mcc_std_framework",
        "fig2_complementarity_performance",
        "fig3_robustness_efficiency",
    ]
    failures = []
    for stem in required_stems:
        for suffix in (".svg", ".pdf", ".tiff", ".png"):
            path = FIGURE_DIR / f"{stem}{suffix}"
            if not path.exists() or path.stat().st_size == 0:
                failures.append(str(path))
        svg = (FIGURE_DIR / f"{stem}.svg").read_text(encoding="utf-8")
        if "<text" not in svg:
            failures.append(f"{stem}.svg has no editable text")
    if failures:
        raise RuntimeError("Figure export verification failed:\n" + "\n".join(failures))


def main() -> None:
    apply_style()
    data = {dataset: reconstruct_dataset(dataset) for dataset in RUNS}
    make_framework_figure()
    make_performance_figure(data)
    make_robustness_figure(data)
    verify_exports()
    print(f"Generated figures in {FIGURE_DIR}")
    print(f"Generated source data in {SOURCE_DIR}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise
