"""Create auditable interim efficiency and statistical summary tables."""

import argparse
import json
import re
from pathlib import Path


MODEL_SIZES = {
    "STD-PLM baseline": {"total_params_m": 66.15, "trainable_params_m": 3.13},
    "multiscale path": {"total_params_m": 71.63, "trainable_params_m": 8.61},
    "dual path": {"total_params_m": 137.77, "trainable_params_m": 11.74},
}


def log_timing(log_path):
    if not log_path.exists():
        return {"log_exists": False}
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    timestamps = re.findall(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}),", text, re.M)
    epochs = [int(x) for x in re.findall(r"epoch (\d+) train_loss", text)]
    if len(timestamps) >= 2:
        from datetime import datetime

        parsed = [datetime.strptime(x, "%Y-%m-%d %H:%M:%S") for x in timestamps]
        duration = (parsed[-1] - parsed[0]).total_seconds()
    else:
        duration = None
    return {
        "log_exists": True,
        "latest_epoch": max(epochs) if epochs else None,
        "observed_log_duration_seconds": duration,
        "timing_is_training_log_only": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--log", type=Path)
    parser.add_argument(
        "--runtime",
        type=Path,
        action="append",
        default=[],
        help="efficiency_runtime.json; may be supplied more than once",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    runtime = []
    for path in args.runtime:
        if not path.exists():
            runtime.append({"path": str(path), "runtime_exists": False})
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        runtime.append({"path": str(path), "runtime_exists": True, **payload})

    missing = []
    if not runtime:
        missing = ["mean_batch_latency_ms", "median_batch_latency_ms", "peak_cuda_memory_mb"]
    else:
        for name in ("mean_batch_latency_ms", "median_batch_latency_ms", "peak_cuda_memory_mb"):
            if any(item.get(name) is None for item in runtime):
                missing.append(name)
    report = {
        "dataset": args.dataset,
        "parameter_summary": MODEL_SIZES,
        "training_log": log_timing(args.log) if args.log else {"log_exists": False},
        "runtime_benchmarks": runtime,
        "missing_runtime_metrics": missing,
        "status": "complete" if not missing else "interim_runtime_metrics_pending",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
