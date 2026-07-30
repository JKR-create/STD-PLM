# MCC-STD PeMS04/PeMS08 Reproduction

## 1. Data

Expected files:

```text
data/traffic/PEMS04/PEMS04.npz
data/traffic/PEMS04/PEMS04.csv
data/traffic/PEMS08/PEMS08.npz
data/traffic/PEMS08/PEMS08.csv
```

Only the flow channel is used. Each sample uses 12 historical 5-minute steps to predict the next 12 steps.

## 2. Environment

The completed experiments used:

```text
Python 3.9
PyTorch 2.7.1+cu118
CUDA 11.8
NVIDIA GeForce RTX 4060 Laptop GPU
ms-swift 2.6.1
transformers 4.47.1
peft 0.12.0
numpy 1.26.4
tokenizers 0.21.4
modelscope 1.37.1
```

The local Conda environment is named `t-gcn1.0`.

## 3. Strict Protocol

- Random seed: 2026
- Train/validation/test ratio: 6:2:2
- Validation selection fraction: 0.5
- Effective chronological stages: 60% train, 10% model selection, 10% calibration, 20% test
- Batch size: 32
- Learning rate: `5e-4`
- Weight decay: 0
- Maximum epochs: 500
- Early-stopping patience: 80
- GPT-2 layers: 3
- LoRA and LayerNorm training enabled
- Time embedding: 64
- Node embedding: 64
- Dropout: 0.05
- Fixed candidate fusion weight: 0.5
- Calibration estimator: node-horizon median residual

The baseline and candidate are trained independently. The candidate enables:

```text
--adaptive_node_time_token
--multiscale_residual_decoder
```

The test set is not used for checkpoint selection, fusion-weight fitting or residual calibration.

## 4. Train

From the repository root:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\code\STD-PLM\run_strict_paper_experiments.ps1
```

The launcher runs:

1. PeMS08 baseline
2. PeMS08 multiscale candidate
3. PeMS04 baseline
4. PeMS04 multiscale candidate

Completed runs are detected from their checkpoint, calibration cache and test cache, so rerunning the launcher skips finished jobs.

## 5. Analyze

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\code\STD-PLM\finalize_strict_paper_results.ps1
```

Outputs:

```text
code/STD-PLM/results/strict_paper_analysis_pems04.json
code/STD-PLM/results/strict_paper_analysis_pems08.json
```

The analysis reports:

- baseline, candidate, fixed-fusion and calibrated metrics;
- 12-step MAE;
- signed and absolute error correlation;
- pointwise candidate win rate and opposite-error-sign fraction;
- improved-node fraction;
- approximately 24-hour circular moving-block bootstrap;
- exact complete-block sign-flip test.

## 6. Efficiency

```powershell
powershell -NoProfile -ExecutionPolicy Bypass `
  -File .\code\STD-PLM\benchmark_strict_efficiency.ps1
```

The benchmark uses batch size 32, three warm-up batches and twenty measured batches. Reported latency and peak memory are single-model measurements.

## 7. Figures

```powershell
conda run -n t-gcn1.0 python .\paper\make_submission_figures.py
```

The script reads strict JSON results and prediction caches, then creates:

- editable SVG;
- PDF with selectable text;
- 600 dpi RGB TIFF;
- 300 dpi PNG preview;
- panel-level CSV source data.

## 8. Tests

```powershell
conda run -n t-gcn1.0 python -m pytest -q
```

The focused tests cover the adaptive tokenizer, multiscale residual decoder, fixed complementary fusion, node-horizon calibration and chronological validation split.

## 9. Final Metrics

| Dataset | Baseline MAE | MCC-STD MAE | Relative gain |
|---|---:|---:|---:|
| PeMS04 | 18.0298 | 17.7669 | 1.46% |
| PeMS08 | 13.2212 | 13.0084 | 1.61% |

These are fixed-seed results. They should not be presented as mean and standard deviation over repeated training runs.
