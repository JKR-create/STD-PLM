# STD-PLM PeMS04/PeMS08 Reproduction Notes

Date: 2026-07-06

## Code And Data

- Official code was downloaded from `Hyheng/STD-PLM` as a ZIP archive because Git for Windows cannot check out four zero-shot scripts whose filenames contain `<`.
- Skipped Windows-incompatible files:
  - `code/STD-PLM/scripts/pems03<-PEMS07.sh`
  - `code/STD-PLM/scripts/pems04<-PEMS08.sh`
  - `code/STD-PLM/scripts/pems07<-PEMS03.sh`
  - `code/STD-PLM/scripts/pems08<-PEMS04.sh`
- Prediction scripts and PeMS04/PeMS08 data were extracted successfully.
- Data used:
  - `STD-PLM/data/traffic/PEMS04/PEMS04.npz`
  - `STD-PLM/data/traffic/PEMS04/PEMS04.csv`
  - `STD-PLM/data/traffic/PEMS08/PEMS08.npz`
  - `STD-PLM/data/traffic/PEMS08/PEMS08.csv`

## Environment

- Conda environment: `t-gcn1.0`
- Python: 3.9
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU
- PyTorch: `2.7.1+cu118`
- Key packages pinned for compatibility with the official code:
  - `ms-swift==2.6.1`
  - `transformers==4.47.1`
  - `peft==0.12.0`
  - `numpy==1.26.4`
  - `tokenizers==0.21.4`
  - `modelscope==1.37.1`

## Local Compatibility Fixes

- `code/STD-PLM/src/main.py`: made `nni` optional because official prediction scripts do not use `--nni`.
- `code/STD-PLM/src/utils/utils.py`: changed log timestamp format from `YYYY-MM-DD HH:MM:SS` to `YYYYMMDD_HHMMSS`, because `:` is illegal in Windows directory names.

## Verification Runs

- PeMS04 smoke test: 1 epoch, batch 2, completed train/validation/test.
- PeMS04 diagnosis: 2 epochs, batch 64, failed during validation with CUDA out-of-memory on the 8GB GPU.
- PeMS04 diagnosis: 2 epochs, batch 32, completed train/validation/test.

## Full Run

Full reproduction is launched with batch 32 to fit the local 8GB GPU while preserving other official settings.

Launcher:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\code\STD-PLM\run_full_pems04_pems08_bs32.ps1
```

The launcher runs:

1. PeMS04, `epoch=500`, `batch_size=32`
2. PeMS08, `epoch=500`, `batch_size=32`

Run logs:

- Wrapper summaries: `STD-PLM/code/STD-PLM/run_logs/`
- Official experiment logs/checkpoints: `STD-PLM/code/STD-PLM/logs/`

The active launcher PID is stored at:

- `STD-PLM/code/STD-PLM/run_logs/full_bs32_run.pid`
