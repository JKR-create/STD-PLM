$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $Root "src"
$RunLogs = Join-Path $Root "run_logs"
New-Item -ItemType Directory -Force -Path $RunLogs | Out-Null

$env:PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"

function Invoke-PaperRun {
    param(
        [string]$DatasetNumber,
        [string]$Variant
    )

    $dataset = "PEMS${DatasetNumber}FLOW"
    $desc = "paper_strict_PEMS${DatasetNumber}_${Variant}_seed2026"

    # Resume safely: a completed run already has all exported caches and a checkpoint.
    $existing = Get-ChildItem (Join-Path $Root "logs") -Directory |
        Where-Object { $_.Name -match $desc } |
        Sort-Object LastWriteTime -Descending |
        Where-Object {
            (Test-Path (Join-Path $_.FullName "calibration.npz")) -and
            (Test-Path (Join-Path $_.FullName "test.npz")) -and
            (Get-ChildItem $_.FullName -Filter "*.pth" -ErrorAction SilentlyContinue)
        } |
        Select-Object -First 1
    if ($existing) {
        "$(Get-Date -Format o) SKIP $desc existing=$($existing.Name)" | Add-Content (Join-Path $RunLogs "paper_strict_progress.log")
        return
    }

    $startedAt = Get-Date -Format "yyyyMMdd_HHmmss"
    $stdout = Join-Path $RunLogs "$desc.$startedAt.out.log"
    $stderr = Join-Path $RunLogs "$desc.$startedAt.err.log"
    $arguments = @(
        "run", "-n", "t-gcn1.0", "python", "main.py",
        "--data_path", "../../../data/traffic/PEMS${DatasetNumber}/PEMS${DatasetNumber}.npz",
        "--adj_filename", "../../../data/traffic/PEMS${DatasetNumber}/PEMS${DatasetNumber}.csv",
        "--dataset", $dataset, "--desc", $desc,
        "--sample_len", "12", "--predict_len", "12",
        "--train_ratio", "0.6", "--val_ratio", "0.2",
        "--validation_selection_fraction", "0.5",
        "--epoch", "500", "--val_epoch", "1", "--test_epoch", "5",
        "--batch_size", "32", "--lr", "0.0005", "--causal", "0",
        "--model", "gpt2", "--patience", "80", "--seed", "2026",
        "--save_best_during_training", "--save_result",
        "--save_validation_result", "--save_calibration_result",
        "--ln_grad", "--lora", "--t_dim", "64", "--node_emb_dim", "64",
        "--node_embedding", "--llm_layers", "3", "--time_token",
        "--dropout", "0.05", "--trunc_k", "64", "--weight_decay", "0",
        "--task", "prediction", "--sandglassAttn", "--sag_dim", "128",
        "--sag_tokens", "128", "--input_dim", "1", "--output_dim", "1"
    )
    if ($Variant -eq "multiscale") {
        $arguments += @("--adaptive_node_time_token", "--multiscale_residual_decoder")
    }

    "$(Get-Date -Format o) START $desc" | Add-Content (Join-Path $RunLogs "paper_strict_progress.log")
    Push-Location $Src
    try {
        # conda/ModelScope may write informational messages to stderr; only
        # the native exit code determines whether the experiment failed.
        $previousErrorAction = $ErrorActionPreference
        $ErrorActionPreference = "Continue"
        try {
            & conda @arguments 1> $stdout 2> $stderr
            $exitCode = $LASTEXITCODE
        } finally {
            $ErrorActionPreference = $previousErrorAction
        }
        if ($exitCode -ne 0) {
            throw "$desc failed with exit code $exitCode"
        }
    } finally {
        Pop-Location
    }
    "$(Get-Date -Format o) COMPLETE $desc" | Add-Content (Join-Path $RunLogs "paper_strict_progress.log")
}

Invoke-PaperRun -DatasetNumber "08" -Variant "baseline"
Invoke-PaperRun -DatasetNumber "08" -Variant "multiscale"
Invoke-PaperRun -DatasetNumber "04" -Variant "baseline"
Invoke-PaperRun -DatasetNumber "04" -Variant "multiscale"

"$(Get-Date -Format o) ALL_COMPLETE" | Add-Content (Join-Path $RunLogs "paper_strict_progress.log")
