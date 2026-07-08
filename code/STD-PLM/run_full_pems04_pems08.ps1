$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Src = Join-Path $Root "src"
$RunLogs = Join-Path $Root "run_logs"
New-Item -ItemType Directory -Force -Path $RunLogs | Out-Null

$CondaEnv = "t-gcn1.0"
$BatchCandidates = @(64, 32, 16, 8, 4, 2)
$StartedAt = Get-Date -Format "yyyyMMdd_HHmmss"
$SummaryPath = Join-Path $RunLogs "full_pems04_pems08_$StartedAt.summary.log"

function Write-Summary {
    param([string]$Message)
    $line = "$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') $Message"
    Add-Content -LiteralPath $SummaryPath -Value $line
    Write-Output $line
}

function Invoke-StdPlmRun {
    param(
        [string]$DatasetName,
        [string]$DatasetArg,
        [string]$DataPath,
        [string]$AdjPath,
        [string]$DescPrefix
    )

    foreach ($Batch in $BatchCandidates) {
        $stamp = Get-Date -Format "yyyyMMdd_HHmmss"
        $desc = "${DescPrefix}_bs${Batch}_full"
        $stdout = Join-Path $RunLogs "${desc}_$stamp.out.log"
        $stderr = Join-Path $RunLogs "${desc}_$stamp.err.log"

        Write-Summary "START dataset=$DatasetName batch=$Batch desc=$desc"

        $args = @(
            "run", "-n", $CondaEnv, "python", "main.py",
            "--data_path", $DataPath,
            "--adj_filename", $AdjPath,
            "--dataset", $DatasetArg,
            "--desc", $desc,
            "--sample_len", "12",
            "--predict_len", "12",
            "--train_ratio", "0.6",
            "--val_ratio", "0.2",
            "--epoch", "500",
            "--val_epoch", "1",
            "--test_epoch", "5",
            "--batch_size", "$Batch",
            "--lr", "0.001",
            "--causal", "0",
            "--model", "gpt2",
            "--patience", "50",
            "--ln_grad",
            "--lora",
            "--t_dim", "64",
            "--node_emb_dim", "64",
            "--node_embedding",
            "--llm_layers", "3",
            "--time_token",
            "--dropout", "0.05",
            "--trunc_k", "64",
            "--weight_decay", "0",
            "--task", "prediction",
            "--sandglassAttn",
            "--sag_dim", "128",
            "--sag_tokens", "128",
            "--input_dim", "1",
            "--output_dim", "1"
        )

        Push-Location $Src
        try {
            & conda @args 1> $stdout 2> $stderr
            $code = $LASTEXITCODE
        } finally {
            Pop-Location
        }

        Write-Summary "END dataset=$DatasetName batch=$Batch exit=$code stdout=$stdout stderr=$stderr"

        if ($code -eq 0) {
            Write-Summary "SUCCESS dataset=$DatasetName batch=$Batch"
            return
        }

        $errText = ""
        if (Test-Path -LiteralPath $stderr) {
            $errText = Get-Content -LiteralPath $stderr -Raw
        }

        if ($errText -match "out of memory|CUDA error|CUBLAS_STATUS_ALLOC_FAILED|not enough memory") {
            Write-Summary "RETRY dataset=$DatasetName reason=memory batch=$Batch"
            continue
        }

        throw "STD-PLM $DatasetName failed at batch $Batch. See $stderr"
    }

    throw "STD-PLM $DatasetName failed for all batch candidates."
}

Write-Summary "FULL RUN START root=$Root env=$CondaEnv"
nvidia-smi | Out-File -FilePath (Join-Path $RunLogs "nvidia_smi_$StartedAt.txt") -Encoding utf8

Invoke-StdPlmRun `
    -DatasetName "PEMS04" `
    -DatasetArg "PEMS04FLOW" `
    -DataPath "../../../data/traffic/PEMS04/PEMS04.npz" `
    -AdjPath "../../../data/traffic/PEMS04/PEMS04.csv" `
    -DescPrefix "PEMS04_pre"

Invoke-StdPlmRun `
    -DatasetName "PEMS08" `
    -DatasetArg "PEMS08FLOW" `
    -DataPath "../../../data/traffic/PEMS08/PEMS08.npz" `
    -AdjPath "../../../data/traffic/PEMS08/PEMS08.csv" `
    -DescPrefix "PEMS08_pre"

Write-Summary "FULL RUN COMPLETE"
