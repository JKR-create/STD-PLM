$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Progress = Join-Path $Root "run_logs\paper_strict_progress.log"

while (-not (Test-Path $Progress) -or ((Get-Content $Progress -Raw) -notmatch "FINAL_STRICT_ANALYSIS_COMPLETE")) {
    Start-Sleep -Seconds 60
}

$runs = @(
    @{ Dataset = "04"; Variant = "baseline" },
    @{ Dataset = "04"; Variant = "multiscale" },
    @{ Dataset = "08"; Variant = "baseline" },
    @{ Dataset = "08"; Variant = "multiscale" }
)

foreach ($item in $runs) {
    $desc = "paper_strict_PEMS$($item.Dataset)_$($item.Variant)_seed2026"
    $run = Get-ChildItem (Join-Path $Root "logs") -Directory |
        Where-Object { $_.Name -match $desc } |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    $checkpoint = Get-ChildItem $run.FullName -Filter "*.pth" |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
    if (-not $checkpoint) { throw "Missing checkpoint for $desc" }

    $dataset = "PEMS$($item.Dataset)FLOW"
    $arguments = @(
        "main.py",
        "--data_path", "../../../data/traffic/PEMS$($item.Dataset)/PEMS$($item.Dataset).npz",
        "--adj_filename", "../../../data/traffic/PEMS$($item.Dataset)/PEMS$($item.Dataset).csv",
        "--dataset", $dataset, "--desc", "efficiency_$desc",
        "--sample_len", "12", "--predict_len", "12",
        "--train_ratio", "0.6", "--val_ratio", "0.2",
        "--batch_size", "32", "--causal", "0", "--model", "gpt2",
        "--test_epoch", "5", "--seed", "2026",
        "--lora", "--ln_grad", "--t_dim", "64", "--node_emb_dim", "64",
        "--node_embedding", "--llm_layers", "3", "--time_token",
        "--dropout", "0.05", "--trunc_k", "64", "--weight_decay", "0",
        "--task", "prediction", "--sandglassAttn", "--sag_dim", "128",
        "--sag_tokens", "128", "--input_dim", "1", "--output_dim", "1",
        "--from_pretrained_model", $checkpoint.FullName,
        "--zero_shot", "--benchmark_efficiency"
    )
    if ($item.Variant -eq "multiscale") {
        $arguments += @("--adaptive_node_time_token", "--multiscale_residual_decoder")
    }

    Push-Location (Join-Path $Root "src")
    try {
        & conda run -n t-gcn1.0 python @arguments
        if ($LASTEXITCODE -ne 0) { throw "$desc efficiency benchmark failed" }
    } finally {
        Pop-Location
    }
}

foreach ($dataset in @("04", "08")) {
    $runtimePaths = @()
    foreach ($variant in @("baseline", "multiscale")) {
        $name = "efficiency_paper_strict_PEMS${dataset}_${variant}_seed2026"
        $run = Get-ChildItem (Join-Path $Root "logs") -Directory |
            Where-Object { $_.Name -match $name } |
            Sort-Object LastWriteTime -Descending |
            Select-Object -First 1
        if ($run) {
            $runtime = Join-Path $run.FullName "efficiency_runtime.json"
            if (Test-Path $runtime) { $runtimePaths += $runtime }
        }
    }
    $output = Join-Path $Root "results\efficiency_statistics_pems${dataset}.json"
    $statisticsArgs = @(
        (Join-Path $Root "efficiency_statistics.py"),
        "--dataset", "PeMS$dataset", "--output", $output
    )
    foreach ($runtime in $runtimePaths) { $statisticsArgs += @("--runtime", $runtime) }
    & conda run -n t-gcn1.0 python @statisticsArgs
    if ($LASTEXITCODE -ne 0) { throw "PeMS$dataset efficiency statistics failed" }
}

"$(Get-Date -Format o) EFFICIENCY_BENCHMARK_COMPLETE" | Add-Content (Join-Path $Root "run_logs\paper_strict_progress.log")
