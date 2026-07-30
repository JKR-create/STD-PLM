$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Progress = Join-Path $Root "run_logs\paper_strict_progress.log"

function Get-LatestRun([string]$Name) {
    Get-ChildItem (Join-Path $Root "logs") -Directory |
        Where-Object { $_.Name -match $Name } |
        Sort-Object LastWriteTime -Descending |
        Select-Object -First 1
}

while ($true) {
    if ((Test-Path $Progress) -and ((Get-Content $Progress -Raw) -match "ALL_COMPLETE")) {
        break
    }
    Start-Sleep -Seconds 60
}

$runs = @{
    "PeMS04" = @{
        "baseline" = Get-LatestRun "paper_strict_PEMS04_baseline_seed2026"
        "candidate" = Get-LatestRun "paper_strict_PEMS04_multiscale_seed2026"
    }
    "PeMS08" = @{
        "baseline" = Get-LatestRun "paper_strict_PEMS08_baseline_seed2026"
        "candidate" = Get-LatestRun "paper_strict_PEMS08_multiscale_seed2026"
    }
}

foreach ($dataset in $runs.Keys) {
    $pair = $runs[$dataset]
    foreach ($variant in @("baseline", "candidate")) {
        if (-not $pair[$variant]) { throw "Missing $dataset $variant run" }
        if (-not (Test-Path (Join-Path $pair[$variant].FullName "calibration.npz"))) { throw "Missing calibration cache" }
        if (-not (Test-Path (Join-Path $pair[$variant].FullName "test.npz"))) { throw "Missing test cache" }
    }
    $output = Join-Path $Root "results\strict_paper_analysis_$($dataset.ToLower()).json"
    & conda run -n t-gcn1.0 python (Join-Path $Root "strict_paper_analysis.py") `
        --dataset $dataset `
        --calibration-baseline (Join-Path $pair["baseline"].FullName "calibration.npz") `
        --calibration-candidate (Join-Path $pair["candidate"].FullName "calibration.npz") `
        --test-baseline (Join-Path $pair["baseline"].FullName "test.npz") `
        --test-candidate (Join-Path $pair["candidate"].FullName "test.npz") `
        --output $output
    if ($LASTEXITCODE -ne 0) { throw "$dataset strict analysis failed" }
}

"$(Get-Date -Format o) FINAL_STRICT_ANALYSIS_COMPLETE" | Add-Content (Join-Path $Root "run_logs\paper_strict_progress.log")
