# Run the MP125 pipeline on a fresh workspace only.

$ErrorActionPreference = "Stop"

Set-Location (Join-Path $PSScriptRoot "..")

# Safety check: protect existing project results.
if ((Test-Path "mlflow.db") -or
    (Test-Path "models/model.joblib") -or
    (Test-Path "models/model_v1.joblib") -or
    (Test-Path "reports/monitoring.json") -or
    (Test-Path "predictions/holdout_predictions.csv")) {

    Write-Host "Existing project results detected."
    Write-Host "Pipeline stopped to protect existing results."
    exit 1
}

$env:PYTHONPATH = "src"

function Run-Step {
    param([string]$Module)

    Write-Host "Running $Module..."
    py -m $Module

    if ($LASTEXITCODE -ne 0) {
        throw "Step failed: $Module"
    }
}

py -m pytest --ignore=tests/test_model_file.py --ignore=tests/test_api_edge_cases.py

if ($LASTEXITCODE -ne 0) {
    throw "Initial tests failed."
}
Run-Step "mp125.run_checks"
Run-Step "mp125.train"
Run-Step "mp125.monitor"
Run-Step "pytest"

Write-Host "Pipeline completed successfully."