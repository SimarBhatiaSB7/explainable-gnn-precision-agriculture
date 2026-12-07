param(
    [string]$InputCsv = 'examples/prediction_input.csv',
    [string]$OutputCsv = 'output/v2/gat_predictions.csv'
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    & ./.venv/Scripts/python.exe predict_revision.py --model results_v2/runs/exact_0/ResidualGATv2_42/model.joblib --input $InputCsv --output $OutputCsv --explain
    if ($LASTEXITCODE -ne 0) { throw "Prediction failed with code $LASTEXITCODE" }
}
finally { Pop-Location }
