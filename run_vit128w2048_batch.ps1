# Batch: train + eval ctsnet_vit128_w2048 on Tongji and IITD.
$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
Set-Location $root
# Interpreter: set $env:CTSNET_PYTHON to use a specific venv; defaults to the active python.
$PY = if ($env:CTSNET_PYTHON) { $env:CTSNET_PYTHON } else { "python" }
$scheme = "ctsnet_vit128_w2048"

foreach ($ds in @("Tongji", "IITD")) {
    $log = Join-Path $root "reports\vit128w2048_$ds.log"
    Write-Host "[batch] train $ds"
    & $py train_reuse.py --scheme $scheme --dataset $ds --seed 0 --no-tqdm *> $log
    Write-Host "[batch] train $ds exit=$LASTEXITCODE"
    & $py eval\evaluate.py --dataset $ds --exp $scheme --no-plot *>> $log
    Write-Host "[batch] eval $ds exit=$LASTEXITCODE"
}
Write-Host "[batch] done"

