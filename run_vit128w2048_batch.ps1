# Batch: train + eval ctsnet_vit128_w2048 on Tongji and IITD.
$ErrorActionPreference = "Continue"
$root = $PSScriptRoot
Set-Location $root
$py = "D:\PythonProject3\.venv\Scripts\python.exe"
$scheme = "ctsnet_vit128_w2048"

foreach ($ds in @("Tongji", "IITD")) {
    $log = Join-Path $root "reports\vit128w2048_$ds.log"
    Write-Host "[batch] train $ds"
    & $py train_reuse.py --scheme $scheme --dataset $ds --seed 0 --no-tqdm *> $log
    Write-Host "[batch] train $ds exit=$LASTEXITCODE"
    & $py test\evaluate.py --dataset $ds --exp $scheme --no-plot *>> $log
    Write-Host "[batch] eval $ds exit=$LASTEXITCODE"
}
Write-Host "[batch] done"
