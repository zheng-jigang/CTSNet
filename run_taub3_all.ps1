# Train the tau+bias (prior-init, taub3) ACA variant on every main source domain.
# Same recipe as run_tau_4ds.ps1: affine+erase, 100 ep, patience 15, seed 0.
$ErrorActionPreference = "Continue"
$ROOT = $PSScriptRoot
$PY = "D:\PythonProject3\.venv\Scripts\python.exe"
Set-Location $ROOT

$SCHEME = "ctsnet_vit128_w2048_taub3"
$TAG = "t1"
$log = Join-Path $ROOT "reports\taub3_all.log"
function Note($t) { "$(Get-Date -Format 'MM-dd HH:mm:ss') $t" | Tee-Object -FilePath $log -Append }
function Ckpt($ds) {
    Join-Path $ROOT "model\ablation\$SCHEME\weights\${ds}_weights\${SCHEME}_${TAG}_s0\ckpts\best.pth"
}

$env:CTSNET_AUG = "affine+erase"
$env:CTSNET_NUM_WORKERS = "0"

$SOURCES = @("Tongji", "CASIA", "IITD", "PolyU", "REST", "COEP")

Note "=== taub3 all-source training start ==="
foreach ($ds in $SOURCES) {
    if (Test-Path (Ckpt $ds)) {
        Note "[skip] $ds already trained ($((Get-Item (Ckpt $ds)).LastWriteTime))"
        continue
    }
    Note "[run ] $SCHEME / $ds  (affine+erase, 100 ep, patience 15)"
    & $PY train_reuse.py --scheme $SCHEME --dataset $ds --seed 0 `
        --tag $TAG --epochs 100 --lr 1e-4 --patience 15 --no-tqdm *>&1 |
        Where-Object { $_ -notmatch 'it/s' -and $_ -notmatch 's/it' } |
        ForEach-Object { Note $_ }
    Note "[done] train $ds exit=$LASTEXITCODE"
}
Note "=== taub3 all-source training finished ==="