# taub3: fill the remaining seeds so that every source has s0/s1/s2 (REST only s0).
$ErrorActionPreference = "Continue"
$ROOT = $PSScriptRoot
# Interpreter: set $env:CTSNET_PYTHON to use a specific venv; defaults to the active python.
$PY = if ($env:CTSNET_PYTHON) { $env:CTSNET_PYTHON } else { "python" }
Set-Location $ROOT

$SCHEME = "ctsnet_vit128_w2048_taub3"
$TAG = "t1"
$log = Join-Path $ROOT "reports\taub3_seeds.log"
function Note($t) { "$(Get-Date -Format 'MM-dd HH:mm:ss') $t" | Tee-Object -FilePath $log -Append }
function Ckpt($ds, $s) {
    Join-Path $ROOT "model\ablation\$SCHEME\weights\${ds}_weights\${SCHEME}_${TAG}_s$s\ckpts\best.pth"
}
$env:CTSNET_NUM_WORKERS = "0"

Note "=== taub3 seed fill start ==="
foreach ($ds in @("Tongji", "CASIA", "IITD", "PolyU", "REST")) {
    foreach ($s in 0, 1, 2) {
        if ($ds -eq "REST" -and $s -gt 0) { continue }
        if (Test-Path (Ckpt $ds $s)) {
            Note "[skip] $ds s$s already trained"
            continue
        }
        Note "[run ] $SCHEME / $ds seed=$s"
        & $PY train_reuse.py --scheme $SCHEME --dataset $ds --seed $s `
            --tag $TAG --epochs 100 --lr 1e-4 --patience 15 --no-tqdm *>&1 |
            Where-Object { $_ -notmatch 'it/s' -and $_ -notmatch 's/it' } |
            ForEach-Object { Note $_ }
        Note "[done] $ds s$s exit=$LASTEXITCODE"
    }
}
Note "=== taub3 seed fill finished ==="
