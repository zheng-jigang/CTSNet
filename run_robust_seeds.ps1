# 多 seed 鲁棒性：seed 1,2 的 4 库 x 13 条件，结果分别落 tau_robust_s{1,2}.csv
$ErrorActionPreference = "Continue"
$ROOT = $PSScriptRoot
# Interpreter: set $env:CTSNET_PYTHON to use a specific venv; defaults to the active python.
$PY = if ($env:CTSNET_PYTHON) { $env:CTSNET_PYTHON } else { "python" }
Set-Location $ROOT
$env:CTSNET_NUM_WORKERS = "0"

$log = Join-Path $ROOT "reports\tau_robust_seeds.log"
function Note($t) { "$(Get-Date -Format 'MM-dd HH:mm:ss') $t" | Tee-Object -FilePath $log -Append }

Copy-Item reports\tau_robust.csv reports\_bak_tau_robust_s0.csv -Force
Copy-Item reports\tau_fusion_stats.csv reports\_bak_tau_fusion_s0.csv -Force

foreach ($sd in @(1, 2)) {
    Note "[run ] robust seed $sd"
    & $PY _tau_eval_suite.py --seed $sd --tag t1 --skip-branch `
        --datasets Tongji CASIA IITD PolyU COEP `
        --robust Tongji CASIA IITD PolyU --fstats Tongji *>&1 |
        ForEach-Object { Note $_ }
    Copy-Item reports\tau_robust.csv "reports\tau_robust_s$sd.csv" -Force
    Note "[done] robust seed $sd"
}

Copy-Item reports\_bak_tau_robust_s0.csv reports\tau_robust.csv -Force
Copy-Item reports\_bak_tau_fusion_s0.csv reports\tau_fusion_stats.csv -Force
Note "=== robust seeds finished ==="
