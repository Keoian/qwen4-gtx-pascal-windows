# wp13_run.ps1 — WP13: run the FNX_ROWS_F32 evaluation probe's cells and log them under
# orchestration\logs\wp13-run\. Needs the GPU lock held by WP13 (RULES.md) and no engine loaded (H1/H3).
# Cells: --variants (v0 hfma2 / v1 fp32_h2f / v2 fp32_bits / v3 dp4a + the __dp4a signedness self-test),
# --sweep for ty 18/21/23 at FNX_ROWS_F32 unset and =1 (the real launcher, the real kernel, T=1 n=8 —
# rows_f32() is static-once, so each flag state is its own process), and --acc (the accuracy cell).
# Usage: pwsh wp13_run.ps1 [-Skip acc]
param([switch]$SkipAcc)
$ErrorActionPreference = 'Stop'
$lock = 'C:\git\ai\orchestration\gpu.lock'
if (-not (Test-Path $lock)) { throw 'gpu.lock absent — acquire it first (RULES.md)' }
$owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
if ($owner -notmatch 'WP13') { throw "gpu.lock owner is '$owner', not WP13" }
if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { throw 'an engine is already loaded (H1)' }

$exe = Join-Path $env:TEMP 'opencode\wp13\wp13_probe.exe'
if (-not (Test-Path $exe)) { throw "no probe exe at $exe — run wp13_build.bat first" }
$keep = 'C:\git\ai\orchestration\logs\wp13-run'
New-Item -ItemType Directory -Force -Path $keep | Out-Null
$log = Join-Path $keep 'probe.txt'
Remove-Item $log -ErrorAction SilentlyContinue
Set-Content $log "wp13 probe run start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') exe=$exe"

function Run-Cell([string]$name, [hashtable]$envover, [string]$arg1) {
    Add-Content $log "--- cell $name ($arg1) ---"
    foreach ($k in $envover.Keys) { Set-Item "Env:$k" $envover[$k] }
    $out = & $exe $arg1 2>&1 | ForEach-Object { "$_" }
    Add-Content $log $out
    Write-Host ($out -join "`n")
    foreach ($k in $envover.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
}

Run-Cell 'variants' @{} '--variants'
foreach ($ty in 18, 21, 23) {
    Run-Cell "sweep-ty$ty-off" @{ WP13_TY = "$ty" } '--sweep'
    Run-Cell "sweep-ty$ty-on" @{ WP13_TY = "$ty"; FNX_ROWS_F32 = '1' } '--sweep'
}
if (-not $SkipAcc) { Run-Cell 'acc' @{} '--acc' }
Add-Content $log "wp13 probe run end=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host "log: $log"