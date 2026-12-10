# wp16_ctest.ps1 — WP16: ctest once under one config's knob env (the acceptance run for the best config).
# ctest is CPU-only (~30 s) but RULES.md says take the lock for it anyway. Same knob-clearing/setting as
# wp16_sweep.ps1. Usage: pwsh wp16_ctest.ps1 -Tag f32_g4_bt128 -F32 1 -GuG 4 -Bt 128 -Ot1 ''
param(
  [Parameter(Mandatory=$true)][string]$Tag,
  [string]$F32 = '', [string]$GuG = '', [string]$Bt = '', [string]$Ot1 = ''
)
$ErrorActionPreference = 'Stop'
$orch = 'C:\git\ai\orchestration'
$lock = Join-Path $orch 'gpu.lock'
$keep = Join-Path $orch "logs\wp16-run\ctest-$Tag"
New-Item -ItemType Directory -Force -Path $keep | Out-Null

# FIX 2026-12-09 22:15 (WP16): same inverted-condition fix as wp16_sweep.ps1 — only break when New-Item succeeds.
$waited = 0
$acquired = $false
while (-not $acquired) {
  if (-not (Test-Path $lock)) {
    try { New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null; $acquired = $true }
    catch { Start-Sleep -Seconds 30; $waited += 30 }
  } else {
    Start-Sleep -Seconds 30; $waited += 30
  }
  if ($waited -ge 10800) { throw "gpu.lock still held after 180 min" }
}
Set-Content (Join-Path $lock 'owner.txt') 'WP16'
try {
  if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { throw 'an engine is loaded (H1)' }
  $hashPre = (Get-FileHash 'C:\git\ai\Scream-1070\build\split\strata-split-1.exe' -Algorithm SHA256).Hash
  foreach ($v in 'FNX_ROWS_F32','FNX_ROWS_GU_G','FNX_ROWS_BT','FNX_ROWS_BT2','FNX_OVER_T1') {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
  }
  if ($F32 -ne '') { $env:FNX_ROWS_F32 = $F32 }
  if ($GuG -ne '') { $env:FNX_ROWS_GU_G = $GuG }
  if ($Bt  -ne '') { $env:FNX_ROWS_BT  = $Bt }
  if ($Ot1 -ne '') { $env:FNX_OVER_T1  = $Ot1 }
  "tag=$Tag f32='$F32' gug='$GuG' bt='$Bt' ot1='$Ot1' hash=$hashPre start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" |
    Set-Content (Join-Path $keep 'run-info.txt')
  & 'C:\git\PolyStrata\.venv\Lib\site-packages\cmake\data\bin\ctest.exe' --test-dir 'C:\git\ai\Scream-1070\build' 2>&1 |
    Tee-Object -FilePath (Join-Path $keep 'ctest.txt')
  $hashPost = (Get-FileHash 'C:\git\ai\Scream-1070\build\split\strata-split-1.exe' -Algorithm SHA256).Hash
  "end=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') hash-post=$hashPost" | Add-Content (Join-Path $keep 'run-info.txt')
  if ($hashPost -ne $hashPre) { Write-Host "wp16 ctest: BINARY CHANGED MID-RUN $hashPre -> $hashPost" }
} finally {
  $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
  if ($owner -match 'WP16') { Remove-Item $lock -Recurse -Force -ErrorAction SilentlyContinue }
}