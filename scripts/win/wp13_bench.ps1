# wp13_bench.ps1 — WP13: bench.ps1 (WP4's file, run unmodified) under FNX_ROWS_F32 off/on, preserving
# each run's stdout/stderr under orchestration\logs\wp13-run\bench-<tag>\ (bench.ps1 overwrites
# %TEMP%\opencode\bench\ every run). bench.ps1 neither sets nor clears FNX_ROWS_F32, so the caller's
# env reaches the engine (the same inheritance WP10's bench A/B used). Needs the GPU lock (RULES.md).
# Usage: pwsh wp13_bench.ps1 -Tag on|off [-F32 1]
param([Parameter(Mandatory=$true)][string]$Tag, [string]$F32 = '')
$ErrorActionPreference = 'Stop'
$lock = 'C:\git\ai\orchestration\gpu.lock'
if (-not (Test-Path $lock)) { throw 'gpu.lock absent — acquire it first (RULES.md)' }
$owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
if ($owner -notmatch 'WP13') { throw "gpu.lock owner is '$owner', not WP13" }
if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { throw 'an engine is already loaded (H1)' }
if ($F32 -ne '') { $env:FNX_ROWS_F32 = $F32 } else { Remove-Item Env:FNX_ROWS_F32 -ErrorAction SilentlyContinue }
$keep = "C:\git\ai\orchestration\logs\wp13-run\bench-$Tag"
New-Item -ItemType Directory -Force -Path $keep | Out-Null
"tag=$Tag f32='$F32' start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Set-Content (Join-Path $keep 'run-info.txt')
& 'C:\git\ai\Scream-1070\scripts\win\bench.ps1' -Tag "wp13-$Tag" 2>&1 | Tee-Object -FilePath (Join-Path $keep 'bench-out.txt')
Copy-Item (Join-Path $env:TEMP 'opencode\bench\stdout.txt') (Join-Path $keep 'stdout.txt') -ErrorAction SilentlyContinue
Copy-Item (Join-Path $env:TEMP 'opencode\bench\stderr.txt') (Join-Path $keep 'stderr.txt') -ErrorAction SilentlyContinue
"end=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Add-Content (Join-Path $keep 'run-info.txt')