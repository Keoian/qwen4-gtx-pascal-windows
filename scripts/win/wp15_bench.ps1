# wp15_bench.ps1 — WP15: bench.ps1 (WP4's, read-only) with WP15's env in front of it: FNX_ROWS_F32=1 +
# FNX_PROF=1 + FNX_PROF_EVERY=1 (the per-window bucket lines), plus the optional policy/arena knobs.
# bench.ps1 does not clear those, and Start-Process inherits the caller's env, so they reach the engine.
# Artifacts: bench.ps1 writes %TEMP%\opencode\bench\{stdout,stderr}.txt; this copies them to
# logs\wp15-run\bench-<tag>\ before the next run overwrites them. Needs the GPU lock, owner WP15.
param(
  [Parameter(Mandatory=$true)][string]$Tag,
  [string]$F32 = '1',
  [string]$Reserve = '256',
  [string]$ClockK = '',
  [string]$OverT1 = ''
)
$ErrorActionPreference = 'Stop'
$lock = 'C:\git\ai\orchestration\gpu.lock'
if (-not (Test-Path $lock)) { throw 'gpu.lock absent — acquire it first (RULES.md)' }
$owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
if ($owner -notmatch 'WP15') { throw "gpu.lock owner is '$owner', not WP15" }
if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { throw 'an engine is already loaded (H1)' }
$env:FNX_ROWS_F32 = $F32
$env:FNX_PROF = '1'
$env:FNX_PROF_EVERY = '1'
if ($ClockK -ne '') { $env:FNX_CLOCK_K = $ClockK } else { Remove-Item Env:FNX_CLOCK_K -ErrorAction SilentlyContinue }
if ($OverT1 -ne '') { $env:FNX_OVER_T1 = $OverT1 } else { Remove-Item Env:FNX_OVER_T1 -ErrorAction SilentlyContinue }
# FNX_ARENA_RESERVE_MIB: bench.ps1 sets 256 itself; only override when a different value is asked for
if ($Reserve -ne '256') { $env:FNX_ARENA_RESERVE_MIB = $Reserve }

$keep = "C:\git\ai\orchestration\logs\wp15-run\bench-$Tag"
New-Item -ItemType Directory -Force -Path $keep | Out-Null
$dir = 'C:\git\ai\Scream-1070\build\split'
$exe = Join-Path $dir 'strata-split-1.exe'
$h = (Get-FileHash $exe -Algorithm SHA256).Hash
"tag=$Tag f32='$F32' reserve='$Reserve' clockK='$ClockK' overT1='$OverT1' hash=$h start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Set-Content (Join-Path $keep 'run-info.txt')

& C:\git\ai\Scream-1070\scripts\win\bench.ps1 -Tag "wp15-$Tag"
$code = $LASTEXITCODE

$work = Join-Path $env:TEMP 'opencode\bench'
Copy-Item (Join-Path $work 'stdout.txt') $keep -ErrorAction SilentlyContinue
Copy-Item (Join-Path $work 'stderr.txt') $keep -ErrorAction SilentlyContinue
"end=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Add-Content (Join-Path $keep 'run-info.txt')
Write-Host "=== bench-${Tag} artifacts in $keep ==="
Get-Content (Join-Path $keep 'stdout.txt') -ErrorAction SilentlyContinue | Where-Object { $_ -match '^(DONE|ERR)' }