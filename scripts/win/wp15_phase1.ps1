# wp15_phase1.ps1 — WP15's measurement phase, one GPU-lock hold (RULES.md §12): wait for the lock ->
# acquire (owner WP15) -> probe (host-read rate, F32=1/0) -> R1 bench (steady per-T breakdown) ->
# R2b/R2c/R2a/R2d/R2e GEN-8 ktime runs (anchor, OVER_T1, OVER_MIN_T=1, RESERVE=128, CLOCK_K=3) ->
# exe-hash verify -> release in finally. Abort-on-failure at every step (a failed run stops the phase;
# the lock still releases). Log: logs\wp15-run\phase1.log. No source edits in this phase.
$ErrorActionPreference = 'Stop'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$log = 'C:\git\ai\orchestration\logs\wp15-run\phase1.log'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
function L([string]$m) { $line = "$(Get-Date -Format 'HH:mm:ss') $m"; Add-Content $log $line; Write-Host $line }
$scripts = 'C:\git\ai\Scream-1070\scripts\win'
$probe = Join-Path $env:TEMP 'opencode\wp15\wp15_probe.exe'
$exe = 'C:\git\ai\Scream-1070\build\split\strata-split-1.exe'

# --- wait for the lock (while-held, 30 s polls, 240 min cap) ---
$waited = 0
while (Test-Path $lock) {
    if ($waited -ge 240) { throw "gpu.lock still held after 240 min" }
    Start-Sleep -Seconds 30
    $waited += 30
    L "lock held by '$((Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue))' — waiting ($waited s)"
}
# --- acquire (mkdir is the atomic test; a loser sees it exist and retries) ---
$acquired = $false
for ($i = 0; $i -lt 5 -and -not $acquired; $i++) {
    try {
        New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
        Set-Content (Join-Path $lock 'owner.txt') 'WP15'
        $acquired = $true
    } catch { Start-Sleep -Seconds 30 }
}
if (-not $acquired) { throw 'could not acquire gpu.lock' }
L "LOCK ACQUIRED (WP15) after $waited s of waiting"
try {
    if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { throw 'an engine is already loaded (H1)' }
    $h0 = (Get-FileHash $exe -Algorithm SHA256).Hash
    L "exe hash at phase start: $h0"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | ForEach-Object { L "gpu: $_" }

    # --- P: the probe (seconds; F32=1 first — the task's context — then F32=0) ---
    foreach ($f in @('1', '0')) {
        $env:FNX_ROWS_F32 = $f
        $outp = & $probe --sweep 2>&1 | Out-String
        Set-Content "C:\git\ai\orchestration\logs\wp15-run\probe-f32$f.txt" $outp
        L "probe F32=$f done"
        ($outp -split "`n" | Where-Object { $_ -match 'WP15 MODE' }) | ForEach-Object { L "  $_" }
    }
    Remove-Item Env:FNX_ROWS_F32 -ErrorAction SilentlyContinue

    # --- R1: bench + F32 + PROF (steady-decode per-T breakdown + T-mix) ---
    & (Join-Path $scripts 'wp15_bench.ps1') -Tag r1-f32
    if ($LASTEXITCODE -ne 0 -and $LASTEXITCODE) { throw "R1 bench failed ($LASTEXITCODE)" }
    L 'R1 done'

    # --- R2b: GEN 8 + F32 + KTIME + PROF (anchor on this binary) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2b-f32 -F32 1
    L 'R2b done'
    # --- R2c: + FNX_OVER_T1=1 (WP9's flag under F32 — WP16's open cell) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2c-f32-ot1 -F32 1 -OverT1 1
    L 'R2c done'
    # --- R2a: + FNX_OVER_MIN_T=1 (steady T=1/T=2 copy BYTES via the instrumented side kernel) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2a-f32-omt1 -F32 1 -OverMinT 1
    L 'R2a done'
    # --- R2d: + FNX_ARENA_RESERVE_MIB=128 (arena sizing: more slots in VRAM) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2d-f32-res128 -F32 1 -Reserve 128
    L 'R2d done'
    # --- R2e: + FNX_CLOCK_K=3 (eviction hysteresis) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2e-f32-ck3 -F32 1 -ClockK 3
    L 'R2e done'

    $h1 = (Get-FileHash $exe -Algorithm SHA256).Hash
    if ($h1 -ne $h0) { throw "exe hash changed mid-phase: $h0 -> $h1 (A/B invalid)" }
    L "exe hash at phase end: $h1 (unchanged)"
    L 'PHASE1 COMPLETE'
} catch {
    L "PHASE1 FAILED: $_"
    throw
} finally {
    if (Test-Path $lock) {
        $owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
        if ($owner -match 'WP15') { Remove-Item $lock -Recurse -Force; L 'LOCK RELEASED' }
        else { L "lock owner is '$owner' — NOT releasing (not mine)" }
    }
}