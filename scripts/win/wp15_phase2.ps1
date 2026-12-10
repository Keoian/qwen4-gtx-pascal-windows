# wp15_phase2.ps1 — WP15's GEN-8 family + the OVER_T1 bench check, one GPU-lock hold: wait for the lock ->
# acquire (owner WP15) -> R2b (anchor), R2c (OVER_T1), R2a (OVER_MIN_T=1: steady T=1/T=2 copy BYTES),
# R2d (RESERVE=128: arena sizing), R2e (CLOCK_K=3: policy), R1b (bench F32+OVER_T1: parity + the gate) ->
# exe-hash verify -> release in finally. Waits for the engine process to exit between runs (phase 1's
# H1 race). Abort-on-failure; the lock releases either way. Log: logs\wp15-run\phase2.log.
$ErrorActionPreference = 'Stop'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$log = 'C:\git\ai\orchestration\logs\wp15-run\phase2.log'
New-Item -ItemType Directory -Force -Path (Split-Path $log) | Out-Null
function L([string]$m) { $line = "$(Get-Date -Format 'HH:mm:ss') $m"; Add-Content $log $line; Write-Host $line }
function WaitEngineGone {
    $t = 0
    while (Get-Process strata-split-1 -ErrorAction SilentlyContinue) {
        if ($t -ge 300) { throw 'strata-split-1 still alive after 300 s' }
        Start-Sleep -Seconds 5
        $t += 5
    }
    Start-Sleep -Seconds 3   # the driver's memory teardown lag
}
$scripts = 'C:\git\ai\Scream-1070\scripts\win'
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
    WaitEngineGone
    $h0 = (Get-FileHash $exe -Algorithm SHA256).Hash
    L "exe hash at phase start: $h0"
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader | ForEach-Object { L "gpu: $_" }

    # --- R2b: GEN 8 + F32 + KTIME + PROF (anchor on this binary: T=1 steady cache/window) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2b-f32 -F32 1
    WaitEngineGone
    L 'R2b done'
    # --- R2c: + FNX_OVER_T1=1 (WP9's flag under F32 — WP16's open cell; the T=1 lever) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2c-f32-ot1 -F32 1 -OverT1 1
    WaitEngineGone
    L 'R2c done'
    # --- R2a: + FNX_OVER_MIN_T=1 (steady T=1/T=2 copy BYTES via the instrumented side kernel) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2a-f32-omt1 -F32 1 -OverMinT 1
    WaitEngineGone
    L 'R2a done'
    # --- R2d: + FNX_ARENA_RESERVE_MIB=128 (arena sizing: more expert slots in VRAM) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2d-f32-res128 -F32 1 -Reserve 128
    WaitEngineGone
    L 'R2d done'
    # --- R2e: + FNX_CLOCK_K=3 (eviction hysteresis) ---
    & (Join-Path $scripts 'wp15_ktime.ps1') -Tag r2e-f32-ck3 -F32 1 -ClockK 3
    WaitEngineGone
    L 'R2e done'
    # --- R1b: bench + F32 + OVER_T1 (the gate run: parity vs R1's tokens + no regression) ---
    & (Join-Path $scripts 'wp15_bench.ps1') -Tag r1b-f32-ot1 -F32 1 -OverT1 1
    WaitEngineGone
    L 'R1b done'

    $h1 = (Get-FileHash $exe -Algorithm SHA256).Hash
    if ($h1 -ne $h0) { throw "exe hash changed mid-phase: $h0 -> $h1 (A/B invalid)" }
    L "exe hash at phase end: $h1 (unchanged)"
    L 'PHASE2 COMPLETE'
} catch {
    L "PHASE2 FAILED: $_"
    throw
} finally {
    if (Test-Path $lock) {
        $owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
        if ($owner -match 'WP15') { Remove-Item $lock -Recurse -Force; L 'LOCK RELEASED' }
        else { L "lock owner is '$owner' — NOT releasing (not mine)" }
    }
}