# wp17_run_all.ps1 — WP17's measurement sequence under ONE GPU-lock hold:
#   wait for gpu.lock to be free (30 s polls, RULES.md) -> acquire ->
#   Run A:  bench shape, instrumentation on, experts in place (wp17_prefill.ps1 -Tag run-a)
#   Run A2: same + FNX_PF_JOBV=4 (the expert kernel's own "next step's loads ahead" prefetch mode)
#   Run B:  same + FNX_PF_STAGE_ROWS=512 (experts staged through the copy engine) -> run-b
#   Run C:  wp17_gemm.exe (default shapes, then the engine's own shapes from run-a's GEMM_LOG)
#   -> release. Hashes recorded per run; the driver aborts (and releases) if the binary changes.
# Progress -> logs\wp17-run\driver.log. The engine runs are the only GPU work held; no editing between.
$ErrorActionPreference = 'Stop'
$orch = 'C:\git\ai\orchestration'
$lock = Join-Path $orch 'gpu.lock'
$art = Join-Path $orch 'logs\wp17-run'
New-Item -ItemType Directory -Force -Path $art | Out-Null
$drv = Join-Path $art 'driver.log'
function Log([string]$m) { "$(Get-Date -Format 'HH:mm:ss') $m" | Add-Content $drv; Write-Host $m }

# ---- wait for the lock ----
$waited = 0
while ($true) {
    if (-not (Test-Path $lock)) {
        try {
            New-Item -ItemType Directory -Path $lock | Out-Null
            'WP17' | Set-Content (Join-Path $lock 'owner.txt')
            break
        } catch { Start-Sleep -Seconds 30; $waited += 30; continue }
    }
    Start-Sleep -Seconds 30
    $waited += 30
    if ($waited -gt 7200) { Log 'ERROR: waited 2 h for the lock; giving up'; exit 1 }
    if ($waited % 300 -lt 30) { Log "waiting for the GPU lock... ($waited s)" }
}
Log "lock acquired after $waited s"

function Release-Lock {
    if (Test-Path $lock) {
        $o = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
        if ($o -eq 'WP17') { Remove-Item $lock -Recurse -Force; Log 'lock released' }
        else { Log "WARNING: lock owner is '$o', not releasing" }
    }
}

function Wait-Engine([string]$what) {
    for ($i = 0; $i -lt 60; ++$i) {
        $p = Get-Process strata-split-1 -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Start-Sleep -Seconds 2
    }
    if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { Log "WARNING: $what — strata-split-1 still alive after 120 s" }
    # the box runs at the RAM ceiling (WP4: 2 MiB min free): let the released pinned/mapped memory settle
    Start-Sleep -Seconds 20
    $os = Get-CimInstance Win32_OperatingSystem
    Log "$what — free RAM now $([math]::Round($os.FreePhysicalMemory / 1MB, 1)) GiB"
}

try {
    $exe = 'C:\git\ai\Scream-1070\build\split\strata-split-1.exe'
    $h0 = (Get-FileHash $exe -Algorithm SHA256).Hash
    Log "binary: $h0"

    # ---- Run A: in place (the task's measurement of record) ----
    Log 'Run A start'
    & 'C:\git\ai\Scream-1070\scripts\win\wp17_prefill.ps1' -Tag run-a
    Wait-Engine 'run-a'
    $hA = (Get-Content (Join-Path $art 'run-a\run-info.txt') | Select-String 'hash=').Line
    Log "Run A done ($hA)"

    # ---- Run A2: the expert kernel's own prefetch mode (jobv4: the next step's loads ahead) ----
    Log 'Run A2 start (FNX_PF_JOBV=4)'
    & 'C:\git\ai\Scream-1070\scripts\win\wp17_prefill.ps1' -Tag run-a2 -Jobv 4
    Wait-Engine 'run-a2'
    Log 'Run A2 done'

    # ---- Run B: staged (the discriminating A/B) ----
    $hNow = (Get-FileHash $exe -Algorithm SHA256).Hash
    if ($hNow -ne $h0) { Log "ERROR: binary changed mid-sequence ($h0 -> $hNow); aborting"; exit 1 }
    Log 'Run B start (FNX_PF_STAGE_ROWS=512)'
    & 'C:\git\ai\Scream-1070\scripts\win\wp17_prefill.ps1' -Tag run-b -StageRows 512
    Wait-Engine 'run-b'
    Log 'Run B done'

    # ---- Run C: the cuBLAS rate probe ----
    $wp = Join-Path $env:TEMP 'opencode\wp17'
    $gem = Join-Path $wp 'wp17_gemm.exe'
    if (-not (Test-Path $gem)) { Log 'ERROR: wp17_gemm.exe missing (run wp17_mk.bat)'; exit 1 }
    $cdir = Join-Path $art 'run-c'
    New-Item -ItemType Directory -Force -Path $cdir | Out-Null
    Push-Location $wp
    Log 'Run C: default shapes'
    & $gem 2>&1 | Set-Content (Join-Path $cdir 'gemm-default.txt')
    # the engine's own shapes from run A's GEMM_LOG
    $shapes = @()
    if (Test-Path (Join-Path $art 'run-a\stderr.txt')) {
        $mm = Select-String -Path (Join-Path $art 'run-a\stderr.txt') -Pattern 'pf_gemm: rows (\d+) cols (\d+) C (\d+) ldo' |
            ForEach-Object { $_.Matches[0].Groups[1].Value + ' ' + $_.Matches[0].Groups[2].Value + ' ' + $_.Matches[0].Groups[3].Value } |
            Select-Object -Unique
        $shapes = @($mm)
    }
    if ($shapes.Count -gt 0) {
        $flat = @()
        foreach ($s in $shapes) { $flat += $s -split ' ' }
        Log "Run C: $($shapes.Count) engine shapes"
        & $gem @flat 2>&1 | Set-Content (Join-Path $cdir 'gemm-engine-shapes.txt')
    } else {
        Log 'Run C: no pf_gemm lines found in run-a stderr (GEMM_LOG off?) — defaults only'
    }
    Pop-Location
    Log 'Run C done'

    $hEnd = (Get-FileHash $exe -Algorithm SHA256).Hash
    Log "sequence complete (binary $hEnd)"
} catch {
    Log "ERROR: $_"
} finally {
    Release-Lock
}