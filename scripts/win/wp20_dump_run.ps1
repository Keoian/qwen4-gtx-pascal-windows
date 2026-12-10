# wp20_dump_run.ps1 - WP20: build the per-layer dump driver (under the lock - an engine build) and
# run it over the 4-prompt manifest: the c0-shape teacher-forced windows 0..3 (batch prefill + the
# first four T=1 windows, dumped via the engine's public dump callback = eager) AND the pf0-shape
# whole-prompt windows (the pure window path). Outputs under logs/wp20-run/dump/:
#   <name>.drv.lgr / .drv.greedy  - as wp18's driver wrote them (eager now)
#   <name>.dumpbin                - the c0-shape per-layer tensors (windows 0..3)
#   <name>.pf0dump                - the pf0-shape per-layer tensors (windows 1000+)
# Then the reference side (wp20_refdump, CPU-only, no lock) runs separately into logs/wp20-run/refdump/.
param(
    [int]$Nwin = 4
)
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run = 'C:\git\ai\orchestration\logs\wp20-run'
$run18 = 'C:\git\ai\orchestration\logs\wp18-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$drvsrc = Join-Path $repo 'scripts\win\wp20_dump_drv\wp20_dump_drv.cpp'
$manifest = Join-Path $run 'manifest4.txt'
$out = Join-Path $run 'dump'
New-Item -ItemType Directory -Force -Path $out | Out-Null

$baseEnv = [ordered]@{
    FNX_SH_IN = '0'
    FNX_P100_DMA = '0'
    FNX_P100_ATTN_DEC = '1'
    FNX_ARENA_RESERVE_MIB = '256'
    FNX_PF_STAGE_MIB = '128'
    FNX_EXPERT_PROFILE = (Join-Path $repo 'engine\data\expert-routes-q35.bin')
    FNX_MAX_CTX = '4096'
}

function Hash-Of([string]$path) { (Get-FileHash $path -Algorithm SHA256).Hash.Substring(0, 16) }

function Acquire-Lock([string]$why) {
    $deadline = (Get-Date).AddMinutes(240)
    while ((Get-Date) -lt $deadline) {
        try {
            New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
            Set-Content (Join-Path $lock 'owner.txt') "WP20 ($why)"
            Write-Host ("[{0}] gpu.lock acquired: {1}" -f (Get-Date -Format 'HH:mm:ss'), $why)
            return
        } catch {
            $owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
            Write-Host ("[{0}] gpu.lock held by {1} - waiting 30 s" -f (Get-Date -Format 'HH:mm:ss'), $owner)
            Start-Sleep -Seconds 30
        }
    }
    throw 'gpu.lock: timed out after 240 min'
}

function Release-Lock {
    $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
    if ($owner -match 'WP20') {
        Remove-Item $lock -Recurse -Force
        Write-Host ("[{0}] gpu.lock released" -f (Get-Date -Format 'HH:mm:ss'))
    }
}

function Assert-No-Engine {
    $deadline = (Get-Date).AddMinutes(30)
    while ((Get-Date) -lt $deadline) {
        $p = Get-Process strata-split-1,split_fnx_run,wp18_drv,wp20_dump_drv -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Write-Host ("[{0}] engine process(es) still running - waiting 60 s" -f (Get-Date -Format 'HH:mm:ss'))
        Start-Sleep -Seconds 60
    }
    foreach ($n in 'strata-split-1','split_fnx_run','wp18_drv','wp20_dump_drv') {
        if (Get-Process $n -ErrorAction SilentlyContinue) { throw "$n is already running (H1)" }
    }
    $freeMB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    Write-Host ("free RAM: {0} MiB" -f $freeMB)
    if ($freeMB -lt 18000) { throw "free RAM $freeMB MiB < 18000 - the engine load needs the box" }
}

$status = @()
Acquire-Lock 'dump-driver build+run'
try {
    Assert-No-Engine
    Write-Host 'building wp20_dump_drv ...'
    $t0 = Get-Date
    & (Join-Path $repo 'scripts\win\wp20_build_dumpdrv.ps1')
    if ($LASTEXITCODE -ne 0) { throw 'the dump-driver build failed' }
    $drv = Join-Path $env:TEMP 'opencode\wp20\wp20_dump_drv.exe'
    $hashDrv = Hash-Of $drv
    $status += ("drv built {0} in {1:N0}s hash {2}" -f $drv, ((Get-Date) - $t0).TotalSeconds, $hashDrv)
    Write-Host $status[-1]

    foreach ($k in $baseEnv.Keys) { Set-Item "Env:$k" $baseEnv[$k] }
    Write-Host "running wp20_dump_drv (Nwin=$Nwin) ..."
    $t1 = Get-Date
    & $drv $model $manifest $out (Join-Path $run18 'cont') $Nwin 1> (Join-Path $out 'stdout.txt') 2> (Join-Path $out 'stderr.txt')
    $rc = $LASTEXITCODE
    $status += ("drv run rc={0} dur={1:N0}s hash-after {2}" -f $rc, ((Get-Date) - $t1).TotalSeconds, (Hash-Of $drv))
    Write-Host $status[-1]
    if ($rc -ne 0) { throw "wp20_dump_drv failed (rc=$rc); see $out" }
} finally {
    Set-Content (Join-Path $out 'STATUS.txt') ($status -join "`n")
    foreach ($k in $baseEnv.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    Release-Lock
}
Write-Host 'wp20_dump_run: done'