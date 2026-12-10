# wp20_bench.ps1 - WP20: the bench with the recommended flags (the launch prompt's report item):
# FNX_ROWS_F32=1 FNX_ROWS_GU_G=4 FNX_PF_F32=1 FNX_PF_JOBV=4, via WP4's bench.ps1 (serve, 512-id
# prompt read + 128-token write, greedy). One lock hold. The fix adds one tiny fold launch per layer
# per window - this measures what it costs (WP19's gate-config numbers: 25.5 write at F32+GU_G).
param()
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run = 'C:\git\ai\orchestration\logs\wp20-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'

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
        $p = Get-Process strata-split-1,split_fnx_run -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Write-Host ("[{0}] engine process(es) still running - waiting 60 s" -f (Get-Date -Format 'HH:mm:ss'))
        Start-Sleep -Seconds 60
    }
    foreach ($n in 'strata-split-1','split_fnx_run') {
        if (Get-Process $n -ErrorAction SilentlyContinue) { throw "$n is already running (H1)" }
    }
    $freeMB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    Write-Host ("free RAM: {0} MiB" -f $freeMB)
    if ($freeMB -lt 18000) { throw "free RAM $freeMB MiB < 18000 - the engine load needs the box" }
}

$status = @()
Acquire-Lock 'wp20 bench'
try {
    Assert-No-Engine
    $env:FNX_ROWS_F32 = '1'
    $env:FNX_ROWS_GU_G = '4'
    $env:FNX_PF_F32 = '1'
    $env:FNX_PF_JOBV = '4'
    $t0 = Get-Date
    & (Join-Path $repo 'scripts\win\bench.ps1') -Tag wp20 2>&1 | Tee-Object -FilePath (Join-Path $run 'bench-wp20.txt') | ForEach-Object { Write-Host $_ }
    $status += ("bench dur={0:N0}s" -f ((Get-Date) - $t0).TotalSeconds)
} catch {
    $status += ("FAILED: " + $_.Exception.Message)
    Write-Host $status[-1]
} finally {
    Set-Content (Join-Path $run 'bench-STATUS.txt') ($status -join "`n")
    foreach ($k in 'FNX_ROWS_F32','FNX_ROWS_GU_G','FNX_PF_F32','FNX_PF_JOBV') { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    Release-Lock
}
Write-Host 'wp20_bench: done'