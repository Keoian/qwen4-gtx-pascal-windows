# wp20_sweep.ps1 - WP20: the acceptance sweep - the fixed engine (wp20_fixdrv.exe, built by
# wp20_fixrun.ps1 against the patched tree) over WP18's full 21-prompt manifest, teacher-forced +
# greedy, analysed with WP18's own wp18_analyze.py into the same table format. Gate: aggregate
# teacher-forced top-1 vs the reference > 90% (WP18's c0 was 23.19%). One lock hold (~10 min).
param()
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run = 'C:\git\ai\orchestration\logs\wp20-run'
$run18 = 'C:\git\ai\orchestration\logs\wp18-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$drv = Join-Path $env:TEMP 'opencode\wp20\wp20_fixdrv.exe'
$sdir = Join-Path $run 'sweepdir'          # the wp18_analyze.py layout
$cfg = Join-Path $sdir 'cfg-c0_fixed'

if (-not (Test-Path $drv)) { throw "wp20_fixdrv.exe not found - run wp20_fixrun.ps1 first" }
New-Item -ItemType Directory -Force -Path $cfg | Out-Null
# the analyze layout: ref/, cont/, manifest.txt beside cfg-c0_fixed/
foreach ($d in 'ref', 'cont') {
    $dst = Join-Path $sdir $d
    New-Item -ItemType Directory -Force -Path $dst | Out-Null
    Copy-Item (Join-Path $run18 "$d\*") $dst -Force
}
Copy-Item (Join-Path $run18 'manifest.txt') $sdir -Force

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
        $p = Get-Process strata-split-1,split_fnx_run,wp18_drv,wp20_dump_drv,wp20_fixdrv -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Write-Host ("[{0}] engine process(es) still running - waiting 60 s" -f (Get-Date -Format 'HH:mm:ss'))
        Start-Sleep -Seconds 60
    }
    foreach ($n in 'strata-split-1','split_fnx_run','wp18_drv','wp20_dump_drv','wp20_fixdrv') {
        if (Get-Process $n -ErrorAction SilentlyContinue) { throw "$n is already running (H1)" }
    }
    $freeMB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    Write-Host ("free RAM: {0} MiB" -f $freeMB)
    if ($freeMB -lt 18000) { throw "free RAM $freeMB MiB < 18000 - the engine load needs the box" }
}

$status = @()
Acquire-Lock 'wp20 acceptance sweep'
try {
    Assert-No-Engine
    foreach ($k in $baseEnv.Keys) { Set-Item "Env:$k" $baseEnv[$k] }
    $hashBefore = Hash-Of $drv
    Write-Host "sweeping the 21 prompts with the fixed driver ..."
    $t0 = Get-Date
    & $drv $model (Join-Path $run18 'manifest.txt') $cfg (Join-Path $run18 'cont') 64 1> (Join-Path $cfg 'stdout.txt') 2> (Join-Path $cfg 'stderr.txt')
    $rc = $LASTEXITCODE
    $status += ("sweep rc={0} dur={1:N0}s drv={2}->{3}" -f $rc, ((Get-Date) - $t0).TotalSeconds, $hashBefore, (Hash-Of $drv))
    Write-Host $status[-1]
    if ($rc -ne 0) { throw 'the sweep failed' }
    # the analysis, in WP18's own format
    $py = Join-Path $repo 'scripts\win\wp18_analyze.py'
    & python $py $sdir --configs c0_fixed 2>&1 | Tee-Object -FilePath (Join-Path $run 'sweep-all-summary.txt') | Select-Object -First 6 | ForEach-Object { Write-Host $_ }
    $status += 'analysis: sweep-all-summary.txt + sweepdir\analysis.md'
} catch {
    $status += ("FAILED: " + $_.Exception.Message)
    Write-Host $status[-1]
} finally {
    Set-Content (Join-Path $run 'sweep-STATUS.txt') ($status -join "`n")
    foreach ($k in $baseEnv.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    Release-Lock
}
Write-Host 'wp20_sweep: done'