# wp20_shapes.ps1 - WP20: the feed-shape differential on truncated prompts (the boundary-vs-internals
# triangulation for the collapse). split_fnx_run.exe's logits mode, two shapes per truncated prompt:
#   pf1  FNX_PREFILL=1 - the batched prompt path (prefill n-1 tokens) + a T=1 window of the last
#   pf0  FNX_PREFILL=0 - the whole prompt through MAXT=16-row windows (the pure window path)
# K=16: no window boundary (pf0 = one 16-row window; pf1 = batch 15 + T=1 window).
# K=17: ONE boundary (pf0 = 16-row window + 1-row window; pf1 = batch 16 + T=1 window) - both
#       shapes' step 0 is a T=1 window at position 16 over a different state history: the clean
#       single-hand-off test.
# K=20: pf0 = 16+4 windows. The continuation is a fabricated .lgr (tok=0 steps): identical feed to
# both shapes, and step 0 is continuation-independent - the shapes compare on their own.
# Outputs: logs/wp20-run/shapes/<case>.lgr; compare with wp20_cmp.py lgr pf0 pf1.
param()
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run = 'C:\git\ai\orchestration\logs\wp20-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$fnxrun = Join-Path $repo 'build\split\split_fnx_run.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$in = Join-Path $run 'inputs'
$out = Join-Path $run 'shapes'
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

$hashBefore = Hash-Of $fnxrun
$status = @()
Acquire-Lock 'shape differential'
try {
    Assert-No-Engine
    foreach ($k in $baseEnv.Keys) { Set-Item "Env:$k" $baseEnv[$k] }
    foreach ($stem in 'ms', 'tr') {
        foreach ($n in 16, 17, 20) {
            foreach ($shape in 'pf0', 'pf1') {
                $pre = if ($shape -eq 'pf0') { '0' } else { '1' }
                Set-Item Env:FNX_PREFILL $pre
                $case = "{0}{1}-{2}" -f $stem, $n, $shape
                $o = Join-Path $out ($case + '.lgr')
                $e = Join-Path $out ($case + '.stderr.txt')
                $t0 = Get-Date
                & $fnxrun $model logits (Join-Path $in ("{0}{1}.bin" -f $stem, $n)) (Join-Path $in ("{0}{1}.fake.lgr" -f $stem, $n)) 1 $o 2> $e | Out-Null
                $rc = $LASTEXITCODE
                $status += ("{0} rc={1} dur={2:N0}s" -f $case, $rc, ((Get-Date) - $t0).TotalSeconds)
                Write-Host $status[-1]
                if ($rc -ne 0) { throw "$case failed (rc=$rc); see $e" }
            }
        }
    }
    $status += ("fnxrun hash {0} -> {1}" -f $hashBefore, (Hash-Of $fnxrun))
} finally {
    Set-Content (Join-Path $out 'STATUS.txt') ($status -join "`n")
    Remove-Item Env:FNX_PREFILL -ErrorAction SilentlyContinue
    Release-Lock
}
Write-Host 'wp20_shapes: done'