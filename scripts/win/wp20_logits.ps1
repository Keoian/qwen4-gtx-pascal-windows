# wp20_logits.ps1 - WP20: the engine-only window-vs-prefill differential for the collapse.
# split_fnx_run.exe's logits mode, three runs on WP18's prompts/continuations (the ref .lgr supplies
# the continuation tokens; T=1 continuation windows, as the validate gate used):
#   pf1ctl    FNX_PREFILL=1 - WP18 c0's shape (batched prefill + last-token window). The control:
#             its math_solve output must be BYTE-IDENTICAL to logs/wp18-run/cfg-c0_default's .drv.lgr
#             (WP18's validate gate proved driver == split_fnx_run on warmup_degen; this re-proves it
#             on the tree WP19 rebuilt - a mismatch would mean the tree's behaviour changed).
#   nopf0-ms  FNX_PREFILL=0 - the whole prompt through MAXT=16-row windows (the pure window path),
#             then the continuation in T=1 windows. If its step 0 is fine but steps 1+ collapse like
#             c0's, the corruption is in the T=1 windows' own state carry-over, not the batched
#             prefill's hand-off. If its step 0 is ALSO broken, the window path corrupts state across
#             its own windows (prefill never involved).
#   nopf0-tr  FNX_PREFILL=0 on translate - the step-0-failing prompt: does the window path fail its
#             step 0 too (prefill-independent) or not (the failure is prefill->window-1 specific)?
# One lock hold for all three runs (three model loads, ~15 min). GPU discipline per RULES.md.
param()
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run = 'C:\git\ai\orchestration\logs\wp20-run'
$run18 = 'C:\git\ai\orchestration\logs\wp18-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$fnxrun = Join-Path $repo 'build\split\split_fnx_run.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$out = Join-Path $run 'logits'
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

function Set-Env([hashtable]$over) {
    foreach ($k in $baseEnv.Keys) { Set-Item "Env:$k" $baseEnv[$k] }
    foreach ($k in $over.Keys) { Set-Item "Env:$k" $over[$k] }
}

$hashBefore = Hash-Of $fnxrun
$status = @()
Acquire-Lock 'logits differential'
try {
    Assert-No-Engine
    $runs = @(
        @{ name = 'pf1ctl-ms';   prompt = 'math_solve'; prefill = '1' },
        @{ name = 'nopf0-ms';    prompt = 'math_solve'; prefill = '0' },
        @{ name = 'nopf0-tr';    prompt = 'translate';  prefill = '0' }
    )
    foreach ($r in $runs) {
        Set-Env @{ FNX_PREFILL = $r.prefill }
        $o = Join-Path $out ("{0}.lgr" -f $r.name)
        $e = Join-Path $out ("{0}.stderr.txt" -f $r.name)
        Write-Host ("{0}: split_fnx_run logits {1} (FNX_PREFILL={2}) ..." -f $r.name, $r.prompt, $r.prefill)
        $t0 = Get-Date
        & $fnxrun $model logits (Join-Path $run18 ("prompts\" + $r.prompt + ".bin")) (Join-Path $run18 ("ref\" + $r.prompt + ".lgr")) 1 $o 2> $e | Out-Null
        $rc = $LASTEXITCODE
        $status += ("{0} rc={1} dur={2:N0}s -> {3}" -f $r.name, $rc, ((Get-Date) - $t0).TotalSeconds, $o)
        Write-Host $status[-1]
        if ($rc -ne 0) { break }
    }
    # the control's byte-identity vs WP18's c0 driver dump
    $a = Join-Path $out 'pf1ctl-ms.lgr'
    $b = Join-Path $run18 'cfg-c0_default\math_solve.drv.lgr'
    if ((Test-Path $a) -and (Test-Path $b)) {
        $ha = (Get-FileHash $a -Algorithm SHA256).Hash
        $hb = (Get-FileHash $b -Algorithm SHA256).Hash
        $status += ("control byte-identity vs WP18 c0: {0} ({1} vs {2})" -f $(if ($ha -eq $hb) { 'IDENTICAL' } else { 'DIFFERENT' }), $ha.Substring(0, 16), $hb.Substring(0, 16))
    }
    $status += ("fnxrun hash {0} -> {1}" -f $hashBefore, (Hash-Of $fnxrun))
} finally {
    Set-Content (Join-Path $out 'STATUS.txt') ($status -join "`n")
    $status | ForEach-Object { Write-Host $_ }
    Remove-Item Env:FNX_PREFILL -ErrorAction SilentlyContinue
    Release-Lock
}
Write-Host 'wp20_logits: done'