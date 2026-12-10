# wp22_sweep.ps1 - WP22: re-gate every knob config on the FIXED binary (WP20's k_moe_fold fix,
# strata-split-1.exe sha256 pinned at driver start and re-checked after every run) with WP21's
# tools. Every decode-side parity/quality verdict before WP20 is VOID: the 1-card ring_sum skipped
# the MoE fold, so every decode window dropped every layer's FFN output.
#
# Configs (the launch prompt's list):
#   default | rows_f32 | f32_g4 | f32_g8 | pf | full | full_ot1 | full_skip8
# Per config:
#   eval_gate.ps1   - teacher-forced top-1 / KL vs the llama.cpp CPU fp32 reference, 21 real prompts
#   bench_text.ps1 x2 - real-text (long_med) read/write tok/s + draft acceptance + decoded text
# Continuity:
#   bench.ps1 x2 on default and x2 on full (WP4's synthetic 512-id path; vs WP4/WP16b/WP19/WP20)
#
# GPU discipline (RULES.md): eval_gate/bench_text acquire and release gpu.lock themselves (owner
# "WP21 ..."); bench.ps1 has NO lock logic, so this driver wraps every bench.ps1 call in a lock
# hold (owner "WP22 ...") with the H1 + free-RAM checks. Everything runs strictly sequentially -
# a llama.cpp CPU step (the tokenizer verify/decode) is never concurrent with an engine (the tools
# order those outside their engine phases by design; this driver never overlaps two runs at all).
#
# Every step runs as a child pwsh process: all of its output (Write-Host included, PS7 `*>`) is
# captured to the step's console log, env changes cannot leak between configs, and a throw in one
# step cannot kill the sweep. Steps are resumable: an existing final artifact (verdict.txt /
# STATUS / parsed bench lines) skips the step, so a restart after an interruption only redoes what
# did not finish.
#
# Usage:
#   pwsh scripts\win\wp22_sweep.ps1                      # the whole matrix (~2 h)
#   pwsh scripts\win\wp22_sweep.ps1 -Only f32_g4,full    # a subset of configs
#   pwsh scripts\win\wp22_sweep.ps1 -SkipGates           # benches only
#   pwsh scripts\win\wp22_sweep.ps1 -SkipBenches         # gates only
#   pwsh scripts\win\wp22_sweep.ps1 -SkipContinuity      # no bench.ps1 continuity runs
param(
    [string]$Only = '',
    [switch]$SkipGates,
    [switch]$SkipBenches,
    [switch]$SkipContinuity
)
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run  = 'C:\git\ai\orchestration\logs\wp22-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$exe  = Join-Path $repo 'build\split\strata-split-1.exe'
New-Item -ItemType Directory -Force -Path $run | Out-Null
$dlog = Join-Path $run 'driver.log'

function Log([string]$msg) {
    $line = '[{0}] {1}' -f (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), $msg
    Write-Host $line
    Add-Content -Path $dlog -Value $line -Encoding ascii
}

$baseHash = (Get-FileHash $exe -Algorithm SHA256).Hash
Log ('SWEEP START pid={0} binary sha256={1} mtime={2}' -f $PID, $baseHash, (Get-Item $exe).LastWriteTime)

$configs = [ordered]@{
    default    = ''
    rows_f32   = 'FNX_ROWS_F32=1'
    f32_g4     = 'FNX_ROWS_F32=1;FNX_ROWS_GU_G=4'
    f32_g8     = 'FNX_ROWS_F32=1;FNX_ROWS_GU_G=8'
    pf         = 'FNX_PF_F32=1;FNX_PF_JOBV=4'
    full       = 'FNX_ROWS_F32=1;FNX_ROWS_GU_G=4;FNX_PF_F32=1;FNX_PF_JOBV=4'
    full_ot1   = 'FNX_ROWS_F32=1;FNX_ROWS_GU_G=4;FNX_PF_F32=1;FNX_PF_JOBV=4;FNX_OVER_T1=1'
    full_skip8 = 'FNX_ROWS_F32=1;FNX_ROWS_GU_G=4;FNX_PF_F32=1;FNX_PF_JOBV=4;FNX_DRAFT_SKIP=8'
}
if ($Only) {
    $want = $Only.Split(',') | ForEach-Object { $_.Trim() }
    $kept = [ordered]@{}
    foreach ($k in $configs.Keys) { if ($k -in $want) { $kept[$k] = $configs[$k] } }
    if ($kept.Count -eq 0) { throw "-Only matched nothing: $Only" }
    $configs = $kept
}

function Check-Hash([string]$stage) {
    $h = (Get-FileHash $exe -Algorithm SHA256).Hash
    if ($h -ne $baseHash) { Log "WARNING: binary hash CHANGED at ${stage}: $baseHash -> $h" }
}

function Assert-No-Engine([string]$why) {
    $deadline = (Get-Date).AddMinutes(30)
    while ((Get-Date) -lt $deadline) {
        $p = Get-Process strata-split-1,split_fnx_run,eval_drv,wp18_drv -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Log "engine process(es) still running - waiting 60 s [$why]"
        Start-Sleep -Seconds 60
    }
    if (Get-Process strata-split-1,split_fnx_run,eval_drv,wp18_drv -ErrorAction SilentlyContinue) {
        throw "an engine/driver is already loaded (H1) [$why]"
    }
    $freeMB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    Log "free RAM: $freeMB MiB [$why]"
    if ($freeMB -lt 18000) { throw "free RAM $freeMB MiB < 18000 - the engine load needs the box [$why]" }
}

function Acquire-Lock([string]$why) {
    $deadline = (Get-Date).AddMinutes(240)
    while ($true) {
        try {
            New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
            Set-Content (Join-Path $lock 'owner.txt') "WP22 ($why)"
            Log "gpu.lock acquired: $why"
            return
        } catch {
            $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
            Log "gpu.lock held by $owner - waiting 30 s"
            if ((Get-Date) -ge $deadline) { throw 'gpu.lock: timed out after 240 min' }
            Start-Sleep -Seconds 30
        }
    }
}

function Release-Lock {
    $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
    if ($owner -match 'WP22') {
        Remove-Item $lock -Recurse -Force
        Log 'gpu.lock released'
    }
}

# ---- one gate run (eval_gate self-locks; the driver relinks against the current objects itself) --
function Run-Gate([string]$name, [string]$envset) {
    $rd = Join-Path $run "gate-$name"
    if (Test-Path (Join-Path $rd 'verdict.txt')) { Log "gate $name : verdict.txt exists - skip"; return }
    New-Item -ItemType Directory -Force -Path $rd | Out-Null
    $console = Join-Path $rd 'console.log'
    $gargs = @('-NoProfile', '-File', (Join-Path $repo 'scripts\win\eval_gate.ps1'), '-Tag', "wp22-$name", '-RunDir', $rd)
    if ($envset) { $gargs += @('-EnvSet', $envset) }
    Log "gate $name : start EnvSet='$envset' console=$console"
    $t0 = Get-Date
    $rc = 0
    try { & pwsh @gargs *> $console; $rc = $LASTEXITCODE }
    catch { $rc = -1; Log "gate $name : EXCEPTION $($_.Exception.Message)" }
    $dur = ((Get-Date) - $t0).TotalSeconds
    $verdict = if (Test-Path (Join-Path $rd 'verdict.txt')) { (Get-Content (Join-Path $rd 'verdict.txt') -Raw).Trim() } else { 'NO VERDICT' }
    Log ("gate {0} : rc={1} dur={2:N0}s {3}" -f $name, $rc, $dur, $verdict)
    Check-Hash "gate-$name"
}

# ---- one real-text bench (bench_text self-locks; its artifacts are relocated into wp22-run) ------
function Run-BenchText([string]$name, [string]$envset, [int]$rep) {
    $tag = "wp22-$name-r$rep"
    $dst = Join-Path $run "benchtext-$name-r$rep"
    if (Test-Path (Join-Path $dst 'STATUS')) { Log "benchtext $name r$rep : STATUS exists - skip"; return }
    $src = Join-Path 'C:\git\ai\orchestration\logs\wp21-run' "benchtext-$tag"
    $console = Join-Path $run "benchtext-$name-r$rep.console.log"
    $bargs = @('-NoProfile', '-File', (Join-Path $repo 'scripts\win\bench_text.ps1'), '-Tag', $tag)
    if ($envset) { $bargs += @('-EnvSet', $envset) }
    Log "benchtext $name r$rep : start EnvSet='$envset'"
    $t0 = Get-Date
    $rc = 0
    try { & pwsh @bargs *> $console; $rc = $LASTEXITCODE }
    catch { $rc = -1; Log "benchtext $name r$rep : EXCEPTION $($_.Exception.Message)" }
    $dur = ((Get-Date) - $t0).TotalSeconds
    if (Test-Path $src) {
        if (Test-Path $dst) { Remove-Item $dst -Recurse -Force }
        Move-Item $src $dst
        Log ("benchtext {0} r{1} : rc={2} dur={3:N0}s -> {4}" -f $name, $rep, $rc, $dur, $dst)
    } else {
        Log ("benchtext {0} r{1} : rc={2} dur={3:N0}s (no artifact dir at {4} - see {5})" -f $name, $rep, $rc, $dur, $src, $console)
    }
    Check-Hash "benchtext-$name-r$rep"
}

# ---- one synthetic continuity bench (bench.ps1 has NO lock logic -> the driver wraps it) ---------
function Run-Bench([string]$name, [string]$envset, [int]$rep) {
    $logf = Join-Path $run "bench-$name-r$rep.log"
    if ((Test-Path $logf) -and (Select-String -Path $logf -Pattern '^writing:' -Quiet)) {
        Log "bench $name r$rep : parsed lines exist - skip"; return
    }
    $flagKeys = @()
    if ($envset) {
        foreach ($kv in $envset.Split(';')) {
            if ($kv.Trim()) {
                $i = $kv.IndexOf('=')
                $k = $kv.Substring(0, $i).Trim(); $v = $kv.Substring($i + 1).Trim()
                $flagKeys += $k
                Set-Item "Env:$k" $v
            }
        }
    }
    Log "bench $name r$rep : start EnvSet='$envset' (driver-held lock)"
    $t0 = Get-Date
    $rc = 0
    Acquire-Lock "bench $name r$rep"
    try {
        Assert-No-Engine "bench $name r$rep"
        & pwsh -NoProfile -File (Join-Path $repo 'scripts\win\bench.ps1') -Tag "wp22-$name-r$rep" *> $logf
        $rc = $LASTEXITCODE
        # let the engine fully exit before releasing the lock (H1/RAM hygiene)
        $deadline = (Get-Date).AddMinutes(5)
        while ((Get-Date) -lt $deadline) {
            $p = Get-Process strata-split-1 -ErrorAction SilentlyContinue
            if (-not $p) { break }
            Start-Sleep -Seconds 5
        }
    } catch {
        $rc = -1; Log "bench $name r$rep : EXCEPTION $($_.Exception.Message)"
    } finally {
        foreach ($k in $flagKeys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
        Release-Lock
    }
    $dur = ((Get-Date) - $t0).TotalSeconds
    $parsed = @(Select-String -Path $logf -Pattern '^(prompt:|writing:)' -ErrorAction SilentlyContinue | ForEach-Object { $_.Line })
    Log ("bench {0} r{1} : rc={2} dur={3:N0}s | {4}" -f $name, $rep, $rc, $dur, ($parsed -join ' | '))
    Check-Hash "bench-$name-r$rep"
}

# ---- the matrix ----------------------------------------------------------------------------------
foreach ($name in $configs.Keys) {
    $envset = $configs[$name]
    if (-not $SkipGates)   { Run-Gate $name $envset }
    if (-not $SkipBenches) { Run-BenchText $name $envset 1; Run-BenchText $name $envset 2 }
}
if (-not $SkipContinuity) {
    foreach ($rep in 1..2) { Run-Bench 'default' $configs['default'] $rep }
    foreach ($rep in 1..2) { Run-Bench 'full'    $configs['full']    $rep }
}
Check-Hash 'end'
Log "SWEEP COMPLETE binary sha256=$baseHash"