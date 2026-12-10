# wp18_sweep.ps1 - WP18: the GPU phase of the FP32-path quality gate. Modes:
#   -Mode prep      cont\ from the reference's .greedy files (no GPU)
#   -Mode validate  the driver gate: wp18_drv's .lgr must be byte-identical to split_fnx_run.exe
#                   logits on warmup_degen (same objects, same env, FNX_PREFILL=1, T=1)
#   -Mode sweep     the driver over all 21 prompts, one process per config
#   -Mode warmup    the serve-mode degenerate warm-up reproduction (bench.ps1's exact request),
#                   one run per config, tokens captured
#   -Mode all       prep + validate + sweep + warmup
#
# GPU discipline (RULES.md): the lock is acquired per run and released between them (WP15 is
# active); the engine binary's hash is recorded before and after every run (WP16's pin pattern -
# WP15 may rebuild); no engine may be loaded already (H1); free RAM is checked before each load
# (the engine fills the 32 GB box).
param(
    [string]$Mode = 'all',
    [string]$Configs = 'c0_default,c0b_attn0,c1_pff32,c2_pff32_jobv4,c3_rowsf32_g4,c4_all'
)
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run = 'C:\git\ai\orchestration\logs\wp18-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$drv = Join-Path $env:TEMP 'opencode\wp18\wp18_drv.exe'
$fnxrun = Join-Path $repo 'build\split\split_fnx_run.exe'
$serve = Join-Path $repo 'build\split\strata-split-1.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = Join-Path $repo 'engine\data\draft_vocab_en.bin'
$manifest = Join-Path $run 'manifest.txt'
$mini = Join-Path $run 'manifest_mini.txt'

# the base env: bench.ps1's set (what WP13/16/17 measured on), plus FNX_MAX_CTX=4096 so the
# driver's engine ctx equals serve's. FNX_CPU_EXPERTS is deliberately NOT set: with FNX_P100_DMA=0
# it is off anyway ("off on card"), and the driver's path never starts the CPU pool.
$baseEnv = [ordered]@{
    FNX_SH_IN = '0'
    FNX_P100_DMA = '0'
    FNX_P100_ATTN_DEC = '1'
    FNX_ARENA_RESERVE_MIB = '256'
    FNX_PF_STAGE_MIB = '128'
    FNX_EXPERT_PROFILE = (Join-Path $repo 'engine\data\expert-routes-q35.bin')
    FNX_MAX_CTX = '4096'
}
$cfgEnv = [ordered]@{
    c0_default        = @{}
    c0b_attn0         = @{ FNX_P100_ATTN_DEC = '0' }
    c1_pff32          = @{ FNX_PF_F32 = '1' }
    c2_pff32_jobv4    = @{ FNX_PF_F32 = '1'; FNX_PF_JOBV = '4' }
    c3_rowsf32_g4     = @{ FNX_ROWS_F32 = '1'; FNX_ROWS_GU_G = '4' }
    c4_all            = @{ FNX_PF_F32 = '1'; FNX_PF_JOBV = '4'; FNX_ROWS_F32 = '1'; FNX_ROWS_GU_G = '4' }
}

function Hash-Of([string]$path) { (Get-FileHash $path -Algorithm SHA256).Hash.Substring(0, 16) }

function Acquire-Lock([string]$why) {
    $deadline = (Get-Date).AddMinutes(180)
    while ((Get-Date) -lt $deadline) {
        try {
            New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
            Set-Content (Join-Path $lock 'owner.txt') "WP18 ($why)"
            Write-Host ("[{0}] gpu.lock acquired: {1}" -f (Get-Date -Format 'HH:mm:ss'), $why)
            return
        } catch {
            $owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
            Write-Host ("[{0}] gpu.lock held by {1} - waiting 30 s" -f (Get-Date -Format 'HH:mm:ss'), $owner)
            Start-Sleep -Seconds 30
        }
    }
    throw 'gpu.lock: timed out after 180 min'
}

function Release-Lock {
    $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
    if ($owner -match 'WP18') {
        Remove-Item $lock -Recurse -Force
        Write-Host ("[{0}] gpu.lock released" -f (Get-Date -Format 'HH:mm:ss'))
    }
}

function Assert-No-Engine {
    # wait-while-held: another worker's engine may be finishing up (the lock serializes the GPU,
    # but a process can linger a few seconds past its lock release); throw only after 30 min
    $deadline = (Get-Date).AddMinutes(30)
    while ((Get-Date) -lt $deadline) {
        $p = Get-Process strata-split-1,split_fnx_run -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Write-Host ("[{0}] engine process(es) still running ({1}) - waiting 60 s" -f (Get-Date -Format 'HH:mm:ss'), (($p | ForEach-Object { $_.Id }) -join ','))
        Start-Sleep -Seconds 60
    }
    if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { throw 'an engine is already loaded (H1)' }
    if (Get-Process split_fnx_run -ErrorAction SilentlyContinue) { throw 'split_fnx_run is already running (H1)' }
    $freeMB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    Write-Host ("free RAM: {0} MiB" -f $freeMB)
    if ($freeMB -lt 18000) { throw "free RAM $freeMB MiB < 18000 - the engine load needs the box" }
}

function Set-Env([hashtable]$over) {
    foreach ($k in $baseEnv.Keys) { Set-Item "Env:$k" $baseEnv[$k] }
    foreach ($k in $over.Keys) { Set-Item "Env:$k" $over[$k] }
}

function Clear-Env {
    $keys = @($baseEnv.Keys) + @('FNX_PREFILL')
    foreach ($ov in $cfgEnv.Values) { $keys += @($ov.Keys) }
    foreach ($k in ($keys | Select-Object -Unique)) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
}

# ---------------------------------------------------------------- prep (no GPU)
if ($Mode -in @('prep', 'all')) {
    New-Item -ItemType Directory -Force -Path (Join-Path $run 'cont') | Out-Null
    $n = 0
    Get-Content $manifest | ForEach-Object {
        if ($_ -and $_ -notmatch '^#') {
            $name = ($_ -split '\s+')[0]
            $src = Join-Path $run "ref\$name.greedy"
            if (Test-Path $src) { Copy-Item $src (Join-Path $run "cont\$name.txt") -Force; $n++ }
        }
    }
    Write-Host "prep: $n continuations copied to cont\"
    # the mini manifest for the validate gate
    Set-Content $mini "warmup_degen $(Join-Path $run 'prompts\warmup_degen.bin')" -Encoding ascii
}

# ---------------------------------------------------------------- validate (GPU, one hold)
if ($Mode -in @('validate', 'all')) {
    $hashBefore = Hash-Of $fnxrun
    Acquire-Lock 'validate'
    try {
        Assert-No-Engine
        Set-Env @{}
        $env:FNX_PREFILL = '1'
        $vdir = Join-Path $run 'validate'
        New-Item -ItemType Directory -Force -Path $vdir | Out-Null
        # split_fnx_run's logits on the reference's own .lgr (same prompt inside; T=1 windows)
        $fnxOut = Join-Path $vdir 'warmup_degen.fnxrun.lgr'
        Write-Host 'validate: split_fnx_run logits ...'
        & $fnxrun $model logits (Join-Path $run 'prompts\warmup_degen.bin') (Join-Path $run 'ref\warmup_degen.lgr') 1 $fnxOut 2>(Join-Path $vdir 'fnxrun.stderr.txt') | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "split_fnx_run logits failed (rc=$LASTEXITCODE)" }
        # the driver on the same prompt
        $ddir = Join-Path $vdir 'drv'
        New-Item -ItemType Directory -Force -Path $ddir | Out-Null
        Write-Host 'validate: wp18_drv ...'
        & $drv $model $mini $ddir (Join-Path $run 'cont') 64 2>(Join-Path $vdir 'drv.stderr.txt') | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "wp18_drv failed (rc=$LASTEXITCODE)" }
        $drvOut = Join-Path $ddir 'warmup_degen.drv.lgr'
        $a = (Get-FileHash $fnxOut -Algorithm SHA256).Hash
        $b = (Get-FileHash $drvOut -Algorithm SHA256).Hash
        $sizeA = (Get-Item $fnxOut).Length
        $sizeB = (Get-Item $drvOut).Length
        $hashAfter = Hash-Of $fnxrun
        if ($hashBefore -ne $hashAfter) {
            Write-Host "validate: WARNING - split_fnx_run.exe changed mid-run ($hashBefore -> $hashAfter, a rebuild?); re-run the gate"
        }
        if ($a -eq $b) {
            Write-Host "validate: PASS - byte-identical .lgr ($sizeA bytes, SHA256 $a)"
        } else {
            Write-Host "validate: FAIL - $fnxOut ($sizeA, $a) vs $drvOut ($sizeB, $b)"
            throw 'the driver does not reproduce split_fnx_run logits'
        }
        Set-Content (Join-Path $vdir 'STATUS') "PASS byte-identical $a size=$sizeA fnxrun_before=$hashBefore after=$hashAfter"
    } finally {
        Clear-Env
        Release-Lock
    }
}

# ---------------------------------------------------------------- sweep (GPU, one hold per config)
if ($Mode -in @('sweep', 'all')) {
    foreach ($cfg in $Configs.Split(',')) {
        $hashBefore = Hash-Of $drv
        Acquire-Lock "sweep $cfg"
        try {
            Assert-No-Engine
            $cdir = Join-Path $run "cfg-$cfg"
            New-Item -ItemType Directory -Force -Path $cdir | Out-Null
            Set-Env $cfgEnv[$cfg]
            Write-Host ("sweep {0}: env {1} ..." -f $cfg, (($cfgEnv[$cfg].GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' '))
            $t0 = Get-Date
            & $drv $model $manifest $cdir (Join-Path $run 'cont') 64 1> (Join-Path $cdir 'stdout.txt') 2> (Join-Path $cdir 'stderr.txt')
            $rc = $LASTEXITCODE
            $hashAfter = Hash-Of $drv
            Set-Content (Join-Path $cdir 'STATUS') ("{0} rc={1} {2} -> {3} dur={4:N0}s env={5}" -f $cfg, $rc, $hashBefore, $hashAfter, ((Get-Date) - $t0).TotalSeconds, (($cfgEnv[$cfg].GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' '))
            if ($rc -ne 0) { throw "wp18_drv $cfg failed (rc=$rc); see $cdir" }
            Write-Host ("sweep {0}: done in {1:N0} s" -f $cfg, ((Get-Date) - $t0).TotalSeconds)
        } finally {
            Clear-Env
            Release-Lock
        }
    }
}

# ---------------------------------------------------------------- warm-up reproduction (GPU, one hold per config)
if ($Mode -in @('warmup', 'all')) {
    $req = Join-Path $run 'warmup_req.txt'
    'GEN 16 temperature=0 100,200,300' | Set-Content $req -Encoding ascii
    foreach ($cfg in $Configs.Split(',')) {
        $hashBefore = Hash-Of $serve
        Acquire-Lock "warmup $cfg"
        try {
            Assert-No-Engine
            $wdir = Join-Path $run "warmup-$cfg"
            New-Item -ItemType Directory -Force -Path $wdir | Out-Null
            Set-Env $cfgEnv[$cfg]
            $out = Join-Path $wdir 'stdout.txt'
            $err = Join-Path $wdir 'stderr.txt'
            Write-Host "warmup ${cfg}: serve run ..."
            $p = Start-Process -FilePath $serve -ArgumentList @('--serve', '--native', "`"$model`"", '--mtp', 'nextn', '--draft-vocab', "`"$vocab`"", '--max-context', '4096') -WorkingDirectory (Split-Path $serve) -RedirectStandardInput $req -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
            $deadline = (Get-Date).AddMinutes(15)
            $dones = 0
            while ((Get-Date) -lt $deadline) {
                Start-Sleep -Seconds 5
                if ($p.HasExited) { break }
                $o = Get-Content $out -ErrorAction SilentlyContinue
                $dones = @($o | Where-Object { $_ -match '^DONE' }).Count
                if ($o -match '^ERR') { break }
            }
            if (-not $p.HasExited) { $p | Stop-Process -Force -ErrorAction SilentlyContinue }
            # the process must be GONE before the next config's H1 check (the 00:33 race: Stop-Process
            # returned but the process table still held it a second later)
            $gone = (Get-Date).AddSeconds(60)
            while (-not $p.HasExited -and (Get-Date) -lt $gone) { Start-Sleep -Milliseconds 500; $p.Refresh() }
            $tokens = @()
            Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match '^T ' } | ForEach-Object { $tokens += ($_.Substring(2).Trim()) }
            $tokens | Set-Content (Join-Path $wdir 'tokens.txt') -Encoding ascii
            $hashAfter = Hash-Of $serve
            Set-Content (Join-Path $wdir 'STATUS') ("{0} tokens={1} serve_hash_before={2} after={3}" -f $cfg, ($tokens -join ','), $hashBefore, $hashAfter)
            if ($hashBefore -ne $hashAfter) { Write-Host "warmup ${cfg}: WARNING - strata-split-1.exe changed mid-run (WP15 rebuild?)" }
            Write-Host "warmup ${cfg}: tokens: $($tokens -join ',')"
        } finally {
            Clear-Env
            Release-Lock
        }
    }
}

Write-Host 'wp18_sweep: mode(s) done'