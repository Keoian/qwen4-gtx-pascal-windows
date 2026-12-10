# wp18_diag.ps1 - WP18 diagnostics for the real-prompt collapse found by the sweep:
# the engine's greedy on real text prompts degenerates into repetition (271,25,25,25,... /
# 271,13,271,13,...) on c0/c0b/c1 alike, while the llama.cpp fp32 reference on the same
# weights is coherent. These runs separate the candidate causes:
#   -Mode genwin   fnx_run gen on code_py (the prompt through WINDOWS, T=1 decode, no prefill
#                  path, no MTP - the lab's own greedy tool): coherent -> the engine's PREFILL
#                  path is the culprit; degenerate -> the decode windows are.
#   -Mode logwin   fnx_run logits on code_py with FNX_PREFILL=0 (window prompt path) and T=5
#                  continuation windows, vs the T=1/prefill runs already on file: window-shape
#                  dependence (fnx_run's exact mode asserts 1..16-row windows give the 5-row
#                  logits byte for byte - is that still true on this port?)
#   -Mode serverun serve (strata-split-1.exe, bench env, default config) on code_py's real ids:
#                  does SERVE mode itself collapse on a real prompt (the driver matched serve
#                  16/16 on the warm-up, so it should - this records it)?
# GPU discipline as wp18_sweep.ps1: lock per mode, released between; hashes pinned; H1 + RAM.
param([string]$Mode = 'genwin')
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run = 'C:\git\ai\orchestration\logs\wp18-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$fnxrun = Join-Path $repo 'build\split\split_fnx_run.exe'
$serve = Join-Path $repo 'build\split\strata-split-1.exe'
$drv = Join-Path $env:TEMP 'opencode\wp18\wp18_drv.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = Join-Path $repo 'engine\data\draft_vocab_en.bin'
$prompt = Join-Path $run 'prompts\code_py.bin'
$ids = (Get-Content (Join-Path $run 'prompts\code_py.ids') -Raw).Trim()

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
    # wait-while-held (same fix as wp18_sweep.ps1's): a killed engine's process can linger a second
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
    if ($freeMB -lt 18000) { throw "free RAM $freeMB MiB < 18000" }
}

function Set-BaseEnv {
    foreach ($k in $baseEnv.Keys) { Set-Item "Env:$k" $baseEnv[$k] }
}

$dir = Join-Path $run 'diag'
New-Item -ItemType Directory -Force -Path $dir | Out-Null

if ($Mode -eq 'genwin') {
    $hashBefore = Hash-Of $fnxrun
    Acquire-Lock 'diag genwin'
    try {
        Assert-No-Engine
        Set-BaseEnv
        Write-Host 'diag: fnx_run gen code_py 64 (window prompt path, T=1 decode)...'
        & $fnxrun $model gen $prompt 64 1> (Join-Path $dir 'genwin.stdout.txt') 2> (Join-Path $dir 'genwin.stderr.txt')
        Set-Content (Join-Path $dir 'genwin.STATUS') ("genwin rc=$LASTEXITCODE hash=$hashBefore")
        Get-Content (Join-Path $dir 'genwin.stdout.txt') -TotalCount 2
    } finally {
        foreach ($k in $baseEnv.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
        Release-Lock
    }
}

if ($Mode -eq 'logwin') {
    $hashBefore = Hash-Of $fnxrun
    Acquire-Lock 'diag logwin'
    try {
        Assert-No-Engine
        Set-BaseEnv
        # FNX_PREFILL=0: the prompt through windows; T=5 continuation windows; the continuation
        # comes from the reference's own .lgr (same prompt inside, same tokens)
        $env:FNX_PREFILL = '0'
        Write-Host 'diag: fnx_run logits code_py T=5 windows... '
        & $fnxrun $model logits $prompt (Join-Path $run 'ref\code_py.lgr') 5 (Join-Path $dir 'logwin_T5.lgr') 1> (Join-Path $dir 'logwin.stdout.txt') 2> (Join-Path $dir 'logwin.stderr.txt')
        Set-Content (Join-Path $dir 'logwin.STATUS') ("logwin rc=$LASTEXITCODE hash=$hashBefore")
    } finally {
        foreach ($k in ($baseEnv.Keys + 'FNX_PREFILL')) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
        Release-Lock
    }
}

if ($Mode -eq 'serverun') {
    $hashBefore = Hash-Of $serve
    Acquire-Lock 'diag serverun'
    try {
        Assert-No-Engine
        Set-BaseEnv
        $req = Join-Path $dir 'serverun_req.txt'
        "GEN 64 temperature=0 $ids" | Set-Content $req -Encoding ascii
        $out = Join-Path $dir 'serverun.stdout.txt'
        $err = Join-Path $dir 'serverun.stderr.txt'
        Write-Host 'diag: serve on code_py real ids (default config)...'
        $p = Start-Process -FilePath $serve -ArgumentList @('--serve', '--native', "`"$model`"", '--mtp', 'nextn', '--draft-vocab', "`"$vocab`"", '--max-context', '4096') -WorkingDirectory (Split-Path $serve) -RedirectStandardInput $req -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
        $deadline = (Get-Date).AddMinutes(15)
        while ((Get-Date) -lt $deadline) {
            Start-Sleep -Seconds 5
            if ($p.HasExited) { break }
            $o = Get-Content $out -ErrorAction SilentlyContinue
            if (@($o | Where-Object { $_ -match '^DONE' }).Count -ge 1) { break }
            if ($o -match '^ERR') { break }
        }
        if (-not $p.HasExited) { $p | Stop-Process -Force -ErrorAction SilentlyContinue }
        $tokens = @()
        Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match '^T ' } | ForEach-Object { $tokens += ($_.Substring(2).Trim()) }
        $tokens | Set-Content (Join-Path $dir 'serverun.tokens.txt') -Encoding ascii
        $hashAfter = Hash-Of $serve
        Set-Content (Join-Path $dir 'serverun.STATUS') ("serverun tokens={0} hash_before={1} after={2}" -f ($tokens -join ','), $hashBefore, $hashAfter)
        Write-Host ("diag serverun tokens: {0}" -f ($tokens[0..([Math]::Min(15, $tokens.Count - 1))] -join ','))
    } finally {
        foreach ($k in $baseEnv.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
        Release-Lock
    }
}

if ($Mode -eq 'flagchk') {
    # The sweep's c3/c4 (.drv.lgr byte-identical to c0/c1 across 21 prompts) vs WP13/16's measured
    # serve-mode decode speedups: did the row-kernel F32/GU_G dispatch even RUN in the driver's
    # T=1-window path? Three runs on the mini manifest (warmup_degen, 4-8 tokens):
    #   T1: FNX_ROWS_F32=2 (invalid) - rows_f32() must throw "FNX_ROWS_F32: 0 (the default) or 1"
    #       if the TY 18/21/23 dispatch runs at all.
    #   T2: FNX_ROWS_GU_G=9 (invalid, F32 unset) - rows_gu_g() must throw if the TY-18 branch runs.
    #   T3: FNX_ROWS_F32=1 + FNX_ROWS_W_LOG=1 - the launch trace: which TY/K/T/phase reach rows_launch.
    Acquire-Lock 'diag flagchk'
    try {
        Assert-No-Engine
        Set-BaseEnv
        $mini = Join-Path $run 'manifest_mini.txt'
        $cont = Join-Path $run 'cont'
        Write-Host 'diag flagchk T1: FNX_ROWS_F32=2 (expect a throw)...'
        $env:FNX_ROWS_F32 = '2'
        New-Item -ItemType Directory -Force -Path (Join-Path $dir 'flagchk_t1') | Out-Null
        & $drv $model $mini (Join-Path $dir 'flagchk_t1') $cont 4 1> (Join-Path $dir 'flagchk_t1.stdout.txt') 2> (Join-Path $dir 'flagchk_t1.stderr.txt')
        $t1rc = $LASTEXITCODE
        Remove-Item Env:FNX_ROWS_F32 -ErrorAction SilentlyContinue
        Write-Host 'diag flagchk T2: FNX_ROWS_GU_G=9 (expect a throw)...'
        $env:FNX_ROWS_GU_G = '9'
        New-Item -ItemType Directory -Force -Path (Join-Path $dir 'flagchk_t2') | Out-Null
        & $drv $model $mini (Join-Path $dir 'flagchk_t2') $cont 4 1> (Join-Path $dir 'flagchk_t2.stdout.txt') 2> (Join-Path $dir 'flagchk_t2.stderr.txt')
        $t2rc = $LASTEXITCODE
        Remove-Item Env:FNX_ROWS_GU_G -ErrorAction SilentlyContinue
        Write-Host 'diag flagchk T3: FNX_ROWS_F32=1 + FNX_ROWS_W_LOG=1 (launch trace)...'
        $env:FNX_ROWS_F32 = '1'
        $env:FNX_ROWS_W_LOG = '1'
        New-Item -ItemType Directory -Force -Path (Join-Path $dir 'flagchk_t3') | Out-Null
        & $drv $model $mini (Join-Path $dir 'flagchk_t3') $cont 8 1> (Join-Path $dir 'flagchk_t3.stdout.txt') 2> (Join-Path $dir 'flagchk_t3.stderr.txt')
        $t3rc = $LASTEXITCODE
        Remove-Item Env:FNX_ROWS_F32, Env:FNX_ROWS_W_LOG -ErrorAction SilentlyContinue
        $t1throw = Select-String -Path (Join-Path $dir 'flagchk_t1.stderr.txt') -Pattern 'FNX_ROWS_F32: 0' -Quiet
        $t2throw = Select-String -Path (Join-Path $dir 'flagchk_t2.stderr.txt') -Pattern 'FNX_ROWS_GU_G: 0' -Quiet
        $rows = @(Select-String -Path (Join-Path $dir 'flagchk_t3.stderr.txt') -Pattern 'fnx: rows TY')
        Set-Content (Join-Path $dir 'flagchk.STATUS') "T1 throw=$t1throw rc=$t1rc; T2 throw=$t2throw rc=$t2rc; T3 rc=$t3rc rows-launch-lines=$($rows.Count)"
        Write-Host "flagchk: T1 throw=$t1throw (rc=$t1rc), T2 throw=$t2throw (rc=$t2rc), T3 rows-launch lines=$($rows.Count)"
        $rows | Select-Object -First 14 | ForEach-Object { Write-Host ("  " + $_.Line) }
    } finally {
        foreach ($k in @($baseEnv.Keys) + @('FNX_ROWS_F32', 'FNX_ROWS_GU_G', 'FNX_ROWS_W_LOG')) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
        Release-Lock
    }
}

Write-Host "wp18_diag ${Mode}: done"