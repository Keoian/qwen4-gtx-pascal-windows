# wp20_eager.ps1 - WP20: the eager-vs-graph discriminator (and env-only variants) for the greedy collapse.
# Runs WP18's PINNED wp18_drv.exe (no rebuild; its objects are static, so later tree rebuilds cannot
# change it) over a 4-prompt mini manifest, one config per lock hold, and compares the greedy output
# with the reference's. Configs (env deltas on WP18's c0 base):
#   eager   FNX_DD_SYNC=1   - the engine's own debug knob: windows run EAGERLY (no CUDA graph capture/
#             replay; verify() takes the `if (dump)` path with a no-op callback). If the collapse is a
#             graph-replay bug, this config's greedy tracks the reference where c0's did not.
#   lend0   FNX_PF_LEND=0   - the prompt path does not borrow the expert pools' last slots.
#   nopf    FNX_PREFETCH=0  - no guessed-expert prefetch during decode windows.
#   overt1  FNX_OVER_T1=1   - T=1 windows take the over path (WP9's knob).
# Usage: pwsh wp20_eager.ps1 [-Mode eager,lend0] [-Ngen 16]
# GPU discipline per RULES.md: lock per run, released between; hash pinned before/after; no engine
# already loaded (H1); free RAM checked (the engine load fills the 32 GB box).
param(
    [string]$Mode = 'eager',
    [int]$Ngen = 16
)
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$run = 'C:\git\ai\orchestration\logs\wp20-run'
$run18 = 'C:\git\ai\orchestration\logs\wp18-run'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$drv = Join-Path $env:TEMP 'opencode\wp18\wp18_drv.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$manifest = Join-Path $run 'manifest4.txt'

if (-not (Test-Path $drv)) { throw "wp18_drv.exe not found at $drv (WP18's build; %TEMP% is volatile)" }
New-Item -ItemType Directory -Force -Path $run | Out-Null
# the mini manifest: one step-0-failing prompt of each flavour + one step-0-agreeing control
@"
math_solve $run18\prompts\math_solve.bin
translate $run18\prompts\translate.bin
degen_rep $run18\prompts\degen_rep.bin
chat_help $run18\prompts\chat_help.bin
"@ | Set-Content -Path $manifest -Encoding ascii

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
    eager  = @{ FNX_DD_SYNC = '1' }
    lend0  = @{ FNX_PF_LEND = '0' }
    nopf   = @{ FNX_PREFETCH = '0' }
    overt1 = @{ FNX_OVER_T1 = '1' }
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

function Clear-Env {
    $keys = @($baseEnv.Keys)
    foreach ($ov in $cfgEnv.Values) { $keys += @($ov.Keys) }
    foreach ($k in ($keys | Select-Object -Unique)) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
}

foreach ($cfg in $Mode.Split(',')) {
    if (-not $cfgEnv.Contains($cfg)) { throw "unknown config $cfg (have: $($cfgEnv.Keys -join ','))" }
    $hashBefore = Hash-Of $drv
    $cdir = Join-Path $run $cfg
    New-Item -ItemType Directory -Force -Path $cdir | Out-Null
    Acquire-Lock "eager-discriminator $cfg"
    try {
        Assert-No-Engine
        Set-Env $cfgEnv[$cfg]
        Write-Host ("{0}: env {1} ..." -f $cfg, (($cfgEnv[$cfg].GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' '))
        $t0 = Get-Date
        & $drv $model $manifest $cdir $run18\cont $Ngen 1> (Join-Path $cdir 'stdout.txt') 2> (Join-Path $cdir 'stderr.txt')
        $rc = $LASTEXITCODE
        $hashAfter = Hash-Of $drv
        $t1 = Get-Date
        # the first greedy divergence vs the reference, per prompt (the whole question in one line each)
        $lines = @()
        Get-Content $manifest | ForEach-Object {
            if ($_ -and $_ -notmatch '^#') {
                $name = ($_ -split '\s+')[0]
                $g = Join-Path $cdir "$name.drv.greedy"
                $r = Join-Path $run18 "ref\$name.greedy"
                if ((Test-Path $g) -and (Test-Path $r)) {
                    $ga = @(Get-Content $g | ForEach-Object { $_.Trim() } | Where-Object { $_ })
                    $ra = @(Get-Content $r | ForEach-Object { $_.Trim() } | Where-Object { $_ })
                    $m = [Math]::Min($ga.Count, $ra.Count)
                    $d = -1
                    for ($i = 0; $i -lt $m; $i++) { if ($ga[$i] -ne $ra[$i]) { $d = $i; break } }
                    $agree = 0; for ($i = 0; $i -lt $m; $i++) { if ($ga[$i] -eq $ra[$i]) { $agree++ } }
                    $lines += ("  {0}: greedy {1} tokens, first div vs ref {2}, agree {3}/{4}" -f $name, $ga.Count, $(if ($d -lt 0) { 'NONE' } else { "$d ($($ga[$d]) vs $($ra[$d]))" }), $agree, $m)
                }
            }
        }
        Set-Content (Join-Path $cdir 'STATUS') ("{0} rc={1} drv={2}->{3} dur={4:N0}s ngen={5} env={6}`n{7}" -f $cfg, $rc, $hashBefore, $hashAfter, ($t1 - $t0).TotalSeconds, $Ngen, (($cfgEnv[$cfg].GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' '), ($lines -join "`n"))
        Write-Host ("{0}: rc={1} dur={2:N0}s" -f $cfg, $rc, ($t1 - $t0).TotalSeconds)
        $lines | ForEach-Object { Write-Host $_ }
        if ($rc -ne 0) { throw "wp18_drv $cfg failed (rc=$rc); see $cdir" }
    } finally {
        Clear-Env
        Release-Lock
    }
}
Write-Host 'wp20_eager: done'