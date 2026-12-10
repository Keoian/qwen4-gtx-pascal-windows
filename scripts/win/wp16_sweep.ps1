# wp16_sweep.ps1 — WP16: ONE config of the opt-in-knob sweep, end to end, under ONE gpu.lock hold.
# Runs bench.ps1 twice + one FNX_KTIME run (GEN 8, FNX_PROF=1) with the config's knob env, saving every
# artifact under orchestration\logs\wp16-run\<Name>\ and appending one results.csv row per run.
# The lock is acquired here and released in finally (per config, per the launch prompt — WP15 interleaves
# between configs). The engine binary's SHA256 is verified before and after the config: if it changed
# mid-config (WP15 rebuilt), STATUS=HASH-CHANGED and the exit code is 42 — the driver must stop.
# No engine-source edits, no builds (task: measure on the current binary). Needs nothing else on the card.
# WP16b (2026-12-09 23:45): added -Pf32/-Jobv (WP17's prefill knobs FNX_PF_F32/FNX_PF_JOBV — the
# composition check f32_g4_pf) and -Owner (gpu.lock/owner.txt attribution; the release check below
# matches 'WP16' so 'WP16b' releases cleanly). Backward compatible: defaults preserve WP16 behavior.
param(
  [Parameter(Mandatory=$true)][string]$Name,        # config label, e.g. f32_g4_bt128
  [string]$F32 = '',                                # FNX_ROWS_F32 value ('' = leave unset)
  [string]$GuG = '',                                # FNX_ROWS_GU_G value
  [string]$Bt  = '',                                # FNX_ROWS_BT value
  [string]$Ot1 = '',                                # FNX_OVER_T1 value
  [string]$Pf32 = '',                               # FNX_PF_F32 value (WP17; '' = leave unset)
  [string]$Jobv = '',                               # FNX_PF_JOBV value (WP17; '' = leave unset)
  [string]$ExpectHash = '',                         # refuse to run on a different binary (driver's anchor)
  [string]$Owner = 'WP16'                           # gpu.lock/owner.txt attribution
)
$ErrorActionPreference = 'Stop'
$orch = 'C:\git\ai\orchestration'
$lock = Join-Path $orch 'gpu.lock'
$root = Join-Path $orch 'logs\wp16-run'
$keep = Join-Path $root $Name
$csv  = Join-Path $root 'results.csv'
$exe  = 'C:\git\ai\Scream-1070\build\split\strata-split-1.exe'
$dir  = Split-Path $exe
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = 'C:\git\ai\Scream-1070\engine\data\draft_vocab_en.bin'

function Wait-EngineGone([int]$TimeoutSec = 240) {
  $sw = [Diagnostics.Stopwatch]::StartNew()
  while ($sw.Elapsed.TotalSeconds -lt $TimeoutSec) {
    if (-not (Get-Process strata-split-1 -ErrorAction SilentlyContinue)) { return }
    Start-Sleep -Seconds 5
  }
  throw "strata-split-1 still alive after ${TimeoutSec}s (H1: one engine load at a time)"
}

# --- acquire the GPU lock (mkdir is atomic; RULES.md; wait up to 180 min for WP15/WP17) ---
# FIX 2026-12-09 22:15 (WP16): the first version broke out of the loop when the lock EXISTED (inverted
# condition) — it walked into WP17's lock hold at 21:54, overwrote owner.txt, and its finally-block
# removed WP17's lock directory 4x (the H1 process check still refused every engine run, so no GPU
# contention — but the mutex state was violated). Correct logic: only break when New-Item SUCCEEDS.
$waited = 0
$acquired = $false
while (-not $acquired) {
  if (-not (Test-Path $lock)) {
    try { New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null; $acquired = $true }
    catch { Start-Sleep -Seconds 30; $waited += 30 }   # lost the race / it reappeared
  } else {
    Start-Sleep -Seconds 30; $waited += 30             # held by another worker — wait
  }
  if ($waited -ge 10800) { throw "gpu.lock still held after 180 min" }
}
Set-Content (Join-Path $lock 'owner.txt') $Owner

$statusFile = Join-Path $keep 'STATUS'   # written under $keep (created in try); fallback path known upfront
try {
  New-Item -ItemType Directory -Force -Path $keep | Out-Null
  if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { throw 'an engine is already loaded (H1) — refusing to run' }

  $hashPre = (Get-FileHash $exe -Algorithm SHA256).Hash
  if ($ExpectHash -and $hashPre -ne $ExpectHash) {
    Set-Content (Join-Path $keep 'STATUS') "WRONG-HASH expected=$ExpectHash got=$hashPre $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Host "wp16 ${Name}: REFUSING to run — binary is $hashPre, sweep anchor is $ExpectHash"
    exit 43
  }
  "name=$Name f32='$F32' gug='$GuG' bt='$Bt' ot1='$Ot1' pf32='$Pf32' jobv='$Jobv' owner='$Owner' hash=$hashPre start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" |
    Set-Content (Join-Path $keep 'run-info.txt')

  # Knob env: clear ALL knobs first (determinism — a stale knob from another script must not leak in),
  # then apply this config's. bench.ps1 / the ktime block below never touch these, so they persist.
  foreach ($v in 'FNX_ROWS_F32','FNX_ROWS_GU_G','FNX_ROWS_BT','FNX_ROWS_BT2','FNX_OVER_T1','FNX_PF_F32','FNX_PF_JOBV') {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
  }
  if ($F32 -ne '') { $env:FNX_ROWS_F32 = $F32 }
  if ($GuG -ne '') { $env:FNX_ROWS_GU_G = $GuG }
  if ($Bt  -ne '') { $env:FNX_ROWS_BT  = $Bt }
  if ($Ot1 -ne '') { $env:FNX_OVER_T1  = $Ot1 }
  if ($Pf32 -ne '') { $env:FNX_PF_F32  = $Pf32 }
  if ($Jobv -ne '') { $env:FNX_PF_JOBV = $Jobv }

  # --- bench x2 (each = one full engine load: GEN 16 warm-up + GEN 128 bench, greedy) ---
  for ($i = 1; $i -le 2; $i++) {
    $bd = Join-Path $keep "bench-$i"
    New-Item -ItemType Directory -Force -Path $bd | Out-Null
    & 'C:\git\ai\Scream-1070\scripts\win\bench.ps1'
    Copy-Item (Join-Path $env:TEMP 'opencode\bench\stdout.txt') (Join-Path $bd 'stdout.txt') -ErrorAction SilentlyContinue
    Copy-Item (Join-Path $env:TEMP 'opencode\bench\stderr.txt') (Join-Path $bd 'stderr.txt') -ErrorAction SilentlyContinue
    $so = Join-Path $bd 'stdout.txt'
    if (-not (Test-Path $so)) { throw "bench-$i produced no stdout.txt" }
    $errLine = @(Get-Content $so | Where-Object { $_ -match '^ERR' }) | Select-Object -First 1
    if ($errLine) { throw "bench-$i engine ERR: $errLine" }
    Get-Content $so | Where-Object { $_ -match '^T ' } | Set-Content (Join-Path $bd 'tokens.txt')
    $dones = @(Get-Content $so | Where-Object { $_ -match '^DONE' })
    $dones | Set-Content (Join-Path $bd 'done.txt')
    if ($dones.Count -lt 2) { throw "bench-${i}: expected 2 DONE lines, got $($dones.Count)" }
    # The bench request is the LAST DONE line (gen=128, prompt_tokens=512): DONE <gen> <pt> <prompt_ms> <decode_ms> ...
    $f = ($dones[-1]) -split ' '
    if ([int]$f[1] -ne 128) { throw "bench-${i}: last DONE has gen=$($f[1]), expected 128" }
    $rateR = [int]$f[2] * 1000 / [double]$f[3]
    $rateW = [int]$f[1] * 1000 / [double]$f[4]
    $nTok = @(Get-Content (Join-Path $bd 'tokens.txt')).Count
    Add-Content $csv ("{0}|bench{1}|read={2:N2}|write={3:N2}|done={4}|tokens={5}|hash={6}|ok|{7}" -f
      $Name, $i, $rateR, $rateW, $dones.Count, $nTok, $hashPre, (Get-Date -Format 'HH:mm:ss'))
    Write-Host "wp16 ${Name} bench-$i : read $([math]::Round($rateR,1)) / write $([math]::Round($rateW,1)) tok/s, $nTok tokens"
    Wait-EngineGone
  }

  # --- one FNX_KTIME run (model: WP1's ktime_run.ps1 / WP13's wp13_ktime.ps1 — same env + request) ---
  $kd = Join-Path $keep 'ktime'
  New-Item -ItemType Directory -Force -Path $kd | Out-Null
  $env:FNX_CPU_EXPERTS = '1'
  $env:FNX_P100_DMA = '0'
  $env:FNX_P100_ATTN_DEC = '1'
  $env:FNX_SH_IN = '0'
  $env:FNX_ARENA_RESERVE_MIB = '256'
  $env:FNX_PF_STAGE_MIB = '128'
  $env:FNX_EXPERT_PROFILE = 'C:\git\ai\Scream-1070\engine\data\expert-routes-q35.bin'
  $env:FNX_PROF = '1'
  $env:FNX_PROF_EVERY = '1'
  $env:FNX_KTIME = '1'
  $req = Join-Path $kd 'req.txt'; $out = Join-Path $kd 'stdout.txt'; $err = Join-Path $kd 'stderr.txt'
  Remove-Item $req, $out, $err -ErrorAction SilentlyContinue
  'STOP' | Set-Content $req
  'GEN 8 15,20,25' | Add-Content $req
  "ktime start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Add-Content (Join-Path $keep 'run-info.txt')
  $p = Start-Process -FilePath $exe -ArgumentList @('--serve', '--native', "`"$model`"", '--mtp', 'nextn',
    '--draft-vocab', "`"$vocab`"", '--max-context', '4096') -WorkingDirectory $dir `
    -RedirectStandardInput $req -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
  $deadline = (Get-Date).AddMinutes(30)
  while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 10
    if ($p.HasExited) { break }
    $o = Get-Content $out -Raw -ErrorAction SilentlyContinue
    if ($o -match 'DONE') { break }
    if ($o -match 'ERR ') { break }
  }
  if (-not $p.HasExited) { $p | Stop-Process -Force -ErrorAction SilentlyContinue }
  $p | Wait-Process -Timeout 60 -ErrorAction SilentlyContinue
  if (-not (Test-Path $out)) { throw 'ktime: no stdout.txt' }
  $oRaw = Get-Content $out -Raw
  if ($oRaw -notmatch 'DONE') { throw 'ktime: no DONE line in 30 min' }
  if ($oRaw -match '(?m)^ERR') { throw ('ktime: engine ERR: ' + (($oRaw -split "`n" | Where-Object { $_ -match '^ERR' }) | Select-Object -First 1)) }
  Get-Content $out | Where-Object { $_ -match '^T ' } | Set-Content (Join-Path $kd 'tokens.txt')
  Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match 'fnx ktime' } | Set-Content (Join-Path $kd 'ktime-lines.txt')
  Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match 'fnx prof T=' } | Set-Content (Join-Path $kd 'prof-lines.txt')
  $nKT = @(Get-Content (Join-Path $kd 'ktime-lines.txt') -ErrorAction SilentlyContinue).Count
  $nTok = @(Get-Content (Join-Path $kd 'tokens.txt')).Count
  if ($nKT -lt 24) { throw "ktime: only $nKT fnx ktime lines (expected >= 24: 16 warm-up + 8 request)" }
  if ($nTok -ne 8) { throw "ktime: $nTok T tokens (expected 8)" }
  Add-Content $csv ("{0}|ktime|ktime-lines={1}|tokens={2}|hash={3}|ok|{4}" -f
    $Name, $nKT, $nTok, $hashPre, (Get-Date -Format 'HH:mm:ss'))
  "ktime end=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Add-Content (Join-Path $keep 'run-info.txt')
  Wait-EngineGone

  # --- binary identity check: unchanged across this config's three runs? ---
  $hashPost = (Get-FileHash $exe -Algorithm SHA256).Hash
  if ($hashPost -ne $hashPre) {
    Set-Content $statusFile "HASH-CHANGED pre=$hashPre post=$hashPost $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Host "wp16 ${Name}: BINARY CHANGED MID-CONFIG $hashPre -> $hashPost"
    exit 42
  }
  Set-Content $statusFile "OK $hashPre $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
  Write-Host "wp16 ${Name}: DONE (hash $hashPre unchanged)"
} catch {
  $msg = $_.Exception.Message
  try { Set-Content $statusFile "FAIL $msg $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ErrorAction SilentlyContinue } catch {}
  Write-Host "wp16 ${Name}: FAIL — $msg"
  # leave the partial evidence in place; release the lock in finally (RULES: remove even on failure)
  exit 1
} finally {
  # Release the GPU lock so WP15 can interleave (RULES.md). Only remove it if we still own it.
  $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
  if ($owner -match 'WP16') { Remove-Item $lock -Recurse -Force -ErrorAction SilentlyContinue }
}