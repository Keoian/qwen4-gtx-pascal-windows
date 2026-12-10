# wp19_sweep.ps1 — WP19: ONE measurement config, end to end, under ONE gpu.lock hold.
# Runs bench.ps1 (bench's own shape: GEN 16 warm-up + GEN 128 greedy, 512-id synthetic prompt) with
# FNX_ROWS_F32=1 + FNX_ROWS_GU_G=4 (the task's gate config) plus the config's knob env, FNX_PROF=1
# PROF_EVERY=1 (the per-window bucket lines are the instrument), and optionally one GEN-8 ktime run
# (the parity anchor). Artifacts under orchestration\logs\wp19-run\<Name>\, one results.csv row per run.
# The lock is acquired here and released in finally (WP18/WP16b interleave; 30 s retry, 180 min cap).
# The engine binary's SHA256 is recorded pre-run and verified post-run (HASH-CHANGED -> exit 42).
# No engine-source edits, no builds. Pattern: wp16_sweep.ps1 (WP16/WP16b).
param(
  [Parameter(Mandatory=$true)][string]$Name,        # config label, e.g. r0_base
  [string]$F32 = '1',                               # FNX_ROWS_F32 ('' = unset)
  [string]$GuG = '4',                               # FNX_ROWS_GU_G ('' = unset)
  [string]$Knobs = '',                              # extra knob env, "NAME=VAL;NAME2=VAL2"
  [int]$Benches = 1,                                # bench runs (each = one engine load, ~4 min)
  [switch]$Ktime,                                   # also run the GEN-8 ktime anchor (~3 min)
  [switch]$NoLock,                                  # the caller (wp19_fixcycle.ps1) holds the lock as WP19
  [string]$ExpectHash = '',                         # refuse to run on a different binary
  [string]$Owner = 'WP19'
)
$ErrorActionPreference = 'Stop'
$orch = 'C:\git\ai\orchestration'
$lock = Join-Path $orch 'gpu.lock'
$root = Join-Path $orch 'logs\wp19-run'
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

# --- acquire the GPU lock (mkdir is atomic; RULES.md; wait while another worker holds it) ---
# -NoLock: the fix-cycle driver holds the lock across its whole edit→build→run cycle (RULES line 12);
# verify it is ours and never touch it here.
$waited = 0
$acquired = $false
if ($NoLock) {
  if (-not (Test-Path $lock)) { throw 'NoLock: gpu.lock absent — the driver must hold it (RULES.md line 12)' }
  $owner0 = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
  if ($owner0 -notmatch 'WP19') { throw "NoLock: gpu.lock owner is '$owner0', not WP19" }
  $acquired = $true
}
while (-not $acquired) {
  if (-not (Test-Path $lock)) {
    try { New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null; $acquired = $true }
    catch { Start-Sleep -Seconds 30; $waited += 30 }
  } else {
    Start-Sleep -Seconds 30; $waited += 30
  }
  if ($waited -ge 10800) { throw "gpu.lock still held after 180 min" }
}
if (-not $NoLock) { Set-Content (Join-Path $lock 'owner.txt') $Owner }

$statusFile = Join-Path $keep 'STATUS'
try {
  New-Item -ItemType Directory -Force -Path $keep | Out-Null
  # H1 (one engine load at a time) + the RAM ceiling: WAIT rather than burn the config — WP18's driver
  # (split_fnx_run + its llama.cpp reference) shares the box between its own configs.
  $waited = 0
  while ((Get-Process strata-split-1 -ErrorAction SilentlyContinue) -or (Get-Process split_fnx_run -ErrorAction SilentlyContinue)) {
    if ($waited -ge 1800) { throw 'strata-split-1/split_fnx_run still alive after 1800s (H1) — refusing to run' }
    Start-Sleep -Seconds 30; $waited += 30
  }
  while ($true) {
    $freeMB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    if ($freeMB -ge 12000) { break }
    if ($waited -ge 3600) { throw "free RAM ${freeMB} MiB < 12000 after 3600s — the engine load needs the box (32 GB at the ceiling)" }
    Start-Sleep -Seconds 30; $waited += 30
  }
  "H1 clear, free RAM ${freeMB} MiB at $(Get-Date -Format 'HH:mm:ss')" | Set-Content (Join-Path $keep 'h1.txt')

  $hashPre = (Get-FileHash $exe -Algorithm SHA256).Hash
  if ($ExpectHash -and $hashPre -ne $ExpectHash) {
    Set-Content $statusFile "WRONG-HASH expected=$ExpectHash got=$hashPre $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Host "wp19 ${Name}: REFUSING to run — binary is $hashPre, anchor is $ExpectHash"
    exit 43
  }
  "name=$Name f32='$F32' gug='$GuG' knobs='$Knobs' owner='$Owner' hash=$hashPre start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" |
    Set-Content (Join-Path $keep 'run-info.txt')

  # Knob env: clear ALL knobs first (determinism — a stale knob from another script must not leak in),
  # then apply this config's. bench.ps1 sets its own base env and never touches these.
  foreach ($v in 'FNX_ROWS_F32','FNX_ROWS_GU_G','FNX_ROWS_BT','FNX_ROWS_BT2','FNX_OVER_T1','FNX_PF_F32','FNX_PF_JOBV',
                 'FNX_HC_UP2','FNX_HC1','FNX_RR_FAST','FNX_RR_RQ4','FNX_HC_F16','FNX_Q8S_R4_T',
                 'FNX_DRAFT_SKIP','FNX_DRAFT_SKIP_MINP','FNX_DRAFT_ADAPT','FNX_PROF','FNX_PROF_EVERY','FNX_KTIME') {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
  }
  if ($F32 -ne '') { $env:FNX_ROWS_F32 = $F32 }
  if ($GuG -ne '') { $env:FNX_ROWS_GU_G = $GuG }
  if ($Knobs -ne '') {
    foreach ($kv in ($Knobs -split ';')) {
      if ($kv -notmatch '^([A-Z0-9_]+)=(.*)$') { throw "knobs: bad pair '$kv'" }
      Set-Item "Env:$($Matches[1])" $Matches[2]
    }
  }

  # --- bench runs (FNX_PROF on: the per-window bucket lines are WP19's instrument) ---
  $env:FNX_PROF = '1'
  $env:FNX_PROF_EVERY = '1'
  for ($i = 1; $i -le $Benches; $i++) {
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
    $f = ($dones[-1]) -split ' '
    if ([int]$f[1] -ne 128) { throw "bench-${i}: last DONE has gen=$($f[1]), expected 128" }
    $rateR = [int]$f[2] * 1000 / [double]$f[3]
    $rateW = [int]$f[1] * 1000 / [double]$f[4]
    $nTok = @(Get-Content (Join-Path $bd 'tokens.txt')).Count
    Add-Content $csv ("{0}|bench{1}|read={2:N2}|write={3:N2}|done={4}|tokens={5}|hash={6}|ok|{7}" -f
      $Name, $i, $rateR, $rateW, $dones.Count, $nTok, $hashPre, (Get-Date -Format 'HH:mm:ss'))
    Write-Host "wp19 ${Name} bench-$i : read $([math]::Round($rateR,1)) / write $([math]::Round($rateW,1)) tok/s, $nTok tokens"
    Wait-EngineGone
  }

  # --- optional GEN-8 ktime anchor (WP1's request; the parity record's 8 tokens) ---
  if ($Ktime) {
    Remove-Item Env:FNX_PROF, Env:FNX_PROF_EVERY -ErrorAction SilentlyContinue
    $env:FNX_PROF = '1'; $env:FNX_PROF_EVERY = '1'; $env:FNX_KTIME = '1'
    $kd = Join-Path $keep 'ktime'
    New-Item -ItemType Directory -Force -Path $kd | Out-Null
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
    $nTok = @(Get-Content (Join-Path $kd 'tokens.txt')).Count
    if ($nTok -ne 8) { throw "ktime: $nTok T tokens (expected 8)" }
    Add-Content $csv ("{0}|ktime|tokens={1}|hash={2}|ok|{3}" -f $Name, $nTok, $hashPre, (Get-Date -Format 'HH:mm:ss'))
    "ktime end=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Add-Content (Join-Path $keep 'run-info.txt')
    Wait-EngineGone
  }

  $hashPost = (Get-FileHash $exe -Algorithm SHA256).Hash
  if ($hashPost -ne $hashPre) {
    Set-Content $statusFile "HASH-CHANGED pre=$hashPre post=$hashPost $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
    Write-Host "wp19 ${Name}: BINARY CHANGED MID-CONFIG"
    exit 42
  }
  Set-Content $statusFile "OK $hashPre $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
  Write-Host "wp19 ${Name}: DONE (hash $hashPre unchanged)"
} catch {
  $msg = $_.Exception.Message
  try { Set-Content $statusFile "FAIL $msg $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" -ErrorAction SilentlyContinue } catch {}
  Write-Host "wp19 ${Name}: FAIL — $msg"
  exit 1
} finally {
  if (-not $NoLock) {
    $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
    if ($owner -match 'WP19') { Remove-Item $lock -Recurse -Force -ErrorAction SilentlyContinue }
  }
}