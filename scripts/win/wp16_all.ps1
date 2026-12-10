# wp16_all.ps1 — WP16 driver: the 8-config opt-in-knob sweep, ONE lock hold per config (wp16_sweep.ps1
# acquires/releases), a 15 s gap between configs so WP15/WP17 can interleave.
# -ExpectHash <sha256>: the binary identity the sweep must keep — if any config runs on a different
#   hash (another worker rebuilt), the driver STOPS and reports which configs ran on which hash
#   (launch-prompt clause). Omit to anchor on the first config's hash.
# Resume: a config whose STATUS file already says OK is skipped (unless -Force) — re-running this
# driver completes a partially-done sweep without redoing finished configs.
# On a single-config FAIL it records it and continues (the failed config can be re-run alone).
# At the end: greedy-token parity vs baseline (bench-1/bench-2/ktime T-lines) -> parity.txt.
param(
  [string]$ExpectHash = '',
  [switch]$Force
)
$ErrorActionPreference = 'Continue'
$orch = 'C:\git\ai\orchestration'
$root = Join-Path $orch 'logs\wp16-run'
$log  = Join-Path $root 'driver.log'
$csv  = Join-Path $root 'results.csv'
New-Item -ItemType Directory -Force -Path $root | Out-Null
if (-not (Test-Path $csv)) { 'config|phase|metrics|hash|status|ts' | Set-Content $csv }

$configs = @(
  @{ Name='baseline';         F32='';  GuG='';  Bt='';    Ot1=''  },
  @{ Name='f32';              F32='1'; GuG='';  Bt='';    Ot1=''  },
  @{ Name='f32_g4';           F32='1'; GuG='4'; Bt='';    Ot1=''  },
  @{ Name='f32_g8';           F32='1'; GuG='8'; Bt='';    Ot1=''  },
  @{ Name='f32_bt128';        F32='1'; GuG='';  Bt='128'; Ot1=''  },
  @{ Name='f32_g4_bt128';     F32='1'; GuG='4'; Bt='128'; Ot1=''  },
  @{ Name='f32_g4_bt128_ot1'; F32='1'; GuG='4'; Bt='128'; Ot1='1' },
  @{ Name='f32_bt64';         F32='1'; GuG='';  Bt='64';  Ot1=''  }
)

$expectedHash = $ExpectHash
$stopped = $false
foreach ($c in $configs) {
  $statusFile = Join-Path $root ($c.Name + '\STATUS')
  if (-not $Force -and (Test-Path $statusFile)) {
    $prev = Get-Content $statusFile -Raw
    if ($prev -match '^OK') {
      "--- $($c.Name) SKIP (already OK: $($prev.Trim())) ---" | Tee-Object -FilePath $log -Append
      if (-not $expectedHash -and $prev -match '^OK (\S+)') { $expectedHash = $Matches[1] }
      continue
    }
  }
  "--- $($c.Name) start $(Get-Date -Format 'HH:mm:ss') ---" | Tee-Object -FilePath $log -Append
  # Pre-config binary gate: never start a config on a binary that differs from the sweep's anchor
  # (the sweep re-checks pre/post within itself for mid-config rebuilds).
  if ($expectedHash) {
    $hNow = (Get-FileHash 'C:\git\ai\Scream-1070\build\split\strata-split-1.exe' -Algorithm SHA256).Hash
    if ($hNow -ne $expectedHash) {
      "BINARY CHANGED BEFORE $($c.Name): anchor $expectedHash, current $hNow — STOPPING (another worker rebuilt)." |
        Tee-Object -FilePath $log -Append
      $stopped = $true
      break
    }
  }
  try {
    & 'C:\git\ai\Scream-1070\scripts\win\wp16_sweep.ps1' -Name $c.Name -F32 $c.F32 -GuG $c.GuG -Bt $c.Bt -Ot1 $c.Ot1 -ExpectHash $expectedHash 2>&1 6>&1 |
      Tee-Object -FilePath $log -Append | Out-Null
  } catch {
    ("{0} threw: {1}" -f $c.Name, $_.Exception.Message) | Tee-Object -FilePath $log -Append
  }
  $status = if (Test-Path $statusFile) { Get-Content $statusFile -Raw } else { 'NO-STATUS (script died before writing)' }
  "--- $($c.Name) end $(Get-Date -Format 'HH:mm:ss') : $($status.Trim()) ---" | Tee-Object -FilePath $log -Append
  if ($status -match '^OK (\S+)') {
    $h = $Matches[1]
    if (-not $expectedHash) { $expectedHash = $h }
    elseif ($h -ne $expectedHash) {
      "BINARY CHANGED: expected $expectedHash, $($c.Name) ran on $h — STOPPING." |
        Tee-Object -FilePath $log -Append
      $stopped = $true
      break
    }
  } elseif ($status -match '^HASH-CHANGED') {
    "BINARY CHANGED INSIDE $($c.Name) — STOPPING. $status" | Tee-Object -FilePath $log -Append
    $stopped = $true
    break
  } elseif ($status -match '^WRONG-HASH') {
    "$($c.Name) refused on a foreign binary — STOPPING. $status" | Tee-Object -FilePath $log -Append
    $stopped = $true
    break
  }
  Start-Sleep -Seconds 15   # let WP15/WP17's lock waiters go first between configs
}

# --- greedy-token parity vs baseline (bench-1 vs bench-1, bench-2 vs bench-2, ktime vs ktime) ---
$parity = Join-Path $root 'parity.txt'
$ref = Join-Path $root 'baseline'
"parity vs baseline $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Set-Content $parity
foreach ($c in $configs) {
  $row = $c.Name
  foreach ($phase in 'bench-1','bench-2','ktime') {
    $a = Join-Path $ref "$phase\tokens.txt"
    $b = Join-Path $root ($c.Name + "\$phase\tokens.txt")
    if (-not (Test-Path $a) -or -not (Test-Path $b)) { $row += " | ${phase}=MISSING"; continue }
    $ta = @(Get-Content $a); $tb = @(Get-Content $b)
    if ($ta.Count -ne $tb.Count) { $row += " | ${phase}=LEN($($ta.Count)vs$($tb.Count))"; continue }
    $diff = 0
    for ($j = 0; $j -lt $ta.Count; $j++) { if ($ta[$j] -ne $tb[$j]) { $diff++ } }
    $row += " | ${phase}=$($ta.Count - $diff)/$($ta.Count)"
  }
  $row | Tee-Object -FilePath $parity -Append
}

"=== SWEEP COMPLETE $(Get-Date -Format 'HH:mm:ss') stopped=$stopped ===" | Tee-Object -FilePath $log -Append
Write-Host '=== results.csv ==='
Get-Content $csv
Write-Host '=== parity.txt ==='
Get-Content $parity