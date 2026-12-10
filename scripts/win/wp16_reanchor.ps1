# wp16_reanchor.ps1 — WP16b driver: re-anchor to the CURRENT engine binary and run the configs WP16 was
# blocked on (log wp16-knobs.md O1-O3) + WP17's composition check. Six configs, ALL with FNX_ROWS_F32=1:
#   f32_g4 (re-anchor reference — reproduces WP16's CA5FD769 cell on the new binary),
#   f32_bt128, f32_g4_bt128, f32_g4_bt128_ot1, f32_bt64, f32_g4_pf (f32+g4+FNX_PF_F32=1+FNX_PF_JOBV=4).
# The anchor is the current build\split\strata-split-1.exe SHA256 at launch (-ExpectHash overrides).
# Resume-safe: a config is skipped ONLY if its STATUS is already OK on the anchor hash.
# Stops on a binary change before/inside a config (another worker rebuilt) — reports which configs ran
# on which hash (launch-prompt clause). One gpu.lock hold per config (wp16_sweep.ps1 acquires/releases).
# Parity: each config's bench-1/bench-2/ktime T-lines vs logs\wp16-run\baseline (WP16's CA5FD769 record);
# the f32_g4 re-anchor reference validates the binary hop itself. -> parity-b.txt (parity.txt untouched).
param(
  [string]$ExpectHash = '',
  [switch]$Force
)
$ErrorActionPreference = 'Continue'
$orch = 'C:\git\ai\orchestration'
$exe  = 'C:\git\ai\Scream-1070\build\split\strata-split-1.exe'
$root = Join-Path $orch 'logs\wp16-run'
$log  = Join-Path $root 'driver-b.log'
$csv  = Join-Path $root 'results.csv'
New-Item -ItemType Directory -Force -Path $root | Out-Null
if (-not (Test-Path $csv)) { 'config|phase|metrics|hash|status|ts' | Set-Content $csv }

$configs = @(
  @{ Name='f32_g4';           F32='1'; GuG='4'; Bt='';    Ot1=''; Pf32=''; Jobv=''  },  # re-anchor reference
  @{ Name='f32_bt128';        F32='1'; GuG='';  Bt='128'; Ot1=''; Pf32=''; Jobv=''  },
  @{ Name='f32_g4_bt128';     F32='1'; GuG='4'; Bt='128'; Ot1=''; Pf32=''; Jobv=''  },
  @{ Name='f32_g4_bt128_ot1'; F32='1'; GuG='4'; Bt='128'; Ot1='1'; Pf32=''; Jobv=''  },
  @{ Name='f32_bt64';         F32='1'; GuG='';  Bt='64';  Ot1=''; Pf32=''; Jobv=''  },
  @{ Name='f32_g4_pf';        F32='1'; GuG='4'; Bt='';    Ot1=''; Pf32='1'; Jobv='4' }   # WP17 prefill flags
)

if (-not $ExpectHash) { $ExpectHash = (Get-FileHash $exe -Algorithm SHA256).Hash }
"=== WP16b re-anchor sweep start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') anchor=$ExpectHash force=$Force ===" |
  Tee-Object -FilePath $log -Append

$stopped = $false
foreach ($c in $configs) {
  $statusFile = Join-Path $root ($c.Name + '\STATUS')
  if (-not $Force -and (Test-Path $statusFile)) {
    $prev = Get-Content $statusFile -Raw
    if ($prev -match ([regex]::Escape("OK $ExpectHash"))) {
      "--- $($c.Name) SKIP (already OK on the anchor: $($prev.Trim())) ---" | Tee-Object -FilePath $log -Append
      continue
    }
  }
  "--- $($c.Name) start $(Get-Date -Format 'HH:mm:ss') ---" | Tee-Object -FilePath $log -Append
  # Pre-config binary gate: never start a config on a binary that differs from the anchor.
  $hNow = (Get-FileHash $exe -Algorithm SHA256).Hash
  if ($hNow -ne $ExpectHash) {
    "BINARY CHANGED BEFORE $($c.Name): anchor $ExpectHash, current $hNow — STOPPING (another worker rebuilt)." |
      Tee-Object -FilePath $log -Append
    $stopped = $true
    break
  }
  try {
    & 'C:\git\ai\Scream-1070\scripts\win\wp16_sweep.ps1' -Name $c.Name -F32 $c.F32 -GuG $c.GuG -Bt $c.Bt -Ot1 $c.Ot1 `
      -Pf32 $c.Pf32 -Jobv $c.Jobv -ExpectHash $ExpectHash -Owner 'WP16b' 2>&1 6>&1 |
      Tee-Object -FilePath $log -Append | Out-Null
  } catch {
    ("{0} threw: {1}" -f $c.Name, $_.Exception.Message) | Tee-Object -FilePath $log -Append
  }
  $status = if (Test-Path $statusFile) { Get-Content $statusFile -Raw } else { 'NO-STATUS (script died before writing)' }
  "--- $($c.Name) end $(Get-Date -Format 'HH:mm:ss') : $($status.Trim()) ---" | Tee-Object -FilePath $log -Append
  if ($status -match '^OK (\S+)') {
    if ($Matches[1] -ne $ExpectHash) {
      "BINARY CHANGED: anchor $ExpectHash, $($c.Name) ran on $($Matches[1]) — STOPPING." |
        Tee-Object -FilePath $log -Append
      $stopped = $true
      break
    }
  } elseif ($status -match '^(HASH-CHANGED|WRONG-HASH)') {
    "$($c.Name) stopped the sweep — $status" | Tee-Object -FilePath $log -Append
    $stopped = $true
    break
  }
  Start-Sleep -Seconds 15   # gap for any other worker's lock waiter
}

# --- greedy-token parity vs the baseline record (bench-1 vs bench-1, bench-2 vs bench-2, ktime vs ktime) ---
$parity = Join-Path $root 'parity-b.txt'
$ref = Join-Path $root 'baseline'
"parity vs baseline (CA5FD769 record) — WP16b, $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss'), anchor $ExpectHash" | Set-Content $parity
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

"=== WP16b SWEEP COMPLETE $(Get-Date -Format 'HH:mm:ss') stopped=$stopped ===" | Tee-Object -FilePath $log -Append
Write-Host '=== results.csv (new rows) ==='
Get-Content $csv | Select-Object -Last 20
Write-Host '=== parity-b.txt ==='
Get-Content $parity