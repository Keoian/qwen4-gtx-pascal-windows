# wp19_phase1.ps1 — WP19 phase 1: the attribution measurements on the CURRENT binary (no rebuild; the
# task's WP16b clause). One wp19_sweep config at a time (each takes and releases the lock itself, so
# WP18/WP16b interleave between configs):
#   r0_base    — the gate config (F32=1 GU_G=4): bench x1 (PROF buckets) + the GEN-8 ktime anchor.
#   hc_up2_1/2 — FNX_HC_UP2 (k_hc's early up-weight loads; hc bucket 4.39 ms is the top OTHER term).
#   hc1_0      — FNX_HC1=0 (the one-barrier form off at T<=3; hc's barrier cost).
#   rr_fast    — FNX_RR_FAST=1 (the router's fast topk; router bucket 1.60 ms).
#   rr_rq4     — FNX_RR_RQ4=1 (the router's warps take 4 rows at every window size).
#   hc_f16     — FNX_HC_F16=1 (hc's dots in HFMA2 instead of dp4a — the FP16-audit follow-up: on GP104
#                the HFMA2 pipe is the 1/64 trap; this measures whether hc's short dots escape it. Tokens
#                may differ (H16 changes the sums' inputs) — recorded as divergence info, never adopted
#                without a parity gate.)
# Parity reference: r0_base's bench tokens (144) + ktime tokens (8) vs the WP16 baseline record.
param(
  [string]$ExpectHash = '',   # anchor for every config (default: the binary at launch)
  [string[]]$Only = @()       # run a subset of the configs (default: all)
)
$ErrorActionPreference = 'Continue'
$exe = 'C:\git\ai\Scream-1070\build\split\strata-split-1.exe'
if (-not $ExpectHash) { $ExpectHash = (Get-FileHash $exe -Algorithm SHA256).Hash }
$root = 'C:\git\ai\orchestration\logs\wp19-run'
New-Item -ItemType Directory -Force -Path $root | Out-Null
if (-not (Test-Path (Join-Path $root 'results.csv'))) { 'config|phase|metrics|hash|status|ts' | Set-Content (Join-Path $root 'results.csv') }
"=== WP19 phase 1 start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') anchor=$ExpectHash ===" | Tee-Object -FilePath (Join-Path $root 'driver.log') -Append

$configs = @(
  @{ Name='r0_base';  Knobs='';                                  Benches=1; Ktime=$true  },
  @{ Name='hc_up2_1'; Knobs='FNX_HC_UP2=1';                      Benches=1; Ktime=$false },
  @{ Name='hc_f16';   Knobs='FNX_HC_F16=1';                      Benches=1; Ktime=$false },
  @{ Name='rr_fast';  Knobs='FNX_RR_FAST=1';                     Benches=1; Ktime=$false }
)
# (trimmed 01:05 from 7 to these 4 — the queue is congested (WP16b/WP18) and the fix cycle is the
#  deliverable; hc1_0/rr_rq4/hc_up2_2 stay in the script's history and can run later by re-adding.)
foreach ($c in $configs) {
  if ($Only.Count -and $Only -notcontains $c.Name) { continue }
  $statusFile = Join-Path $root ($c.Name + '\STATUS')
  if (Test-Path $statusFile) {
    $prev = Get-Content $statusFile -Raw
    if ($prev -match ([regex]::Escape("OK $ExpectHash"))) {
      "--- $($c.Name) SKIP (already OK on the anchor) ---" | Tee-Object -FilePath (Join-Path $root 'driver.log') -Append
      continue
    }
  }
  "--- $($c.Name) start $(Get-Date -Format 'HH:mm:ss') ---" | Tee-Object -FilePath (Join-Path $root 'driver.log') -Append
  $hNow = (Get-FileHash $exe -Algorithm SHA256).Hash
  if ($hNow -ne $ExpectHash) {
    "BINARY CHANGED BEFORE $($c.Name): anchor $ExpectHash, current $hNow — STOPPING." | Tee-Object -FilePath (Join-Path $root 'driver.log') -Append
    break
  }
  try {
    # hashtable splat (named binding): an ARRAY splat with an empty $Knobs misbinds parameters
    # (reproduced 00:17 — the binder hands '-Knobs'/'-Benches' to the wrong parameter)
    $p = @{ Name = $c.Name; Knobs = $c.Knobs; Benches = $c.Benches; ExpectHash = $ExpectHash; Owner = 'WP19' }
    if ($c.Ktime) { $p['Ktime'] = $true }
    & 'C:\git\ai\Scream-1070\scripts\win\wp19_sweep.ps1' @p 2>&1 |
      Tee-Object -FilePath (Join-Path $root 'driver.log') -Append | Out-Null
  } catch {
    ("{0} threw: {1}" -f $c.Name, $_.Exception.Message) | Tee-Object -FilePath (Join-Path $root 'driver.log') -Append
  }
  $status = if (Test-Path $statusFile) { (Get-Content $statusFile -Raw).Trim() } else { 'NO-STATUS' }
  "--- $($c.Name) end $(Get-Date -Format 'HH:mm:ss') : $status ---" | Tee-Object -FilePath (Join-Path $root 'driver.log') -Append
  Start-Sleep -Seconds 15   # gap for any other worker's lock waiter
}
"=== WP19 phase 1 complete $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Tee-Object -FilePath (Join-Path $root 'driver.log') -Append
Write-Host '=== results.csv ==='
Get-Content (Join-Path $root 'results.csv')