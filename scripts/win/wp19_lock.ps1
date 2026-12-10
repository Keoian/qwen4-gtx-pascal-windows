# wp19_lock.ps1 — WP19's gpu.lock helper for the fix cycle (RULES.md line 12: an engine/src edit +
# build + ctest + run cycle happens under ONE hold; the hold spans my edit tool-calls, so acquire/
# release are separate steps here rather than inside a driver).
#   -Acquire            wait for the lock (30 s retry, 180 min cap), write owner.txt = WP19
#   -Release            remove the lock ONLY if owner.txt still says WP19 (never another worker's)
#   -Status             report state
param([switch]$Acquire, [switch]$Release, [switch]$Status)
$ErrorActionPreference = 'Stop'
$lock = 'C:\git\ai\orchestration\gpu.lock'
if ($Status) {
  if (Test-Path $lock) { "HELD by: $(Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)" } else { 'FREE' }
  exit 0
}
if ($Acquire) {
  if (Test-Path $lock) {
    $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
    if ($owner -match 'WP19') { Write-Host 'already held by WP19'; exit 0 }
    Write-Host "held by '$owner' — waiting..."
  }
  $waited = 0
  while ($true) {
    if (-not (Test-Path $lock)) {
      try { New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null; break }
      catch { Start-Sleep -Seconds 30; $waited += 30 }
    } else { Start-Sleep -Seconds 30; $waited += 30 }
    if ($waited -ge 10800) { throw 'gpu.lock still held after 180 min' }
  }
  Set-Content (Join-Path $lock 'owner.txt') 'WP19'
  Write-Host "acquired $(Get-Date -Format 'HH:mm:ss')"
  exit 0
}
if ($Release) {
  if (-not (Test-Path $lock)) { Write-Host 'lock already free'; exit 0 }
  $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
  if ($owner -notmatch 'WP19') { throw "refusing to release: owner is '$owner', not WP19" }
  Remove-Item $lock -Recurse -Force
  Write-Host "released $(Get-Date -Format 'HH:mm:ss')"
  exit 0
}
Write-Host 'usage: -Acquire | -Release | -Status'