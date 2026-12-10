# wp16_analyze.ps1 — WP16: turn the sweep artifacts (logs\wp16-run\<cfg>\) into the ranked table.
# Per config: bench read/write tok/s (mean + spread over the 2 runs), ktime request-round walls
# (gu_true / down_true / copy + the fnx prof cache bucket) at T=1,2,3, and the parity row.
# Output: stdout + logs\wp16-run\table.md. Read-only over the artifacts; no GPU needed.
$ErrorActionPreference = 'Stop'
$root = 'C:\git\ai\orchestration\logs\wp16-run'
$outMd = Join-Path $root 'table.md'

# config order (the sweep's order); any dir under $root that is not one of these + not ctest-* is skipped
# WP16b: f32_g4_pf appended; f32_g4 now holds the 17B18E00 re-anchor run (the CA5FD769 one is archived
# as f32_g4@CA5FD769). The binary column is read from each config's STATUS so the table is never
# mixed-binary unlabeled (WP16 log's hand-off rule).
$order = @('baseline','f32','f32_g4','f32_g8','f32_bt128','f32_g4_bt128','f32_g4_bt128_ot1','f32_bt64','f32_g4_pf')

function Get-DoneRates([string]$doneFile) {
  if (-not (Test-Path $doneFile)) { return $null }
  $dones = @(Get-Content $doneFile | Where-Object { $_ -match '^DONE' })
  if ($dones.Count -lt 1) { return $null }
  $f = ($dones[-1]) -split ' '
  if ($f.Count -lt 5) { return $null }
  $gen = [int]$f[1]; $pt = [int]$f[2]; $pms = [double]$f[3]; $dms = [double]$f[4]
  if ($pt -le 0 -or $dms -le 0) { return $null }
  return [pscustomobject]@{ Read = $pt * 1000 / $pms; Write = $gen * 1000 / $dms }
}

# request-round ktime lines: everything after the first T=16 line (warm-up = T=1..16 ascending)
function Get-RequestLines([string]$file) {
  if (-not (Test-Path $file)) { return @() }
  $lines = @(Get-Content $file)
  $idx = -1
  for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i] -match 'T=16\b') { $idx = $i; break } }
  if ($idx -lt 0) { return @($lines | Select-Object -Last 8) }   # fallback: last 8
  return @($lines | Select-Object -Skip ($idx + 1))
}

$rows = @()
foreach ($cfg in $order) {
  $dir = Join-Path $root $cfg
  if (-not (Test-Path $dir)) { continue }
  $b1 = Get-DoneRates (Join-Path $dir 'bench-1\done.txt')
  $b2 = Get-DoneRates (Join-Path $dir 'bench-2\done.txt')
  $reads = @(); $writes = @()
  if ($b1) { $reads += $b1.Read; $writes += $b1.Write }
  if ($b2) { $reads += $b2.Read; $writes += $b2.Write }
  $readMean = if ($reads.Count) { ($reads | Measure-Object -Average).Average } else { $null }
  $writeMean = if ($writes.Count) { ($writes | Measure-Object -Average).Average } else { $null }
  $readSpread = if ($reads.Count -gt 1) { ($reads | Measure-Object -Maximum).Maximum - ($reads | Measure-Object -Minimum).Minimum } else { 0 }
  $writeSpread = if ($writes.Count -gt 1) { ($writes | Measure-Object -Maximum).Maximum - ($writes | Measure-Object -Minimum).Minimum } else { 0 }

  # ktime walls per T (request rounds): gu_true / down_true / copy; cache from the prof lines
  $kt = Get-RequestLines (Join-Path $dir 'ktime\ktime-lines.txt')
  $pf = Get-RequestLines (Join-Path $dir 'ktime\prof-lines.txt')
  $walls = @{}
  foreach ($t in 1, 2, 3) {
    $gu = @(); $dn = @(); $cp = @(); $cacheVals = @()
    foreach ($l in $kt) {
      if ($l -match "T=$t\b" -and $l -match 'gu_true=([\d.]+).*down_true=([\d.]+).*copy=([\d.]+)') {
        $gu += [double]$Matches[1]; $dn += [double]$Matches[2]; $cp += [double]$Matches[3]
      }
    }
    foreach ($l in $pf) {
      if ($l -match "T=$t\b" -and $l -match 'cache ([\d.]+)') { $cacheVals += [double]$Matches[1] }
    }
    $walls[$t] = [pscustomobject]@{ N = $gu.Count; Gu = $gu; Down = $dn; Copy = $cp; Cache = $cacheVals }
  }
  $rows += [pscustomobject]@{ Cfg = $cfg; ReadMean = $readMean; ReadSpread = $readSpread; WriteMean = $writeMean; WriteSpread = $writeSpread; Walls = $walls }
}

function Fmt-Wall {
  param($Vals)
  $vals = @($Vals)   # a single-element array can arrive unwrapped as a scalar; 0.0 is a FALSY scalar —
                     # without the wrap, copy=0.00 rendered as DASH (found on the baseline's T=1 row)
  if ($vals.Count -eq 0) { return '—' }
  if ($vals.Count -eq 1) { return ('{0:N2}' -f $vals[0]) }
  $mn = ($vals | Measure-Object -Minimum).Minimum; $mx = ($vals | Measure-Object -Maximum).Maximum
  return ('{0:N2}..{1:N2}' -f $mn, $mx)
}

$md = @()
$md += '# WP16 sweep table (generated ' + (Get-Date -Format 'yyyy-MM-dd HH:mm') + ' — WP16b; binary per config from its STATUS)'
$md += ''
$md += '| config | binary | read tok/s (mean, spread) | write tok/s (mean, spread) | T=1 gu/down/copy/cache | T=2 gu/down | T=3 gu/down |'
$md += '|---|---|---|---|---|---|---|'
foreach ($r in $rows) {
  $w1 = $r.Walls[1]; $w2 = $r.Walls[2]; $w3 = $r.Walls[3]
  $t1 = ('{0} / {1} / {2} / {3}' -f (Fmt-Wall $w1.Gu), (Fmt-Wall $w1.Down), (Fmt-Wall $w1.Copy), (Fmt-Wall $w1.Cache))
  $t2 = ('{0} / {1}' -f (Fmt-Wall $w2.Gu), (Fmt-Wall $w2.Down))
  $t3 = ('{0} / {1}' -f (Fmt-Wall $w3.Gu), (Fmt-Wall $w3.Down))
  $rm = if ($null -ne $r.ReadMean) { ('{0:N1} (±{1:N1})' -f $r.ReadMean, $r.ReadSpread) } else { '—' }
  $wm = if ($null -ne $r.WriteMean) { ('{0:N1} (±{1:N1})' -f $r.WriteMean, $r.WriteSpread) } else { '—' }
  $st = Join-Path $root ($r.Cfg + '\STATUS')
  $bh = '—'
  if (Test-Path $st) {
    $sc = Get-Content $st -Raw
    if ($sc -match '^(OK|FAIL|HASH-CHANGED|WRONG-HASH) (\S{8})') { $bh = $Matches[2] }
    elseif ($sc -match '^(OK|FAIL|HASH-CHANGED|WRONG-HASH)') { $bh = $Matches[1] }
  }
  $md += ('| {0} | {1} | {2} | {3} | {4} | {5} | {6} |' -f $r.Cfg, $bh, $rm, $wm, $t1, $t2, $t3)
}
$md += ''
$md += '## Parity (T-lines vs baseline; labeled by file — parity-b.txt is the NEWER WP16b re-anchor sweep; the parity.txt MISSING rows are WP16''s historical record from the blocked 21:54 configs, since re-run)'
$md += '```'
if (Test-Path (Join-Path $root 'parity.txt')) { $md += '--- parity.txt (WP16, 21:55, historical) ---'; $md += @(Get-Content (Join-Path $root 'parity.txt')) }
if (Test-Path (Join-Path $root 'parity-b.txt')) { $md += '--- parity-b.txt (WP16b, current) ---'; $md += @(Get-Content (Join-Path $root 'parity-b.txt')) }
$md += '```'
$md += ''
$md += '## results.csv'
$md += '```'
if (Test-Path (Join-Path $root 'results.csv')) { $md += @(Get-Content (Join-Path $root 'results.csv')) }
$md += '```'

$md | Set-Content $outMd
$md | ForEach-Object { Write-Host $_ }