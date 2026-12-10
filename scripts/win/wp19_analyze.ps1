# wp19_analyze.ps1 — WP19: the phase-1 knob table from the saved artifacts. For each config: the steady
# late-decode T=2 window buckets (the LAST 10 `fnx prof T=2` lines of bench-1/stderr.txt, averaged — the
# steady regime WP15's attribution used), the T=3 average, the bench write rate, and the token count.
# Output: logs\wp19-run\table.md + the console. Reads only; no GPU.
$root = 'C:\git\ai\orchestration\logs\wp19-run'
$order = @('r0_base','hc_up2_1','hc_f16','rr_fast','hc1_0','rr_rq4','hc_up2_2',
           'new_off','new_skip','new_r4t2','new_both')
$buckets = @('hc','qkvz+ab','gdn','out','sum','idx','qkv','att','wo','router','cache','gu','down','join','head','ple')

function Get-Steady([string]$stderrFile, [string]$T, [int]$Last) {
  if (-not (Test-Path $stderrFile)) { return $null }
  $lines = @(Select-String -Path $stderrFile -Pattern "fnx prof T=$T n=" | ForEach-Object { $_.Line })
  if (-not $lines.Count) { return $null }
  $lines = $lines | Select-Object -Last $Last
  $acc = @{}; foreach ($b in $buckets) { $acc[$b] = 0.0 }
  $tot = 0.0; $n = 0
  foreach ($l in $lines) {
    if ($l -notmatch 'total ([\d.]+) ms:(.*)$') { continue }
    $tot += [double]$Matches[1]; $n++
    foreach ($m in [regex]::Matches($Matches[2], '(\S+) ([\d.]+)')) {
      $k = $m.Groups[1].Value; $v = [double]$m.Groups[2].Value
      if ($acc.ContainsKey($k)) { $acc[$k] += $v }
    }
  }
  if (-not $n) { return $null }
  $r = @{ total = $tot / $n; n = $n }
  foreach ($b in $buckets) { $r[$b] = $acc[$b] / $n }
  return $r
}

function Get-Write([string]$doneFile) {
  if (-not (Test-Path $doneFile)) { return $null }
  $dones = @(Get-Content $doneFile | Where-Object { $_ -match '^DONE' })
  if (-not $dones.Count) { return $null }
  $f = ($dones[-1]) -split ' '
  if ([int]$f[1] -ne 128) { return $null }
  return [double]$f[1] * 1000 / [double]$f[4]
}

$md = @()
$md += '# WP19 knob table (generated ' + (Get-Date -Format 'yyyy-MM-dd HH:mm') + ')'
$md += ''
$md += 'Steady = the LAST 10 T=2 prof lines of each config''s bench-1 (late decode, warm cache). Buckets in ms; win = bench write tok/s.'
$md += ''
$hdr = '| config | win | T=2 total | ' + ($buckets -join ' | ') + ' |'
$md += $hdr
$md += ('|---|---|---|' + (('---|' * $buckets.Count)))
foreach ($cfg in $order) {
  $err = Join-Path $root "$cfg\bench-1\stderr.txt"
  $done = Join-Path $root "$cfg\bench-1\done.txt"
  $s2 = Get-Steady $err '2' 10
  $s3 = Get-Steady $err '3' 5
  $w = Get-Write $done
  if (-not $s2 -and -not $w) { continue }
  $cells = @()
  if ($s2) {
    $cells += ('{0:N2}' -f $s2.total)
    foreach ($b in $buckets) { $cells += ('{0:N2}' -f $s2[$b]) }
  } else { $cells += @('—' * ($buckets.Count + 1)) }
  $md += ('| ' + $cfg + ' | ' + $(if ($w) { '{0:N1}' -f $w } else { '—' }) + ' | ' + ($cells -join ' | ') + ' |')
  if ($s3) { $md += ('| ' + $cfg + ' (T=3 ×' + $s3.n + ') |  | ' + ('{0:N2}' -f $s3.total) + ' | ' + (($buckets | ForEach-Object { '{0:N2}' -f $s3[$_] }) -join ' | ') + ' |') }
}
$md += ''
$md += '## Token parity vs r0_base (bench-1)'
$md += '```'
$ref = Join-Path $root 'r0_base\bench-1\tokens.txt'
if (Test-Path $ref) {
  $ta = @(Get-Content $ref)
  foreach ($cfg in $order) {
    if ($cfg -eq 'r0_base') { continue }
    $t = Join-Path $root "$cfg\bench-1\tokens.txt"
    if (-not (Test-Path $t)) { continue }
    $tb = @(Get-Content $t)
    if ($ta.Count -ne $tb.Count) { $md += "$cfg : LEN($($tb.Count)vs$($ta.Count))"; continue }
    $diff = 0; $first = -1
    for ($j = 0; $j -lt $ta.Count; $j++) { if ($ta[$j] -ne $tb[$j]) { $diff++; if ($first -lt 0) { $first = $j } } }
    if ($diff -eq 0) { $md += "$cfg : $($ta.Count)/$($ta.Count) EXACT" } else { $md += "$cfg : $($ta.Count - $diff)/$($ta.Count) (first@$first)" }
  }
} else { $md += 'r0_base tokens missing' }
$md += '```'
$out = Join-Path $root 'table.md'
$md | Set-Content $out
$md | ForEach-Object { Write-Host $_ }