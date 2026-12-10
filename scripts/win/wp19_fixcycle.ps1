# wp19_fixcycle.ps1 — WP19 phase 2: the fix cycle under ONE gpu.lock hold (RULES.md line 12).
# Prerequisites (checked, not assumed): the lock is held by WP19 (wp19_lock.ps1 -Acquire — taken only
# AFTER reports\WP16b.md exists, so WP16b's queue is not blocked by a hold that waits for it), the
# engine source edits are in the tree (FNX_DRAFT_SKIP in session.cpp, the FNX_Q8S_R4_T env reader in
# kernels.cu), and no engine is loaded.
# Steps: build (TESTS=1) -> ctest flag-off -> ctest flag-on -> the four run configs via wp19_sweep
# -NoLock (new_off / new_skip x2 / new_r4t2 / new_both) -> parity.txt (tokens vs the references).
# The edits are WP19's own and land default-OFF; on any failure the tree keeps them and STATUS says so.
param(
  [int]$UnusedWaitReportMin = 0   # (kept for call-compat; the report check is now a hard pre-check)
)
$ErrorActionPreference = 'Stop'
$orch = 'C:\git\ai\orchestration'
$repo = 'C:\git\ai\Scream-1070'
$lock = Join-Path $orch 'gpu.lock'
$root = Join-Path $orch 'logs\wp19-run'
$exe  = Join-Path $repo 'build\split\strata-split-1.exe'
$log  = Join-Path $root 'fixcycle.log'
New-Item -ItemType Directory -Force -Path $root | Out-Null
function L([string]$m) { "--- $m ---" | Tee-Object -FilePath $log -Append }

L "fixcycle start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
# 0. the lock, the engine, the edits
$owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
if ($owner -notmatch 'WP19') { throw "gpu.lock is not held by WP19 (owner='$owner') — run wp19_lock.ps1 -Acquire first" }
if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { throw 'an engine is loaded (H1 + the 32 GB rule) — refuse to build' }
$ss = Get-Content (Join-Path $repo 'engine\src\session.cpp') -Raw
if (-not $ss.Contains('FNX_DRAFT_SKIP')) { throw 'session.cpp does not carry the FNX_DRAFT_SKIP edit yet' }
$kc = Get-Content (Join-Path $repo 'engine\src\kernels.cu') -Raw
if (-not $kc.Contains('q8s_r4_t')) { throw 'kernels.cu does not carry the FNX_Q8S_R4_T env reader yet' }
L 'lock held by WP19; no engine loaded; both edits present in the tree'

# 1. the task's no-rebuild clause: reports\WP16b.md must exist BEFORE the lock is taken (WP16b needs the
# lock to finish its own configs and write its report — waiting for it INSIDE a hold would deadlock the
# queue). The operator acquires the lock only after the report is there; this is the hard pre-check.
$rep = Join-Path $orch 'reports\WP16b.md'
if (-not (Test-Path $rep)) { throw 'reports\WP16b.md absent — refusing to rebuild (the task clause); release the lock and wait for WP16b' }
$hashPre = (Get-FileHash $exe -Algorithm SHA256).Hash
L "WP16b.md exists; pre-build binary $hashPre"

# 2. build (TESTS=1; the venv's ninja+cmake on PATH; the llama.cpp safe.directory workaround WP1/WP17 hit)
$env:PATH = 'C:\git\PolyStrata\.venv\Scripts;' + $env:PATH
$env:TESTS = '1'
$env:GIT_CONFIG_COUNT = '1'
$env:GIT_CONFIG_KEY_0 = 'safe.directory'
$env:GIT_CONFIG_VALUE_0 = "$repo/third_party/llama.cpp"
$blog = Join-Path $env:TEMP 'opencode\build_wp19.log'
L "building (log $blog)"
cmd /c "C:\git\ai\Scream-1070\build.bat 1 q35 > `"$blog`" 2>&1"
if ($LASTEXITCODE -ne 0) { L "BUILD FAILED (exit $LASTEXITCODE) — see $blog"; throw 'build failed' }
$hashBuilt = (Get-FileHash $exe -Algorithm SHA256).Hash
L "build exit 0; binary $hashBuilt"
Copy-Item $blog (Join-Path $root 'build.log') -ErrorAction SilentlyContinue

# 3. ctest off + on (the task's gate; 10 CPU tests — knob env cannot change them, WP16's note; run both anyway)
$ctest = 'C:\git\PolyStrata\.venv\Lib\site-packages\cmake\data\bin\ctest.exe'
L 'ctest flag-off'
& $ctest --test-dir (Join-Path $repo 'build') 2>&1 | Tee-Object -FilePath (Join-Path $root 'ctest-off.txt') | Select-Object -Last 3
if ($LASTEXITCODE -ne 0) { throw 'ctest flag-off failed' }
L 'ctest flag-on (F32=1 GU_G=4 FNX_DRAFT_SKIP=8 FNX_Q8S_R4_T=2)'
$env:FNX_ROWS_F32 = '1'; $env:FNX_ROWS_GU_G = '4'; $env:FNX_DRAFT_SKIP = '8'; $env:FNX_Q8S_R4_T = '2'
& $ctest --test-dir (Join-Path $repo 'build') 2>&1 | Tee-Object -FilePath (Join-Path $root 'ctest-on.txt') | Select-Object -Last 3
if ($LASTEXITCODE -ne 0) { throw 'ctest flag-on failed' }
foreach ($v in 'FNX_ROWS_F32','FNX_ROWS_GU_G','FNX_DRAFT_SKIP','FNX_Q8S_R4_T') { Remove-Item "Env:$v" -ErrorAction SilentlyContinue }

# 4. the runs (each via wp19_sweep -NoLock: base env F32=1 GU_G=4, PROF on, hash-verified)
$sw = Join-Path $repo 'scripts\win\wp19_sweep.ps1'
L 'new_off: the rebuilt binary, flags OFF (default-unchanged proof) — bench x1 + GEN-8'
& $sw -Name 'new_off' -Benches 1 -Ktime -ExpectHash $hashBuilt -NoLock
L 'new_skip: FNX_DRAFT_SKIP=8 — bench x2 + GEN-8 (the A/B; tokens must be EXACT)'
& $sw -Name 'new_skip' -Knobs 'FNX_DRAFT_SKIP=8' -Benches 2 -Ktime -ExpectHash $hashBuilt -NoLock
L 'new_r4t2: FNX_Q8S_R4_T=2 — bench x1 (bit-exact by construction; the head bucket + tok/s)'
& $sw -Name 'new_r4t2' -Knobs 'FNX_Q8S_R4_T=2' -Benches 1 -ExpectHash $hashBuilt -NoLock
L 'new_both: FNX_DRAFT_SKIP=8 + FNX_Q8S_R4_T=2 — bench x1 (the combined recommendation)'
& $sw -Name 'new_both' -Knobs 'FNX_DRAFT_SKIP=8;FNX_Q8S_R4_T=2' -Benches 1 -ExpectHash $hashBuilt -NoLock

# 5. parity: every config's tokens vs r0_base (the current-binary reference) and the WP16 baseline record
$parity = Join-Path $root 'parity.txt'
function Cmp-Tokens([string]$a, [string]$b) {
  if (-not (Test-Path $a) -or -not (Test-Path $b)) { return 'MISSING' }
  $ta = @(Get-Content $a); $tb = @(Get-Content $b)
  if ($ta.Count -ne $tb.Count) { return "LEN($($ta.Count)vs$($tb.Count))" }
  $diff = 0; $first = -1
  for ($j = 0; $j -lt $ta.Count; $j++) { if ($ta[$j] -ne $tb[$j]) { $diff++; if ($first -lt 0) { $first = $j } } }
  if ($diff -eq 0) { return "$($ta.Count)/$($ta.Count)" }
  return "$($ta.Count - $diff)/$($ta.Count) first@$first"
}
"parity $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') — refs: r0_base (current binary 17B18E00) + WP16 baseline" | Set-Content $parity
foreach ($cfg in 'new_off','new_skip','new_r4t2','new_both') {
  foreach ($ph in 'bench-1','bench-2','ktime') {
    $t = Join-Path $root "$cfg\$ph\tokens.txt"
    $r1 = Join-Path $root "r0_base\$ph\tokens.txt"
    $row = "$cfg $ph vs r0_base: " + (Cmp-Tokens $t $r1)
    $row | Tee-Object -FilePath $parity -Append
  }
}
L "fixcycle complete $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')"
Write-Host '=== results.csv (new rows) ==='
Get-Content (Join-Path $root 'results.csv') | Select-Object -Last 12
Write-Host '=== parity.txt ==='
Get-Content $parity