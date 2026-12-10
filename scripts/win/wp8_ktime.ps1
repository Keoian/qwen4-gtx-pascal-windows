# wp8_ktime.ps1 — WP8: the served DMA=0 run with FNX_KTIME=1 (WP1's instrumentation) PLUS nvidia-smi
# clock/throttle polling beside it, to test whether the in-engine FFN slowdown (~13 GB/s vs 66 standalone)
# is a GPU clock-state effect under WDDM. Modeled on ktime_run.ps1 (WP1's; read-only here) with two
# changes: the logs go to C:\git\ai\orchestration\logs\wp8-run\ (WP1's wp1-run\ evidence is untouched)
# and GEN 48 instead of GEN 8, for ~48 steady-state rounds (~4-5 s of decode) of clock samples.
# Needs the GPU lock (RULES.md): nothing else on the card while it runs.
$ErrorActionPreference = 'Stop'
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

$dir = 'C:\git\ai\Scream-1070\build\split'
$exe = Join-Path $dir 'strata-split-1.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = 'C:\git\ai\Scream-1070\engine\data\draft_vocab_en.bin'
$work = Join-Path $env:TEMP 'opencode\wp8'
$keep = 'C:\git\ai\orchestration\logs\wp8-run'
New-Item -ItemType Directory -Force -Path $work | Out-Null
New-Item -ItemType Directory -Force -Path $keep | Out-Null
$req = Join-Path $work 'req.txt'
$out = Join-Path $work 'stdout.txt'
$err = Join-Path $work 'stderr.txt'
$smi = Join-Path $work 'smi.csv'
$flag = Join-Path $work 'smi.stop'
Remove-Item $req, $out, $err, $smi, $flag -ErrorAction SilentlyContinue
'STOP' | Set-Content $req
'GEN 48 15,20,25' | Add-Content $req

# the clock poller beside the run (its own process; ended by the stop flag)
$smiJob = Start-Process pwsh -ArgumentList @('-NoProfile', '-File', 'C:\git\ai\Scream-1070\scripts\win\wp8_smi.ps1',
    '-OutFile', $smi, '-Minutes', '25', '-StopFlag', $flag) -PassThru -WindowStyle Hidden

$p = Start-Process -FilePath $exe -ArgumentList @('--serve', '--native', "`"$model`"", '--mtp', 'nextn', '--draft-vocab', "`"$vocab`"", '--max-context', '4096') -WorkingDirectory $dir -RedirectStandardInput $req -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden

$deadline = (Get-Date).AddMinutes(30)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 10
    if ($p.HasExited) { break }
    $o = Get-Content $out -Raw -ErrorAction SilentlyContinue
    if ($o -match 'DONE') { break }
    if ($o -match 'ERR ') { break }
}
if (-not $p.HasExited) { $p | Stop-Process -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 2
New-Item -ItemType File -Path $flag -Force | Out-Null   # end the poller
Start-Sleep -Seconds 2
if (-not $smiJob.HasExited) { $smiJob | Stop-Process -Force -ErrorAction SilentlyContinue }
Copy-Item $out, $err, $smi -Destination $keep -Force
Add-Content -Path (Join-Path $keep 'stdout.txt') -Value "`n--- engine stderr diagnostics (fnx ktime / fnx prof) ---`n"
Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match '^fnx ktime|^sfnx: a round|slot 0' } | Add-Content -Path (Join-Path $keep 'stdout.txt')
Write-Host '=== stdout (last 12) ==='
Get-Content $out -ErrorAction SilentlyContinue | Select-Object -Last 12
Write-Host '=== fnx ktime lines ==='
Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match 'fnx ktime' }
Write-Host "=== logs kept in $keep ==="
