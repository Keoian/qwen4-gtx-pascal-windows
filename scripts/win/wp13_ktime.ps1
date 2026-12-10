# run_ktime.ps1 — WP13: one served DMA=0 run with FNX_KTIME=1 for the FNX_ROWS_F32 A/B (flag off / on).
# Replicates WP10's logs\wp10-run\run_ktime.ps1 (which replicates WP1's ktime_run.ps1) with the flag
# swapped for FNX_ROWS_GU_G: same env, same request (STOP + GEN 8 15,20,25), same 4096 ctx, so the
# `fnx ktime` lines are directly comparable to WP1's (logs\wp1-run\stdout.txt: T=1 warm gu_true=20.91,
# first request round T=1 gu_true=20.16) and WP10's (logs\wp10-run\ktime-default\: 21.29 / 20.39).
# Needs the GPU lock (RULES.md). Artifacts: logs\wp13-run\ktime-<tag>\{stdout,stderr,req,run-info}.txt
param([Parameter(Mandatory=$true)][string]$Tag, [string]$F32 = '')
$ErrorActionPreference = 'Stop'
$lock = 'C:\git\ai\orchestration\gpu.lock'
if (-not (Test-Path $lock)) { throw 'gpu.lock absent — acquire it first (RULES.md)' }
$owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
if ($owner -notmatch 'WP13') { throw "gpu.lock owner is '$owner', not WP13" }
if (Get-Process strata-split-1 -ErrorAction SilentlyContinue) { throw 'an engine is already loaded (H1)' }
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
if ($F32 -ne '') { $env:FNX_ROWS_F32 = $F32 } else { Remove-Item Env:FNX_ROWS_F32 -ErrorAction SilentlyContinue }

$dir = 'C:\git\ai\Scream-1070\build\split'
$exe = Join-Path $dir 'strata-split-1.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = 'C:\git\ai\Scream-1070\engine\data\draft_vocab_en.bin'
$keep = "C:\git\ai\orchestration\logs\wp13-run\ktime-$Tag"
New-Item -ItemType Directory -Force -Path $keep | Out-Null
$req = Join-Path $keep 'req.txt'
$out = Join-Path $keep 'stdout.txt'
$err = Join-Path $keep 'stderr.txt'
Remove-Item $req, $out, $err -ErrorAction SilentlyContinue
'STOP' | Set-Content $req
'GEN 8 15,20,25' | Add-Content $req
"tag=$Tag f32='$F32' start=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Set-Content (Join-Path $keep 'run-info.txt')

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
$p | Wait-Process -Timeout 60 -ErrorAction SilentlyContinue
"end=$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Add-Content (Join-Path $keep 'run-info.txt')
Write-Host "=== ktime-${Tag}: stdout T/DONE lines ==="
Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match '^(T |DONE|ERR)' }
Write-Host "=== ktime-${Tag}: fnx ktime lines ==="
Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match 'fnx ktime' }
Write-Host "=== ktime-${Tag}: round/slot lines ==="
Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match '^sfnx: slot 0|^sfnx: a round|loaded in' } | Select-Object -Last 6