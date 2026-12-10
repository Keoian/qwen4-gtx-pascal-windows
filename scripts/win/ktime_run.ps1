# ktime_run.ps1 — WP1: the served DMA=0 run with FNX_KTIME=1, the in-engine %globaltimer instrumentation of the
# MoE row kernels and the cache copy (true kernel walls + the copy's bytes/rate), beside the window profiler's
# buckets (FNX_PROF=1, FNX_PROF_EVERY=1: every window reported). Modeled on dma0.ps1 — the same config that serves
# at 8.9 tok/s — with GEN 8 instead of GEN 3 for a steadier per-window average. The run's stdout/stderr are copied
# to C:\git\ai\orchestration\logs\wp1-run\ (the acceptance evidence). Needs the GPU lock (RULES.md): nothing else
# on the card while it runs (the model load alone pins ~16 GB + 11 GB engram).
$ErrorActionPreference = 'Stop'
$env:FNX_CPU_EXPERTS = '1'
$env:FNX_P100_DMA = '0'   # the kernel-copy path (the one FNX_KTIME instruments: k_cache_copy_side on st3)
$env:FNX_P100_ATTN_DEC = '1'
$env:FNX_SH_IN = '0'
$env:FNX_ARENA_RESERVE_MIB = '256'
$env:FNX_PF_STAGE_MIB = '128'
$env:FNX_EXPERT_PROFILE = 'C:\git\ai\Scream-1070\engine\data\expert-routes-q35.bin'
$env:FNX_PROF = '1'
$env:FNX_PROF_EVERY = '1'
$env:FNX_KTIME = '1'   # WP1: the instrumentation this run exists for

$dir = 'C:\git\ai\Scream-1070\build\split'
$exe = Join-Path $dir 'strata-split-1.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = 'C:\git\ai\Scream-1070\engine\data\draft_vocab_en.bin'
$work = Join-Path $env:TEMP 'opencode\ktime'
$keep = 'C:\git\ai\orchestration\logs\wp1-run'
New-Item -ItemType Directory -Force -Path $work | Out-Null
New-Item -ItemType Directory -Force -Path $keep | Out-Null
$req = Join-Path $work 'req.txt'
$out = Join-Path $work 'stdout.txt'
$err = Join-Path $work 'stderr.txt'
Remove-Item $req, $out, $err -ErrorAction SilentlyContinue
'STOP' | Set-Content $req
'GEN 8 15,20,25' | Add-Content $req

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
Copy-Item $out, $err -Destination $keep -Force
# The engine prints its diagnostics (fnx ktime / fnx prof) on stderr; the acceptance check reads stdout.txt.
# Append the diagnostic lines to the stdout copy, clearly marked, so `Select-String stdout.txt 'fnx ktime'` hits.
Add-Content -Path (Join-Path $keep 'stdout.txt') -Value "`n--- engine stderr diagnostics (fnx ktime / fnx prof) ---`n"
Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match '^fnx ktime|^sfnx: a round|slot 0' } | Add-Content -Path (Join-Path $keep 'stdout.txt')
Write-Host '=== stdout (last 12) ==='
Get-Content $out -ErrorAction SilentlyContinue | Select-Object -Last 12
Write-Host '=== fnx ktime lines ==='
Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match 'fnx ktime' }
Write-Host '=== fnx prof lines (last 20) ==='
Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match 'prof|round|slot 0|loaded in' } | Select-Object -Last 20
Write-Host "=== logs kept in $keep ==="