# wp17_prefill.ps1 — WP17 Run A: the bench.ps1 shape (512-token prompt) with the prefill instrumentation on.
# Adds to bench.ps1's env: FNX_PROF=1 (the "fnx prof branje" per-stage line + window buckets),
# FNX_PROF_EVERY=1 (report every window/pass), FNX_PF_TIMING=1 (host-side split + staging bytes),
# FNX_PF_GEMM_LOG=1 (every GEMM shape once), FNX_ROWS_F32=1 (the task's config; decode-side only — S2).
# Greedy (temperature=0), same synthetic prompt as bench.ps1, so the tokens are the parity reference.
# Artifacts -> C:\git\ai\orchestration\logs\wp17-run\run-a\. Needs the GPU lock (RULES.md).
param([string]$Tag = 'run-a', [int]$StageRows = 0, [int]$StageMib = -1, [int]$Jobv = -1, [int]$F32 = -1)
$ErrorActionPreference = 'Stop'
$env:FNX_CPU_EXPERTS = '1'
$env:FNX_P100_DMA = '0'
$env:FNX_P100_ATTN_DEC = '1'
$env:FNX_SH_IN = '0'
$env:FNX_ARENA_RESERVE_MIB = '256'
$env:FNX_PF_STAGE_MIB = '128'
$env:FNX_EXPERT_PROFILE = 'C:\git\ai\Scream-1070\engine\data\expert-routes-q35.bin'
# --- WP17 instrumentation ---
$env:FNX_PROF = '1'
$env:FNX_PROF_EVERY = '1'
$env:FNX_PF_TIMING = '1'
$env:FNX_PF_GEMM_LOG = '1'
$env:FNX_ROWS_F32 = '1'
if ($StageRows -gt 0) { $env:FNX_PF_STAGE_ROWS = "$StageRows" }
if ($StageMib -ge 0) { $env:FNX_PF_STAGE_MIB = "$StageMib" }
if ($Jobv -ge 0) { $env:FNX_PF_JOBV = "$Jobv" }
if ($F32 -ge 0) { $env:FNX_PF_F32 = "$F32" }

$dir = 'C:\git\ai\Scream-1070\build\split'
$exe = Join-Path $dir 'strata-split-1.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = 'C:\git\ai\Scream-1070\engine\data\draft_vocab_en.bin'
$art = "C:\git\ai\orchestration\logs\wp17-run\$Tag"
New-Item -ItemType Directory -Force -Path $art | Out-Null
$work = Join-Path $env:TEMP 'opencode\wp17bench'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$req = Join-Path $work 'req.txt'
$out = Join-Path $work 'stdout.txt'
$err = Join-Path $work 'stderr.txt'
Remove-Item $req, $out, $err -ErrorAction SilentlyContinue

# the binary's hash: WP15 may rebuild mid-sweep; the run must be attributable to one binary
$hash = (Get-FileHash $exe -Algorithm SHA256).Hash
"tag=$Tag hash=$hash start=$(Get-Date -Format o) stageRows=$StageRows stageMib=$StageMib jobv=$Jobv f32=$F32" | Set-Content (Join-Path $art 'run-info.txt')

$ids = (1..512 | ForEach-Object { (($_ * 7919 + 12345) % 150000) + 1 }) -join ','
'GEN 16 temperature=0 100,200,300' | Set-Content $req
"GEN 128 temperature=0 $ids" | Add-Content $req

$p = Start-Process -FilePath $exe -ArgumentList @('--serve', '--native', "`"$model`"", '--mtp', 'nextn', '--draft-vocab', "`"$vocab`"", '--max-context', '4096') -WorkingDirectory $dir -RedirectStandardInput $req -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden

$deadline = (Get-Date).AddMinutes(25)
$dones = 0
while ((Get-Date) -lt $deadline -and $dones -lt 2) {
    Start-Sleep -Seconds 5
    if ($p.HasExited) { break }
    $o = Get-Content $out -ErrorAction SilentlyContinue
    $dones = @($o | Where-Object { $_ -match '^DONE' }).Count
    if ($o -match '^ERR') { Write-Host "ENGINE ERR: $($o | Where-Object { $_ -match '^ERR' } | Select-Object -First 1)"; break }
}
if (-not $p.HasExited) { $p | Stop-Process -Force -ErrorAction SilentlyContinue }
Start-Sleep -Seconds 2
Copy-Item $out (Join-Path $art 'stdout.txt') -ErrorAction SilentlyContinue
Copy-Item $err (Join-Path $art 'stderr.txt') -ErrorAction SilentlyContinue
Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match '^T ' } | Set-Content (Join-Path $art 'tokens.txt') -ErrorAction SilentlyContinue
Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match '^DONE' } | Set-Content (Join-Path $art 'done.txt') -ErrorAction SilentlyContinue
$hash2 = (Get-FileHash $exe -Algorithm SHA256).Hash
"end=$(Get-Date -Format o) hash2=$hash2" | Add-Content (Join-Path $art 'run-info.txt')
Write-Host '--- DONE lines ---'
Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match '^(DONE|ERR)' }
Write-Host '--- branje / timing / vram lines ---'
Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match 'branje|prefill pass|prefill on card|experts .* MiB|vram:' }
Write-Host "artifacts: $art (hash $hash)"