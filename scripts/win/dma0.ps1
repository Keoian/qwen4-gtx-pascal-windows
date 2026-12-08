# prof_light.ps1 — first light with the window profiler on: FNX_PROF=1, FNX_PROF_EVERY=1 (every window reported),
# a 4-token request. The contrast between the warm-up windows (fast in the previous run) and the GEN rounds
# (73 s each) is the diagnosis: which phase — cache (expert staging), ple, gu, down, att — eats the time.
$ErrorActionPreference = 'Stop'
$env:FNX_CPU_EXPERTS = '1'
$env:FNX_P100_DMA = '0'   # A/B: the kernel-copy path (no copier thread, no per-expert memops)
$env:FNX_P100_ATTN_DEC = '1'
$env:FNX_SH_IN = '0'
$env:FNX_ARENA_RESERVE_MIB = '256'
$env:FNX_PF_STAGE_MIB = '128'
$env:FNX_EXPERT_PROFILE = 'C:\git\ai\Scream-1070\engine\data\expert-routes-q35.bin'
$env:FNX_PROF = '1'
$env:FNX_PROF_EVERY = '1'

$dir = 'C:\git\ai\Scream-1070\build\split'
$exe = Join-Path $dir 'strata-split-1.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = 'C:\git\ai\Scream-1070\engine\data\draft_vocab_en.bin'
$work = Join-Path $env:TEMP 'opencode\dma0'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$req = Join-Path $work 'req.txt'
$out = Join-Path $work 'stdout.txt'
$err = Join-Path $work 'stderr.txt'
Remove-Item $req, $out, $err -ErrorAction SilentlyContinue
'STOP' | Set-Content $req
'GEN 3 15,20,25' | Add-Content $req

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
Write-Host '=== stdout ==='
Get-Content $out -ErrorAction SilentlyContinue | Select-Object -Last 12
Write-Host '=== prof lines ==='
Get-Content $err -ErrorAction SilentlyContinue | Where-Object { $_ -match 'prof|round|slot 0|loaded in' } | Select-Object -Last 40
