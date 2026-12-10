# bench.ps1 — Phase 3's baseline: prompt-reading and token-writing speed of Q2_K_XL on the single 1070.
# The engine times each request itself (the DONE line carries prompt_ms/decode_ms), so raw token ids are fine:
# the work a window does depends on the row count, not the values. Greedy (temperature=0) both requests:
# a 16-token warm-up first (clocks, any lazy capture), then the bench: a 512-id prompt, 128 tokens written.
#
# -Dma defaults to 0 — the interim path that actually serves (8.9 tok/s, docs/WINDOWS.md's gate table). With -Dma 1
# the window stalls on the per-layer k_dma_wait and every number is the timeout, not the model; that switch is the
# A/B the hand-off work uses, not the baseline. -Ctx is capped by VRAM: 4096 is what an 8 GB card holds alongside
# the arenas, so the plan's 32K figure is not reachable here yet and the baseline records what this box runs.
param([int]$Dma = 0, [int]$Ctx = 4096, [string]$Tag = '')
$ErrorActionPreference = 'Stop'
$env:FNX_CPU_EXPERTS = '1'
$env:FNX_P100_DMA = "$Dma"
$env:FNX_P100_ATTN_DEC = '1'
$env:FNX_SH_IN = '0'
$env:FNX_ARENA_RESERVE_MIB = '256'
$env:FNX_PF_STAGE_MIB = '128'
$env:FNX_EXPERT_PROFILE = 'C:\git\ai\Scream-1070\engine\data\expert-routes-q35.bin'

$dir = 'C:\git\ai\Scream-1070\build\split'
$exe = Join-Path $dir 'strata-split-1.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = 'C:\git\ai\Scream-1070\engine\data\draft_vocab_en.bin'
$work = Join-Path $env:TEMP 'opencode\bench'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$req = Join-Path $work 'req.txt'
$out = Join-Path $work 'stdout.txt'
$err = Join-Path $work 'stderr.txt'
Remove-Item $req, $out, $err -ErrorAction SilentlyContinue

$ids = (1..512 | ForEach-Object { (($_ * 7919 + 12345) % 150000) + 1 }) -join ','
'GEN 16 temperature=0 100,200,300' | Set-Content $req
"GEN 128 temperature=0 $ids" | Add-Content $req

$p = Start-Process -FilePath $exe -ArgumentList @('--serve', '--native', "`"$model`"", '--mtp', 'nextn', '--draft-vocab', "`"$vocab`"", '--max-context', "$Ctx") -WorkingDirectory $dir -RedirectStandardInput $req -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden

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
Write-Host '--- stdout ---'
Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match '^(DONE|ERR|PP|RESUME)' -or $_ -notmatch '^\s*$' } | Select-Object -Last 12
Write-Host '--- stderr tail ---'
Get-Content $err -Tail 8 -ErrorAction SilentlyContinue
Write-Host '--- parsed ---'
Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match '^DONE' } | ForEach-Object {
    $f = $_ -split ' '
    # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_acc> <drafts_off> <reused>
    $gen = [int]$f[1]; $pt = [int]$f[2]; $pms = [double]$f[3]; $dms = [double]$f[4]
    # The rates MUST be computed into variables first: `-f $pt, $pms, $pt * 1000 / $pms` is a
    # precedence trap (comma binds tighter than -f, and -f binds tighter than */ — so the format
    # is applied to ($pt, $pms, $pt) and the result string gets *repeated* 1000x, then [double]'d
    # -> FormatException). Found 9 Dec by WP4's first baseline run; see orchestration\logs\wp4-baseline.md.
    $rateR = $pt * 1000 / $pms
    $rateW = $gen * 1000 / $dms
    if ($pms -gt 0) { Write-Host ("prompt: {0} tokens in {1:N0} ms = {2:N1} tok/s reading" -f $pt, $pms, $rateR) }
    if ($dms -gt 0) { Write-Host ("writing: {0} tokens in {1:N0} ms = {2:N1} tok/s" -f $gen, $dms, $rateW) }
}