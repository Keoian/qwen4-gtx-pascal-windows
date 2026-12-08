# first_light.ps1 — R1's gate: the engine loads Q2_K_XL on the single GTX 1070 and serves one request.
# The engine's stdout is the line protocol: READY <max_ctx> stop when loaded, then PP/T/DONE per request.
# The request (GEN 8 15,20,25 — a 3-id prompt, 8 new tokens, raw ids: the engine does not tokenize) sits in the
# redirected stdin file and is read once the load finishes; the script kills the engine when DONE lands.
$ErrorActionPreference = 'Stop'
$env:FNX_CPU_EXPERTS = '1'   # Q2_K_XL's experts are IQ3_XXS/IQ3_S/IQ4_XS — the CPU path has no decoders for
                             # those yet, so the engine says "off: a layer's experts are of a type the CPU path
                             # has no decoder for" and misses copy back over PCIe; the decoders are a Phase 4 item
$env:FNX_P100_DMA = '1'      # the copy engine the expert staging runs on (FNX_CPU_EXPERTS needs it)
$env:FNX_P100_ATTN_DEC = '1' # the P100 decode-attention kernels (the production template sets it; sm_61 runs the FNX_ARCH < 70 branch)
$env:FNX_SH_IN = '0'         # the production template's value: the shared expert rides its own branch, not fused into
                             # the Q4_K launch — the draft block's Q4_K down would otherwise take moe_down's unit
                             # check, whose 32-value units do not fit 256-value blocks
# 8 GB's placement math: the arena's need includes the reserve + 2x the prompt staging cap; 512+2x384 overshot the
# floor-limited movable experts by ~205. zzz's 256 reserve + a 128 staging cap close the gap.
$env:FNX_ARENA_RESERVE_MIB = '256'
$env:FNX_PF_STAGE_MIB = '128'
# the q35 routing profile (2*40*256 tallies); the default expert-routes.bin is the fnx model's (48*512)
$env:FNX_EXPERT_PROFILE = 'C:\git\ai\Scream-1070\engine\data\expert-routes-q35.bin'
# tight-RAM fallback (engram table read from its file instead of copied into RAM):
# $env:FNX_PLE_RAM = '0'

$dir = 'C:\git\ai\Scream-1070\build\split'
$exe = Join-Path $dir 'strata-split-1.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = 'C:\git\ai\Scream-1070\engine\data\draft_vocab_en.bin'
$work = Join-Path $env:TEMP 'opencode\first_light'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$req = Join-Path $work 'req.txt'
$out = Join-Path $work 'stdout.txt'
$err = Join-Path $work 'stderr.txt'
Remove-Item $req, $out, $err -ErrorAction SilentlyContinue
'STOP' | Set-Content $req          # ends the serve loop after the request (if STOP means quit)
'GEN 8 15,20,25' | Add-Content $req

$p = Start-Process -FilePath $exe -ArgumentList @('--serve', '--native', "`"$model`"", '--mtp', 'nextn', '--draft-vocab', "`"$vocab`"", '--max-context', '4096') -WorkingDirectory $dir -RedirectStandardInput $req -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden

$deadline = (Get-Date).AddMinutes(25)
$seen = @{}
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 5
    if ($p.HasExited) { break }
    $o = Get-Content $out -ErrorAction SilentlyContinue
    $e = Get-Content $err -ErrorAction SilentlyContinue
    foreach ($line in @($o) + @($e)) {
        if ($null -eq $line -or $line -eq '') { continue }
        if (-not $seen.ContainsKey($line)) {
            $seen[$line] = $true
            Write-Host ("| " + $line)
        }
    }
    if ($o -match '^DONE' -or ($o -join "`n") -match 'DONE ') { Write-Host '=== DONE seen ==='; break }
    if ($e -match 'throw|terminate|fatal|Cannot|cannot open|out of memory|OOM') { Write-Host '=== error text on stderr ==='; break }
}
if (-not $p.HasExited) {
    Write-Host '=== killing the engine ==='
    $p | Stop-Process -Force -ErrorAction SilentlyContinue
}
Write-Host '--- stderr tail ---'
Get-Content $err -Tail 25 -ErrorAction SilentlyContinue
Write-Host '--- stdout tail ---'
Get-Content $out -Tail 15 -ErrorAction SilentlyContinue