# handoff_trace.ps1 — reads the host<->GPU hand-off while it stalls, instead of inferring it from the 82 s windows.
#
# FNX_HANDOFF_TRACE=1 makes the DMA copier say which list it saw, what its calls cost and whether the driver
# accepted the batch (p100_dma.cuh), and makes a wait that gives up print the flag values it saw. Off, a stalled
# window answers with a clean DONE at 0 tok/s (docs/WINDOWS.md "The WDDM hand-off").
# FNX_SPIN_TIMEOUT_CYC shortens the waits' budget from 4e9 cycles (~2 s, hence 82 s a window) to 2e8 (~0.1 s):
# still far above a healthy hand-off, which takes milliseconds, so a timeout in this run is the real stall, just
# readable. FNX_CPU_EXPERTS=0 keeps the CPU mailbox out: every logged stall is on the copier path.
# FNX_DMA_FLUSH (parameter -Flush) forces the copier's batch out after each list: 1 waits for it, 2 and 3 only
# query it. Measured: forcing the push makes the *push itself* wait for the device (flush 1 in 4.15 s, and with 2
# the issue loop blocks for a window), while leaving it alone accepts every list in microseconds and executes it ~20
# lists late. 0 is the engine's real behaviour and what the per-call breakdown below runs with.
# -SpinCycles is the waits' budget. 2e8 (~104 ms) is "readable"; 2e6 (~1 ms) makes a stalled round run at nearly
# its real compute speed, which turns the run into a throughput test of the copy channel itself: the flag's rate of
# rise against seq then says whether the device services the copier *while computing* or only between rounds.
# -NoMtp drops --mtp nextn, i.e. the draft model's second graph and its place in the same stream's queue - the one
# thing in the engine's feeding pattern that no probe here has.
param([int]$Flush = 0, [long]$SpinCycles = 200000000, [string]$Tag = '', [switch]$NoMtp)
$ErrorActionPreference = 'Stop'
$env:FNX_P100_DMA = '1'
$env:FNX_CPU_EXPERTS = '0'
$env:FNX_HANDOFF_TRACE = '1'
$env:FNX_DMA_FLUSH = "$Flush"
$env:FNX_SPIN_TIMEOUT_CYC = "$SpinCycles"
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
$sub = 'handoff_trace' + $(if ($Flush) { "_f$Flush" } else { '' }) + $(if ($Tag) { "_$Tag" } else { '' })
$work = Join-Path $env:TEMP (Join-Path 'opencode' $sub)
New-Item -ItemType Directory -Force -Path $work | Out-Null
$req = Join-Path $work 'req.txt'
$out = Join-Path $work 'stdout.txt'
$errf = Join-Path $work 'stderr.txt'
Remove-Item $req, $out, $errf -ErrorAction SilentlyContinue
'STOP' | Set-Content $req
'GEN 4 15,20,25' | Add-Content $req

$argc = @('--serve', '--native', "`"$model`"")
if (-not $NoMtp) { $argc += @('--mtp', 'nextn', '--draft-vocab', "`"$vocab`"") }
$argc += @('--max-context', '4096')
# Start-Process needs the array; $args is PowerShell's own automatic variable, and assigning to it silently handed the
# engine nothing to run (the -NoMtp probe produced an empty log until this was renamed).
$p = Start-Process -FilePath $exe -ArgumentList $argc -WorkingDirectory $dir -RedirectStandardInput $req -RedirectStandardOutput $out -RedirectStandardError $errf -PassThru -WindowStyle Hidden

# Watch the engine image, not the handle: the port can exec, in which case $p has exited while the engine runs,
# and a run that ends at the first poll reads as a clean stop instead of the truncated one it is.
$deadline = (Get-Date).AddMinutes(20)
while ((Get-Date) -lt $deadline) {
    Start-Sleep -Seconds 10
    $o = @(Get-Content $out -ErrorAction SilentlyContinue)
    if ($o -match '^(DONE|ERR)') { Write-Host '=== the request ended ==='; break }
    if (-not @(Get-Process strata-split-1 -ErrorAction SilentlyContinue).Count) { Write-Host '=== no engine process left ==='; break }
}
$eng = @(Get-Process strata-split-1 -ErrorAction SilentlyContinue)
if ($eng.Count) {
    Write-Host '=== still serving at the deadline: stopping it ==='
    $eng | Stop-Process -Force -ErrorAction SilentlyContinue
}
Write-Host '=== stdout (last 12) ==='
Get-Content $out -ErrorAction SilentlyContinue | Select-Object -Last 12
# DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_acc> <drafts_off> <reused>
$done = @(Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match '^(READY|PP|DONE|ERR)' })
Write-Host "=== protocol: $($done.Count) lines ==="
$done | ForEach-Object { $_ }
if ($done.Count -and $done[-1] -match '^DONE') {
    # The parentheses are load-bearing: PowerShell binds the comma tighter than * and /, so without them this passes
    # one argument where the format string asks for four and throws "Index must be less than the size of the list".
    $f = ($done[-1] -split '\s+'); $gen = [double]$f[1]; $dms = [double]$f[4]
    if ($dms -gt 0) { Write-Host ("RESULT: {0} tokens decoded in {1:N0} ms = {2:N2} tok/s, prompt {3} ms" -f $gen, $dms, (($gen * 1000.0) / $dms), $f[3]) }
    else { Write-Host 'RESULT: decoded in no measurable time - the rows never arrived' }
}
# the waits' own lines are device printf, which goes to stdout; the copier's trace is stderr. Count both, and show
# the bookends: the first lists say whether anything landed at all, the last ones carry the lag's final size.
$dev = @(Get-Content $out -ErrorAction SilentlyContinue | Where-Object { $_ -match 'never landed' })
Write-Host "=== waits that gave up: $($dev.Count) ==="
$dev | Select-Object -First 3
$dev | Select-Object -Last 3
$cop = @(Get-Content $errf -ErrorAction SilentlyContinue | Where-Object { $_ -match 'DMA trace' })
Write-Host "=== copier lines: $($cop.Count) (first 4, last 6) ==="
$cop | Select-Object -First 4
$cop | Select-Object -Last 6
# The two numbers that decide the design, not the story of one list. (1) The copier's own issue time: if the calls
# are microseconds, nothing is being refused and the lag is the device's, so no host-side change fixes it. (2) The
# service ratio: the waits print what has landed against what was posted, so delta(flag) / delta(seq) over the run
# is the fraction of the staging the device actually did while the round ran. ~1 with a constant lag means the
# channel is served and the protocol is simply one step behind; well under 1 means the bytes never make it, and
# then FNX_P100_DMA=0 is not a fallback but the only design this box supports.
$w = @(Get-Content $out -ErrorAction SilentlyContinue | ForEach-Object {
        if ($_ -match 'list (\d+) never landed.*\(flag (\d+)') { [pscustomobject]@{ seq = [int]$Matches[1]; flag = [int]$Matches[2] } }
    })
if ($w.Count -ge 2) {
    $first = $w[0]; $last = $w[-1]
    $dSeq = $last.seq - $first.seq; $dFlag = $last.flag - $first.flag
    $lags = @($w | ForEach-Object { $_.seq - $_.flag })
    $srt = @($lags | Sort-Object)
    Write-Host ("=== service ratio over the run: the device landed {0} of {1} posted lists ({2:P0}), lag median {3}, max {4} ===" -f `
        $dFlag, $dSeq, $(if ($dSeq) { $dFlag / $dSeq } else { 0 }), $srt[[int]($srt.Count / 2)], $srt[-1])
}
$iss = @(Get-Content $errf -ErrorAction SilentlyContinue | ForEach-Object {
         if ($_ -match 'issued in (\d+) us') { [long]$Matches[1] }
     })
if ($iss.Count) {
    $srt = @($iss | Sort-Object)
    Write-Host ("=== copier issue time over {0} lists: median {1} us, p95 {2} us, max {3} us ===" -f `
        $iss.Count, $srt[[int]($srt.Count / 2)], $srt[[int]($srt.Count * 0.95)], $srt[-1])
}
Write-Host '=== prof lines (last 12) ==='
Get-Content $errf -ErrorAction SilentlyContinue | Where-Object { $_ -match 'fnx prof|loaded in' } | Select-Object -Last 12
