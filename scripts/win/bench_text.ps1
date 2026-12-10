# bench_text.ps1 - WP21: the real-text decode bench. bench.ps1 measures reading/writing speed on
# synthetic ids (a 512-id prompt whose values are ((i*7919+12345) % 150000)+1 and a 3-id warm-up):
# fine for timing (a window's work depends on the row count, not the values), but it cannot see
# WHAT the model writes, and its draft acceptance is meaningless (an unpredictable synthetic prompt
# gets 0/162 - WP19). This bench feeds a REAL prompt from the eval gate's cache (the WP18 set,
# default long_med: 390 tokens, the closest analogue to the 512-id baseline), generates greedily,
# and reports:
#   - reading/writing tok/s from the engine's own DONE line (same parse as bench.ps1),
#   - speculative-draft acceptance: drafts_accepted/drafts_offered + tokens per round,
#   - the generated TEXT (the serve protocol's T <id> lines decoded with the repo's tokenizer,
#     scripts\win\eval_tok) - saved and printed, so a content regression is visible, not just a rate.
#
# Usage:
#   pwsh scripts\win\bench_text.ps1                          # long_med, 128 tokens, default env
#   pwsh scripts\win\bench_text.ps1 -Prompt long_doc -Gen 256
#   pwsh scripts\win\bench_text.ps1 -Tag skip8 -EnvSet 'FNX_DRAFT_SKIP=8'   # any flag A/B
#
# GPU discipline (RULES.md): the lock is acquired for the whole serve run and released after it
# (bench.ps1 has no lock logic - this script must not repeat that); no engine may be loaded already
# (H1); free RAM checked before the load; the binary hash + full env recorded in the run's STATUS.
# Output: C:\git\ai\orchestration\logs\wp21-run\benchtext-<tag>\{stdout,stderr,req,tokens.txt,
#          text.txt,summary.txt,STATUS}
param(
    [int]$Dma = 0,
    [int]$Ctx = 4096,
    [int]$Gen = 128,
    [int]$Warm = 16,
    [string]$Prompt = 'long_med',
    [string]$Tag = '',
    [string]$EnvSet = '',
    [int]$TimeoutMin = 30
)
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$refDir = Join-Path $repo 'scripts\win\eval_ref'
$tokBuild = Join-Path $env:TEMP 'opencode\eval\tok-build'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$dir = Join-Path $repo 'build\split'
$exe = Join-Path $dir 'strata-split-1.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$vocab = Join-Path $repo 'engine\data\draft_vocab_en.bin'
if (-not $Tag) { $Tag = "${Prompt}_g$Gen" + $(if ($Dma) { "_dma$Dma" } else { '' }) }
$outDir = Join-Path 'C:\git\ai\orchestration\logs\wp21-run' "benchtext-$Tag"
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

if (-not (Test-Path $exe)) { throw "no $exe - build the engine first (build.bat 1 q35)" }
if (-not (Test-Path $model)) { throw "no model at $model" }
$idsPath = Join-Path $refDir "prompts\$Prompt.ids"
if (-not (Test-Path $idsPath)) { throw "no such prompt in the eval_ref cache: $Prompt (names: see scripts\win\eval_ref\prompt_manifest.txt)" }
$ids = (Get-Content $idsPath -Raw).Trim()

# the env: bench.ps1's set (WP4's baseline measured on it), plus any -EnvSet overrides
$envMap = [ordered]@{
    FNX_CPU_EXPERTS        = '1'
    FNX_P100_DMA           = "$Dma"
    FNX_P100_ATTN_DEC      = '1'
    FNX_SH_IN              = '0'
    FNX_ARENA_RESERVE_MIB  = '256'
    FNX_PF_STAGE_MIB       = '128'
    FNX_EXPERT_PROFILE     = (Join-Path $repo 'engine\data\expert-routes-q35.bin')
}
foreach ($kv in $EnvSet.Split(';')) {
    if ($kv.Trim()) {
        $i = $kv.IndexOf('=')
        if ($i -lt 1) { throw "-EnvSet entry wants K=V: '$kv'" }
        $envMap[$kv.Substring(0, $i).Trim()] = $kv.Substring($i + 1).Trim()
    }
}

# the tokenizer for decoding the generated text (CPU build; the gate's verify checked it)
$tok = Get-ChildItem $tokBuild -Recurse -Filter eval_tok.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
if (-not $tok) {
    Write-Host 'eval_tok.exe not found - building it (scripts\win\eval_build_tok.ps1) ...'
    & (Join-Path $repo 'scripts\win\eval_build_tok.ps1') | Out-Null
    $tok = Get-ChildItem $tokBuild -Recurse -Filter eval_tok.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
}
if (-not $tok) { throw 'eval_tok.exe still missing - cannot decode the generated text' }
# the tokenizer reads the model's vocab through llama.cpp, which cannot read the ORIGINAL fused
# GGUF: WP18's split file (the one the reference cache was made from), EVAL_TOK_MODEL overriding.
# WP24: the split file's durable home is beside the original model; the %TEMP% copies are legacy.
$llamaModel = $null
foreach ($c in @($env:EVAL_TOK_MODEL,
                 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf',
                 (Join-Path $env:TEMP 'opencode\wp18\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf'),
                 (Join-Path $env:TEMP 'opencode\eval\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf'))) {
    if ($c -and (Test-Path $c)) { $llamaModel = $c; break }
}
if (-not $llamaModel) { throw ('no llama.cpp-loadable GGUF for the decode step (tried EVAL_TOK_MODEL, the durable split path C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\, and the legacy %TEMP% paths); make one with scripts\win\wp18_gguf_split.py') }

function Hash-Of([string]$path) { (Get-FileHash $path -Algorithm SHA256).Hash.Substring(0, 16) }

$hashBefore = Hash-Of $exe
$req = Join-Path $outDir 'req.txt'
$out = Join-Path $outDir 'stdout.txt'
$err = Join-Path $outDir 'stderr.txt'
Remove-Item $req, $out, $err -ErrorAction SilentlyContinue
# the same two requests bench.ps1 sends: a warm-up (clocks, lazy captures), then the real one
"GEN $Warm temperature=0 100,200,300" | Set-Content $req
"GEN $Gen temperature=0 $ids" | Add-Content $req

$deadline = (Get-Date).AddMinutes($TimeoutMin)
# --- the lock is held for the whole serve run -------------------------------------------------
$acquired = $false
$deadlineLock = (Get-Date).AddMinutes(240)
while (-not $acquired) {
    try {
        New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
        Set-Content (Join-Path $lock 'owner.txt') "WP21 benchtext $Tag"
        $acquired = $true
        Write-Host ("[{0}] gpu.lock acquired: benchtext {1}" -f (Get-Date -Format 'HH:mm:ss'), $Tag)
    } catch {
        $owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
        if ((Get-Date) -ge $deadlineLock) { throw 'gpu.lock: timed out after 240 min' }
        Write-Host ("[{0}] gpu.lock held by {1} - waiting 30 s" -f (Get-Date -Format 'HH:mm:ss'), $owner)
        Start-Sleep -Seconds 30
    }
}
try {
    # H1 + RAM (the 32 GB box): no engine may be loaded, and none may still be finishing
    $wait = (Get-Date).AddMinutes(30)
    while ((Get-Date) -lt $wait) {
        $p = Get-Process strata-split-1,split_fnx_run,eval_drv,wp18_drv -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Write-Host ("[{0}] engine process(es) still running - waiting 60 s" -f (Get-Date -Format 'HH:mm:ss'))
        Start-Sleep -Seconds 60
    }
    if (Get-Process strata-split-1,split_fnx_run,eval_drv,wp18_drv -ErrorAction SilentlyContinue) { throw 'an engine is already loaded (H1)' }
    $freeMB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
    Write-Host ("free RAM: {0} MiB" -f $freeMB)
    if ($freeMB -lt 18000) { throw "free RAM $freeMB MiB < 18000 - the engine load needs the box" }

    foreach ($k in $envMap.Keys) { Set-Item "Env:$k" $envMap[$k] }
    $t0 = Get-Date
    $p = Start-Process -FilePath $exe -ArgumentList @('--serve', '--native', "`"$model`"", '--mtp', 'nextn', '--draft-vocab', "`"$vocab`"", '--max-context', "$Ctx") -WorkingDirectory $dir -RedirectStandardInput $req -RedirectStandardOutput $out -RedirectStandardError $err -PassThru -WindowStyle Hidden
    $dones = 0
    while ((Get-Date) -lt $deadline -and $dones -lt 2) {
        Start-Sleep -Seconds 5
        if ($p.HasExited) { break }
        $o = Get-Content $out -ErrorAction SilentlyContinue
        $dones = @($o | Where-Object { $_ -match '^DONE' }).Count
        if ($o -match '^ERR') { Write-Host "ENGINE ERR: $($o | Where-Object { $_ -match '^ERR' } | Select-Object -First 1)"; break }
    }
    if (-not $p.HasExited) { $p | Stop-Process -Force -ErrorAction SilentlyContinue }
    $gone = (Get-Date).AddSeconds(60)
    while (-not $p.HasExited -and (Get-Date) -lt $gone) { Start-Sleep -Milliseconds 500; $p.Refresh() }
    $dur = ((Get-Date) - $t0).TotalSeconds

    # --- parse: the warm-up's T ids are the first ones; the real request's follow the first DONE
    $lines = Get-Content $out -ErrorAction SilentlyContinue
    $dones = @($lines | Where-Object { $_ -match '^DONE' })
    $realToks = @()
    $seenFirstDone = $false
    foreach ($l in $lines) {
        if ($l -match '^DONE') { $seenFirstDone = $true; continue }
        if ($seenFirstDone -and $l -match '^T (\d+)') { $realToks += [int]$matches[1] }
    }
    $realToks | Set-Content (Join-Path $outDir 'tokens.txt') -Encoding ascii

    $summary = @()
    foreach ($d in $dones) {
        $f = $d -split ' '
        # DONE <generated> <prompt_tokens> <prompt_ms> <decode_ms> <finish> <drafts_acc> <drafts_off> <reused>
        $gen = [int]$f[1]; $pt = [int]$f[2]; $pms = [double]$f[3]; $dms = [double]$f[4]
        $fin = $f[5]; $dacc = [long]$f[6]; $doff = [long]$f[7]; $reused = [int]$f[8]
        $rateR = if ($pms -gt 0) { $pt * 1000 / $pms } else { 0 }
        $rateW = if ($dms -gt 0) { $gen * 1000 / $dms } else { 0 }
        $acc = if ($doff -gt 0) { 100.0 * $dacc / $doff } else { 0 }
        $summary += ("DONE gen={0} prompt={1} tok in {2:N0} ms = {3:N1} tok/s reading | {0} tok in {4:N0} ms = {5:N1} tok/s writing | finish={6} | drafts {7}/{8} = {9:N1}% accepted | reused={10}" -f `
            $gen, $pt, $pms, $rateR, $dms, $rateW, $fin, $dacc, $doff, $acc, $reused)
    }

    # --- decode the generated text (the point of the exercise: see WHAT was written)
    $textFile = Join-Path $outDir 'text.txt'
    $decNote = 'decode skipped (no tokens)'
    if ($realToks.Count -gt 0) {
        $gdir = Join-Path $outDir 'tok-in'
        New-Item -ItemType Directory -Force -Path $gdir | Out-Null
        Set-Content (Join-Path $gdir 'gen.ids') ($realToks -join ',') -Encoding ascii
        & $tok dec $llamaModel $gdir $outDir 1> (Join-Path $outDir 'decode.log') 2>&1
        if ($LASTEXITCODE -eq 0 -and (Test-Path (Join-Path $outDir 'gen.text'))) {
            Move-Item (Join-Path $outDir 'gen.text') $textFile -Force
            $decNote = "decoded $($realToks.Count) tokens -> text.txt"
        } else {
            $decNote = "decode FAILED (rc=$LASTEXITCODE); see decode.log"
        }
    }

    $hashAfter = Hash-Of $exe
    $envstr = ($envMap.GetEnumerator() | ForEach-Object { "$($_.Key)=$($_.Value)" }) -join ' '
    @(
        "benchtext $Tag  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  dur=${dur}s"
        "prompt: $Prompt ($(((Get-Content $idsPath -Raw).Trim() -split ',').Count) tokens from eval_ref)  gen: $Gen  warm: $Warm"
        "binary: $exe sha256(16)=$hashBefore -> $hashAfter"
        "env: $envstr"
        "ctx: $Ctx  dma: $Dma"
    ) + $summary + @("decode: $decNote") | Set-Content (Join-Path $outDir 'STATUS') -Encoding ascii

    Write-Host '--- summary ---'
    $summary | ForEach-Object { Write-Host $_ }
    Write-Host "decode: $decNote"
    if (Test-Path $textFile) {
        $t = Get-Content $textFile -Raw
        Write-Host '--- generated text (first 600 chars) ---'
        Write-Host $t.Substring(0, [Math]::Min(600, $t.Length))
    }
    Write-Host "--- stderr tail ---"
    Get-Content $err -Tail 6 -ErrorAction SilentlyContinue
    if ($hashBefore -ne $hashAfter) { Write-Host "WARNING: strata-split-1.exe changed mid-run ($hashBefore -> $hashAfter); re-run for a clean record" }
    Write-Host "artifacts: $outDir"
    if ($dones.Count -lt 2) { throw "the serve run produced $($dones.Count)/2 DONE lines - see $outDir" }
} finally {
    foreach ($k in $envMap.Keys) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
    $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
    if ($owner -match 'WP21') {
        Remove-Item $lock -Recurse -Force
        Write-Host ("[{0}] gpu.lock released" -f (Get-Date -Format 'HH:mm:ss'))
    }
}