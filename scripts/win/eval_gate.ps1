# eval_gate.ps1 - WP21: the permanent real-text correctness gate. The repo's tests all used
# synthetic token ids and the repo had no tokenizer, so the engine's real-prompt decode collapse
# (WP18: ~23% teacher-forced top-1 vs a llama.cpp CPU reference, every config alike) went unnoticed.
# This gate makes a silent correctness regression impossible:
#
#   1. verify the cached reference (scripts\win\eval_ref: WP18's llama.cpp 3cf0325 CPU fp32 top-64
#      .lgr + greedy + text for the 21 real prompts, sha256-pinned by MANIFEST.txt)
#   2. verify the repo's tokenizer (scripts\win\eval_tok) against that cache: ids -> text -> ids
#      round-trip, ids == WP18's tokenization, dec == the reference's rendering
#   3. run the engine (WP18's driver over the build's split_fnx_run objects - proven byte-identical
#      to split_fnx_run's logits) over the 21 prompts: teacher-forced top-64 .lgr along the
#      reference's own continuation + a free greedy run, under ANY env flag set (-EnvSet)
#   4. decode the engine's greedy ids to text, compare with the reference (eval_analyze.py):
#      top-1 agreement, KL, first-divergence step, side-by-side text
#   5. exit nonzero when the aggregate teacher-forced top-1 is below -MinTop1 (default 90.0)
#
# Usage:
#   pwsh scripts\win\eval_gate.ps1                        # the gate, default env, tag "default"
#   pwsh scripts\win\eval_gate.ps1 -Tag f32 -EnvSet 'FNX_ROWS_F32=1;FNX_ROWS_GU_G=4'
#   pwsh scripts\win\eval_gate.ps1 -Mode verify           # cache + tokenizer only (no GPU)
#   pwsh scripts\win\eval_gate.ps1 -Mode analyze -Tag x   # re-judge an existing run (no GPU)
#   pwsh scripts\win\eval_gate.ps1 -Mode ref              # REGENERATE the reference cache (needs
#                                                         # wp18_refllama; no engine may be loaded)
#
# GPU discipline (RULES.md): the lock is acquired for the engine run and released after it; the
# binary/driver identity and the full env are recorded in the run's STATUS before and after. No
# engine may be loaded already (H1); free RAM is checked before every model load (the 32 GB box).
# A llama.cpp CPU inference (only -Mode ref) never runs concurrently with the engine either.
param(
    [ValidateSet('all', 'verify', 'run', 'analyze', 'ref')]
    [string]$Mode = 'all',
    [string]$Tag = 'default',
    [double]$MinTop1 = 90.0,
    [string]$EnvSet = '',
    [string]$Prompts = '',
    [string]$RunDir = ''
)
$ErrorActionPreference = 'Stop'

$repo = 'C:\git\ai\Scream-1070'
$refDir = Join-Path $repo 'scripts\win\eval_ref'
$tokSrc = Join-Path $repo 'scripts\win\eval_tok'
$tokBuild = Join-Path $env:TEMP 'opencode\eval\tok-build'
$drvExe = Join-Path $env:TEMP 'opencode\eval\eval_drv.exe'
$drvManifest = Join-Path $env:TEMP 'opencode\eval\drv_build_manifest.txt'
$serve = Join-Path $repo 'build\split\strata-split-1.exe'
$fnxrun = Join-Path $repo 'build\split\split_fnx_run.exe'
$model = 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf'
$lock = 'C:\git\ai\orchestration\gpu.lock'
$logs = 'C:\git\ai\orchestration\logs'
if (-not $RunDir) { $RunDir = Join-Path $logs ("wp21-run\gate-" + $Tag) }

# the base env: WP18's sweep set (proven: its driver's logits are byte-identical to split_fnx_run's,
# and serve's greedy tokens reproduce WP17's record). FNX_CPU_EXPERTS deliberately unset (off on
# card with DMA=0; the driver's path never starts the CPU pool).
$baseEnv = [ordered]@{
    FNX_SH_IN              = '0'
    FNX_P100_DMA           = '0'
    FNX_P100_ATTN_DEC      = '1'
    FNX_ARENA_RESERVE_MIB  = '256'
    FNX_PF_STAGE_MIB       = '128'
    FNX_EXPERT_PROFILE     = (Join-Path $repo 'engine\data\expert-routes-q35.bin')
    FNX_MAX_CTX            = '4096'
}
$overEnv = [ordered]@{}
foreach ($kv in $EnvSet.Split(';')) {
    if ($kv.Trim()) {
        $i = $kv.IndexOf('=')
        if ($i -lt 1) { throw "-EnvSet entry wants K=V: '$kv'" }
        $overEnv[$kv.Substring(0, $i).Trim()] = $kv.Substring($i + 1).Trim()
    }
}

function Find-EvalTok {
    Get-ChildItem $tokBuild -Recurse -Filter eval_tok.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
}

function Resolve-LlamaModel {
    # The pinned llama.cpp (3cf0325) cannot read the ORIGINAL fused GGUF (it does not know the fused
    # attn_qkv_gate/ssm_beta_alpha/hc_*_down_inject tensors - WP18's report); WP18's converter splits
    # them into the single file llama.cpp loads, and the eval_ref cache was made from that file, so
    # the tokenizer - the reference's own vocab and pieces - must be read from it too.
    # WP24: the split file has a durable home beside the original model
    # (C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\); the old volatile
    # %TEMP% copies (WP18's, then WP21's) remain only as legacy fallbacks. EVAL_TOK_MODEL overrides.
    $cands = @($env:EVAL_TOK_MODEL,
               'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf',
               (Join-Path $env:TEMP 'opencode\wp18\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf'),
               (Join-Path $env:TEMP 'opencode\eval\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf'))
    foreach ($c in $cands) {
        if ($c -and (Test-Path $c)) { return $c }
    }
    throw ('no llama.cpp-loadable GGUF found (tried EVAL_TOK_MODEL, the durable split path C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\, and the legacy %TEMP% paths). The pinned llama.cpp cannot read the original fused file; make the split one (streamed, originals read-only, ~27 GB output): python C:\git\ai\Scream-1070\scripts\win\wp18_gguf_split.py C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL\Qwen4-35B-A3B-UD-Q2_K_XL-00001-of-00002.gguf C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf  (or set EVAL_TOK_MODEL=<OUT.gguf>)')
}

function Hash-Of([string]$path) { (Get-FileHash $path -Algorithm SHA256).Hash.Substring(0, 16) }

function Free-Ram-Mib { [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024) }

function Assert-No-Engine([string]$why) {
    $deadline = (Get-Date).AddMinutes(30)
    while ((Get-Date) -lt $deadline) {
        $p = Get-Process strata-split-1,split_fnx_run,eval_drv,wp18_drv -ErrorAction SilentlyContinue
        if (-not $p) { break }
        Write-Host ("[{0}] engine process(es) still running ({1}) - waiting 60 s [{2}]" -f (Get-Date -Format 'HH:mm:ss'), (($p | ForEach-Object { $_.Id }) -join ','), $why)
        Start-Sleep -Seconds 60
    }
    if (Get-Process strata-split-1,split_fnx_run,eval_drv,wp18_drv -ErrorAction SilentlyContinue) { throw "an engine/driver is already loaded (H1) [$why]" }
    $freeMB = Free-Ram-Mib
    Write-Host ("free RAM: {0} MiB [{1}]" -f $freeMB, $why)
    if ($freeMB -lt 18000) { throw "free RAM $freeMB MiB < 18000 - a model load needs the box [$why]" }
}

function Acquire-Lock([string]$why) {
    $deadline = (Get-Date).AddMinutes(240)
    while ((Get-Date) -lt $deadline) {
        try {
            New-Item -ItemType Directory -Path $lock -ErrorAction Stop | Out-Null
            Set-Content (Join-Path $lock 'owner.txt') "WP21 ($why)"
            Write-Host ("[{0}] gpu.lock acquired: {1}" -f (Get-Date -Format 'HH:mm:ss'), $why)
            return
        } catch {
            $owner = (Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue)
            Write-Host ("[{0}] gpu.lock held by {1} - waiting 30 s" -f (Get-Date -Format 'HH:mm:ss'), $owner)
            Start-Sleep -Seconds 30
        }
    }
    throw 'gpu.lock: timed out after 240 min'
}

function Release-Lock {
    $owner = Get-Content (Join-Path $lock 'owner.txt') -ErrorAction SilentlyContinue
    if ($owner -match 'WP21') {
        Remove-Item $lock -Recurse -Force
        Write-Host ("[{0}] gpu.lock released" -f (Get-Date -Format 'HH:mm:ss'))
    }
}

function Set-Env {
    foreach ($k in $baseEnv.Keys) { Set-Item "Env:$k" $baseEnv[$k] }
    foreach ($k in $overEnv.Keys) { Set-Item "Env:$k" $overEnv[$k] }
}

function Clear-Env {
    $keys = @($baseEnv.Keys) + @($overEnv.Keys)
    foreach ($k in ($keys | Select-Object -Unique)) { Remove-Item "Env:$k" -ErrorAction SilentlyContinue }
}

# the prompt list: eval_ref's prompt manifest order, optionally filtered by -Prompts
function Get-Prompts {
    $all = @()
    Get-Content (Join-Path $refDir 'prompt_manifest.txt') | ForEach-Object {
        if ($_ -and $_ -notmatch '^#') { $all += ($_ -split '\s+')[0] }
    }
    if ($Prompts) {
        $want = $Prompts.Split(',') | ForEach-Object { $_.Trim() }
        $all = @($all | Where-Object { $_ -in $want })
        if (-not $all) { throw "-Prompts matched nothing in the manifest" }
    }
    return $all
}

# ---------------------------------------------------------------- preflight + cache verify (any mode)
if (-not (Test-Path $model)) { throw "no model at $model" }
if (-not (Test-Path (Join-Path $refDir 'prompt_manifest.txt'))) { throw "no eval_ref cache at $refDir (see its README.md, or -Mode ref)" }
$bad = 0
foreach ($l in Get-Content (Join-Path $refDir 'MANIFEST.txt')) {
    if ($l -match '^([0-9a-f]{64})\s+(.+)$') {
        $p = Join-Path $refDir ($matches[2] -replace '/', '\')
        if (-not (Test-Path $p) -or (Get-FileHash $p -Algorithm SHA256).Hash.ToLower() -ne $matches[1]) {
            Write-Host "eval_ref MANIFEST MISMATCH: $($matches[2])"; $bad++
        }
    }
}
if ($bad) { throw "$bad eval_ref cache file(s) missing or modified - the reference is the gate's ground truth; fix or -Mode ref" }
Write-Host "eval_ref cache: all files match MANIFEST.txt"

# ---------------------------------------------------------------- tokenizer build (CPU; verify runs
# later - inside the lock hold for all/run, standalone for verify/ref - so no engine can be loaded
# while a model file is being mapped)
$tok = $null
if ($Mode -in @('all', 'verify', 'ref')) {
    $tok = Find-EvalTok
    if (-not $tok) {
        Write-Host 'eval_tok.exe not found - building ...'
        & (Join-Path $repo 'scripts\win\eval_build_tok.ps1')
        $tok = Find-EvalTok
        if (-not $tok) { throw 'eval_build_tok.ps1 finished but eval_tok.exe is still missing' }
    }
}

function Invoke-TokVerify {
    # the gate's tokenizer checks against the cache: ids -> text -> ids round-trip, ids == WP18's
    # tokenization, dec == the reference's rendering. Fails the gate if the text<->ids mapping is
    # not exactly the reference's.
    Assert-No-Engine 'tokenizer verify'
    New-Item -ItemType Directory -Force -Path $RunDir | Out-Null
    $vlog = Join-Path $RunDir 'tok-verify.txt'
    Write-Host 'tokenizer verify: round-trip + cache agreement ...'
    & $tok verify (Resolve-LlamaModel) $refDir 1> $vlog 2>&1
    $rc = $LASTEXITCODE
    Get-Content $vlog | Select-Object -Last 3 | ForEach-Object { Write-Host "  $_" }
    if ($rc -ne 0) { throw "eval_tok verify FAILED (rc=$rc) - the gate cannot trust text<->ids; see $vlog" }
    Write-Host 'tokenizer: PASS'
}

if ($Mode -eq 'verify') {
    Invoke-TokVerify
    Write-Host 'verify mode: done (no GPU used)'
    exit 0
}

# ---------------------------------------------------------------- -Mode ref: regenerate the cache
if ($Mode -eq 'ref') {
    $refllama = Join-Path $env:TEMP 'opencode\wp18\refllama-build'
    $rl = Get-ChildItem $refllama -Recurse -Filter wp18_refllama.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    if (-not $rl) {
        Write-Host 'wp18_refllama.exe not found - building it (scripts\win\wp18_build_refllama.ps1) ...'
        & (Join-Path $repo 'scripts\win\wp18_build_refllama.ps1')
        $rl = Get-ChildItem $refllama -Recurse -Filter wp18_refllama.exe -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
    }
    if (-not $rl) { throw 'wp18_refllama.exe still missing' }
    $tok = Find-EvalTok
    $llamaModel = Resolve-LlamaModel
    Assert-No-Engine 'reference regeneration (llama.cpp CPU inference - never concurrent with the engine)'
    $tmp = Join-Path $env:TEMP 'opencode\eval\refgen'
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
    New-Item -ItemType Directory -Force -Path "$tmp\prompts_src", "$tmp\ref_new" | Out-Null
    # the prompt texts are reconstructed from the cached ids (the originals lived in %TEMP% and are
    # gone); the round-trip verify just proved detok->enc is exact on every text prompt, so this
    # regeneration reproduces the same tokenization
    & $tok dec $llamaModel (Join-Path $refDir 'prompts') "$tmp\prompts_src"
    $man = Join-Path $tmp 'manifest.txt'
    Get-Prompts | ForEach-Object { "$_ $tmp\prompts_src\$_.bin" } | Set-Content $man -Encoding ascii
    Write-Host 'reference: tokenizing + greedy + .lgr (llama.cpp CPU, this takes a while) ...'
    & $rl tok $llamaModel "$tmp\prompts_src" "$tmp\ref_new" 1> "$tmp\tok.log" 2>&1
    if ($LASTEXITCODE -ne 0) { throw "wp18_refllama tok failed; see $tmp\tok.log" }
    & $rl run $llamaModel $man 64 "$tmp\ref_new" 6 1> "$tmp\run.log" 2>&1
    if ($LASTEXITCODE -ne 0) { throw "wp18_refllama run failed; see $tmp\run.log" }
    # fold the new artifacts into eval_ref (prompts bin+ids, ref lgr+greedy+text, cont)
    Get-Prompts | ForEach-Object {
        Copy-Item "$tmp\ref_new\$_.bin" "$refDir\prompts\$_" -Force
        Copy-Item "$tmp\ref_new\$_.ids" "$refDir\prompts\$_" -Force
        Copy-Item "$tmp\ref_new\$_.lgr" "$refDir\ref\$_" -Force
        Copy-Item "$tmp\ref_new\$_.greedy" "$refDir\ref\$_" -Force
        Copy-Item "$tmp\ref_new\$_.text" "$refDir\ref\$_" -Force
        Copy-Item "$tmp\ref_new\$_.greedy" "$refDir\cont\$_.txt" -Force
    }
    $lines = @('# eval_ref MANIFEST - sha256 of every cached file (regenerated by eval_gate.ps1 -Mode ref ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
    Get-ChildItem $refDir -Recurse -File | Where-Object { $_.Name -ne 'MANIFEST.txt' } | Sort-Object FullName | ForEach-Object {
        $rel = $_.FullName.Substring($refDir.Length + 1)
        $lines += ((Get-FileHash $_.FullName -Algorithm SHA256).Hash.ToLower() + '  ' + $rel.Replace('\', '/'))
    }
    Set-Content (Join-Path $refDir 'MANIFEST.txt') $lines -Encoding ascii
    Write-Host "reference cache regenerated + MANIFEST rewritten; logs in $tmp"
    exit 0
}

# ---------------------------------------------------------------- the GPU phase (one hold)
$gateManifest = Join-Path $RunDir 'manifest.txt'
$drvDir = Join-Path $RunDir 'drv'
$status = Join-Path $RunDir 'STATUS'
if ($Mode -in @('all', 'run')) {
    New-Item -ItemType Directory -Force -Path $RunDir, $drvDir | Out-Null
    Get-Prompts | ForEach-Object { "$_ $(Join-Path $refDir "prompts\$_.bin")" } | Set-Content $gateManifest -Encoding ascii
    $t0 = Get-Date
    Acquire-Lock "gate $Tag"
    try {
        Assert-No-Engine "gate $Tag"
        Invoke-TokVerify          # inside the hold: the tokenizer's model mapping cannot race another worker's engine load
        # the driver, built (if needed) against the CURRENT engine objects - inside the hold, so no
        # engine rebuild can race the link and the driver cannot be stale at run time
        if (-not (Test-Path $fnxrun)) { throw "no $fnxrun - build the engine first (build.bat 1 q35)" }
        Write-Host 'driver: checking/ building against the current engine objects ...'
        & (Join-Path $repo 'scripts\win\eval_build_drv.ps1')
        if (-not (Test-Path $drvExe)) { throw 'eval_build_drv.ps1 finished but eval_drv.exe is missing' }
        $drvHashBefore = Hash-Of $drvExe
        $serveHash = if (Test-Path $serve) { Hash-Of $serve } else { 'absent' }
        Set-Env
        $envstr = (($baseEnv.Keys + $overEnv.Keys | Select-Object -Unique | ForEach-Object { "$_=$((Get-Item "Env:$_").Value)" }) | Sort-Object) -join ' '
        Write-Host ("gate {0}: driver over {1} prompt(s), NGEN 64 ..." -f $Tag, (Get-Prompts).Count)
        & $drvExe $model $gateManifest $drvDir (Join-Path $refDir 'cont') 64 1> (Join-Path $drvDir 'stdout.txt') 2> (Join-Path $drvDir 'stderr.txt')
        $rc = $LASTEXITCODE
        Clear-Env
        $drvHashAfter = Hash-Of $drvExe
        $dur = ((Get-Date) - $t0).TotalSeconds
        @(
            "gate $Tag  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')  rc=$rc  dur=${dur}s"
            "model: $model"
            "driver: $drvExe  sha256(16)=$drvHashBefore -> $drvHashAfter"
            "drv manifest: $(if (Test-Path $drvManifest) { (Get-Content $drvManifest | Select-Object -First 1) } else { 'missing' })"
            "serve binary (for the record): $serve sha256(16)=$serveHash"
            "env: $envstr"
            "min-top1: $MinTop1"
        ) | Set-Content $status -Encoding ascii
        if ($rc -ne 0) { throw "the driver failed (rc=$rc); see $(Join-Path $drvDir 'stderr.txt')" }
        Write-Host ("gate {0}: driver done in {1:N0} s" -f $Tag, $dur)
    } finally {
        Clear-Env
        Release-Lock
    }
}

# ---------------------------------------------------------------- decode + analyze (CPU)
if ($Mode -in @('all', 'analyze')) {
    $tok = Find-EvalTok
    if (-not $tok) { throw 'eval_tok.exe missing - run -Mode verify first' }
    $llamaModel = Resolve-LlamaModel
    $tp = Join-Path $RunDir 'text-prompts'
    $te = Join-Path $RunDir 'text-eng'
    New-Item -ItemType Directory -Force -Path $tp, $te | Out-Null
    Write-Host 'decode: prompts + engine greedy ids -> text ...'
    & $tok dec $llamaModel (Join-Path $refDir 'prompts') $tp 1> (Join-Path $RunDir 'decode.log') 2>&1
    if ($LASTEXITCODE -ne 0) { throw "decode of the prompts failed; see $(Join-Path $RunDir 'decode.log')" }
    # only the driver's greedy dumps (the .lgr files sit beside them; dec picks .drv.greedy)
    $gdir = Join-Path $RunDir 'greedy-src'
    New-Item -ItemType Directory -Force -Path $gdir | Out-Null
    Get-ChildItem $drvDir -Filter '*.drv.greedy' | Copy-Item -Destination $gdir -Force
    & $tok dec $llamaModel $gdir $te 1>> (Join-Path $RunDir 'decode.log') 2>&1
    if ($LASTEXITCODE -ne 0) { throw "decode of the engine output failed; see $(Join-Path $RunDir 'decode.log')" }
    Write-Host 'analyze: top-1 / KL / first divergence / side-by-side ...'
    python (Join-Path $repo 'scripts\win\eval_analyze.py') --ref $refDir --eng $drvDir --text-prompts $tp --text-eng $te --out $RunDir --min-top1 $MinTop1 --tag $Tag
    $rc = $LASTEXITCODE
    $verdict = Get-Content (Join-Path $RunDir 'verdict.txt') -ErrorAction SilentlyContinue
    Add-Content $status ("verdict: {0}" -f $verdict)
    Write-Host ''
    Write-Host ("GATE {0}: {1}" -f $Tag, $verdict)
    Write-Host "artifacts: $RunDir"
    exit $rc
}

Write-Host "eval_gate: mode(s) done"