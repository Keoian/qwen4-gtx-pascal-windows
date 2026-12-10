# wp18_render.ps1 - WP18: render every config driver's greedy ids to text (one model load for all).
# Collects logs\wp18-run\cfg-*\<name>.drv.greedy into a render dir as <cfg>__<name>.greedy and runs
# wp18_refllama detok over it -> <cfg>__<name>.text. The model argument is the CONVERTED gguf (the
# original's pre-tokenizer name the pinned llama.cpp does not know; detok only reads the vocabulary,
# but the load must succeed first). WP24: the converted file's durable home is beside the original
# model; EVAL_TOK_MODEL overrides. If it is gone, re-run wp18_gguf_split.py to that path.
$ErrorActionPreference = 'Stop'
$run = 'C:\git\ai\orchestration\logs\wp18-run'
$rd = Join-Path $env:TEMP 'opencode\wp18\render'
$gguf = if ($env:EVAL_TOK_MODEL) { $env:EVAL_TOK_MODEL } else { 'C:\git\PolyStrata-data\models\qwen4-35B-A3B-UD-Q2_K_XL-split-llamacpp\Qwen4-35B-A3B-UD-Q2_K_XL-wp18split.gguf' }
$tool = Join-Path $env:TEMP 'opencode\wp18\refllama-build\wp18_refllama.exe'
if (-not (Test-Path $gguf)) { throw "the converted GGUF is gone ($gguf) - re-run wp18_gguf_split.py" }
if (-not (Test-Path $tool)) { throw "wp18_refllama.exe is gone - re-run wp18_build_refllama.ps1" }
New-Item -ItemType Directory -Force -Path $rd | Out-Null
Get-ChildItem $rd -Filter *.greedy -ErrorAction SilentlyContinue | Remove-Item -Force
Get-ChildItem $rd -Filter *.text -ErrorAction SilentlyContinue | Remove-Item -Force
$n = 0
Get-ChildItem (Join-Path $run 'cfg-*') -Directory -ErrorAction SilentlyContinue | ForEach-Object {
    $cfg = $_.Name.Substring(4)
    Get-ChildItem $_.FullName -Filter *.drv.greedy -ErrorAction SilentlyContinue | ForEach-Object {
        $name = $_.Name.Substring(0, $_.Name.Length - 11)   # strip ".drv.greedy" (11 chars)
        Copy-Item $_.FullName (Join-Path $rd "$cfg`__$name.greedy") -Force
        $n++
    }
}
Write-Host "render: $n greedy files collected"
& $tool detok $gguf $rd $rd 2> (Join-Path $rd 'stderr.txt') | Select-Object -Last 3
Write-Host "render: text files in $rd"