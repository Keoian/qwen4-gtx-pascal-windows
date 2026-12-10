# eval_build_tok.ps1 - WP21: build the tokenizer tool (scripts\win\eval_tok), out-of-source.
# third_party/llama.cpp stays read-only (CMake writes nothing into it; the build tree is WP21's
# own %TEMP% area). VS 2022 via vswhere [17,18) + the venv's cmake/ninja, as STATE.md section 4.
# CPU-only (GGML_CUDA off): no GPU lock needed, safe to run any time. ~3-6 min for the llama.cpp
# core, then seconds. Skips the build when the exe is newer than the source (force with -Force).
param([switch]$Force)
$ErrorActionPreference = 'Stop'
$repo = 'C:\git\ai\Scream-1070'
$src = Join-Path $repo 'scripts\win\eval_tok'
$build = Join-Path $env:TEMP 'opencode\eval\tok-build'
$work = Join-Path $env:TEMP 'opencode\eval'
New-Item -ItemType Directory -Force -Path $build, $work | Out-Null
$env:PATH = 'C:\git\PolyStrata\.venv\Scripts;' + $env:PATH
$env:GIT_CONFIG_COUNT = '1'; $env:GIT_CONFIG_KEY_0 = 'safe.directory'; $env:GIT_CONFIG_VALUE_0 = '*'

$exe = Get-ChildItem $build -Recurse -Filter eval_tok.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if ($exe -and -not $Force) {
    $newest = Get-ChildItem $src -File | Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if ($exe.LastWriteTime -ge $newest.LastWriteTime) {
        Write-Host "up to date: $($exe.FullName) ($($exe.LastWriteTime)); -Force to rebuild"
        Write-Host $exe.FullName
        exit 0
    }
}

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -version '[17.0,18.0)' -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vs) { throw 'no VS 2022 with the C++ toolset (vswhere)' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) { throw "vcvars64 not found at $vcvars" }

$log = Join-Path $work 'build_tok.log'
$bat = Join-Path $work 'build_tok.bat'
@"
@echo off
call "$vcvars" >nul 2>&1 || exit /b 1
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 2
cmake --build "$build" -j 6 --target eval_tok || exit /b 3
"@ | Set-Content -Path $bat -Encoding ascii

cmd /c "`"$bat`" > `"$log`" 2>&1"
$rc = $LASTEXITCODE
if ($rc -ne 0) { Get-Content $log -Tail 40; throw "build failed (rc=$rc); log: $log" }
$exe = Get-ChildItem $build -Recurse -Filter eval_tok.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $exe) { Get-Content $log -Tail 40; throw 'eval_tok.exe not found in the build tree' }
Write-Host "built: $($exe.FullName) ($([math]::Round($exe.Length/1MB,1)) MiB, $($exe.LastWriteTime))"
Write-Host "log: $log"
Write-Host $exe.FullName