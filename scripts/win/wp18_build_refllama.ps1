# wp18_build_refllama.ps1 - WP18: build the llama.cpp CPU reference tool, out-of-source.
# third_party/llama.cpp stays read-only (CMake writes nothing into it; the build tree is WP18's
# own %TEMP% area). VS 2022 via vswhere [17,18) + the venv's cmake/ninja, as STATE.md section 4.
# git's dubious-ownership note (WP17) is contained per-invocation via GIT_CONFIG_* env.
# No GPU, no engine load: safe to run any time (RAM-light, -j 6).
$ErrorActionPreference = 'Stop'
$src = 'C:\git\ai\Scream-1070\scripts\win\wp18_refllama'
$build = Join-Path $env:TEMP 'opencode\wp18\refllama-build'
$work = Join-Path $env:TEMP 'opencode\wp18'
New-Item -ItemType Directory -Force -Path $build, $work | Out-Null
$env:PATH = 'C:\git\PolyStrata\.venv\Scripts;' + $env:PATH
$env:GIT_CONFIG_COUNT = '1'; $env:GIT_CONFIG_KEY_0 = 'safe.directory'; $env:GIT_CONFIG_VALUE_0 = '*'

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -version '[17.0,18.0)' -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vs) { throw 'no VS 2022 with the C++ toolset (vswhere)' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) { throw "vcvars64 not found at $vcvars" }

$log = Join-Path $work 'build_refllama.log'
$bat = Join-Path $work 'build_refllama.bat'
@"
@echo off
call "$vcvars" >nul 2>&1 || exit /b 1
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 2
cmake --build "$build" -j 6 --target wp18_refllama || exit /b 3
"@ | Set-Content -Path $bat -Encoding ascii

cmd /c "`"$bat`" > `"$log`" 2>&1"
$rc = $LASTEXITCODE
if ($rc -ne 0) { Get-Content $log -Tail 40; throw "build failed (rc=$rc); log: $log" }
$exe = Get-ChildItem $build -Recurse -Filter wp18_refllama.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $exe) { Get-Content $log -Tail 40; throw 'wp18_refllama.exe not found in the build tree' }
Write-Host "built: $($exe.FullName) ($([math]::Round($exe.Length/1MB,1)) MiB, $($exe.LastWriteTime))"
Write-Host "log: $log"