# wp20_build_refdump.ps1 - WP20: build the reference dump tool, out-of-source (the pinned llama.cpp
# stays read-only; CMake writes nothing into it). Same recipe as wp18_build_refllama.ps1.
# The BUILD needs free RAM (~3-5 GB at -j 6): check it first - never build while an engine is loaded.
# No GPU needed; the RUN needs the box quiet (the reference's model load is RAM-heavy) but no gpu.lock.
param(
    [int]$Jobs = 6
)
$ErrorActionPreference = 'Stop'
$src = 'C:\git\ai\Scream-1070\scripts\win\wp20_refdump'
$build = Join-Path $env:TEMP 'opencode\wp20\refdump-build'
$work = Join-Path $env:TEMP 'opencode\wp20'
New-Item -ItemType Directory -Force -Path $build, $work | Out-Null
$freeMB = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1024)
Write-Host ("free RAM: {0} MiB" -f $freeMB)
if ($freeMB -lt 6000) { throw "free RAM $freeMB MiB < 6000 - wait for the engine to unload" }
$env:PATH = 'C:\git\PolyStrata\.venv\Scripts;' + $env:PATH
$env:GIT_CONFIG_COUNT = '1'; $env:GIT_CONFIG_KEY_0 = 'safe.directory'; $env:GIT_CONFIG_VALUE_0 = '*'

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -version '[17.0,18.0)' -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vs) { throw 'no VS 2022 with the C++ toolset (vswhere)' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) { throw "vcvars64 not found at $vcvars" }

$log = Join-Path $work 'build_refdump.log'
$bat = Join-Path $work 'build_refdump.bat'
@"
@echo off
call "$vcvars" >nul 2>&1 || exit /b 1
cmake -S "$src" -B "$build" -G Ninja -DCMAKE_BUILD_TYPE=Release || exit /b 2
cmake --build "$build" -j $Jobs --target wp20_refdump || exit /b 3
"@ | Set-Content -Path $bat -Encoding ascii

cmd /c "`"$bat`" > `"$log`" 2>&1"
$rc = $LASTEXITCODE
if ($rc -ne 0) { Get-Content $log -Tail 40; throw "build failed (rc=$rc); log: $log" }
$exe = Get-ChildItem $build -Recurse -Filter wp20_refdump.exe -ErrorAction SilentlyContinue | Select-Object -First 1
if (-not $exe) { throw 'wp20_refdump.exe not found in the build tree' }
Write-Host "built: $($exe.FullName) ($([math]::Round($exe.Length/1MB,1)) MiB, $($exe.LastWriteTime))"
Write-Host "log: $log"