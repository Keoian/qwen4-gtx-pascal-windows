# wp20_build_dumpdrv.ps1 - WP20: build wp20_dump_drv against the build tree's split_fnx_run objects
# (minus fnx_run.cpp.obj, whose main the driver replaces) - the same recipe as wp18_build_drv.ps1, so
# the dump driver's engine is the build tree's engine by construction. Nothing is written into the
# repo or the shared build tree: obj/exe land in %TEMP%\opencode\wp20; the object list + hashes are
# recorded (a later rebuild by another worker cannot silently change what this exe is).
# Toolchain as STATE.md section 4: CUDA 12.9.1 + VS 2022 (vswhere [17,18)) via vcvars64.
# RULES: an engine build - run it under gpu.lock.
param(
    [switch]$SkipLockCheck
)
$ErrorActionPreference = 'Stop'
$repo = 'C:\git\ai\Scream-1070'
$build = Join-Path $repo 'build'
$out = Join-Path $env:TEMP 'opencode\wp20'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$cuda = 'C:\git\PolyStrata-data\cuda-12.9.1'
$nvcc = Join-Path $cuda 'bin\nvcc.exe'
if (-not (Test-Path $nvcc)) { throw "no nvcc at $nvcc" }

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -version '[17.0,18.0)' -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vs) { throw 'no VS 2022 with the C++ toolset (vswhere)' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) { throw "vcvars64 not found at $vcvars" }

$objects = @(
    'split\CMakeFiles\split_fnx_run.dir\src\gguf.cpp.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\model.cpp.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\store.cpp.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\elastic.cpp.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\moe_mma.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\p100_moe.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\engine.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\engine_common.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\prefill.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\session.cpp.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\batch.cpp.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\cpu_experts.cpp.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\win_compat.cpp.obj',
    'split\CMakeFiles\split_fnx_run.dir\src\dflash2.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\kernels_p0.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\kernels_p1.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\kernels_p2.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\kernels_p3.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\kernels_p4.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\kernels_p5.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\kernels_p6.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\kernels_p7.cu.obj',
    'split\CMakeFiles\split_fnx_run.dir\kernels_p8.cu.obj'
)
foreach ($o in $objects) {
    if (-not (Test-Path (Join-Path $build $o))) { throw "missing engine object: $build\$o (build with TESTS=1 first?)" }
}

$src = Join-Path $repo 'scripts\win\wp20_dump_drv\wp20_dump_drv.cpp'
$obj = Join-Path $out 'wp20_dump_drv.obj'
$exe = Join-Path $out 'wp20_dump_drv.exe'
$log = Join-Path $out 'build_dumpdrv.log'

# the compile line: build.ninja's CUDA_COMPILER rule for split_fnx_run's fnx_run.cpp, verbatim (wp18's)
$defines = '-DFNX_27B=0 -DFNX_ARCH=61 -DFNX_DIR=\"C:/git/ai/Scream-1070/engine\" -DFNX_HOSTRING=1 -DFNX_NCARD=1 -DFNX_Q35=1'
$flags = '-D_WINDOWS -Xcompiler=" /EHsc" -Xcompiler="-O2 -Ob2" -DNDEBUG -std=c++17 "--generate-code=arch=compute_61,code=[sm_61]" -Xcompiler=-MD --use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets -include C:/git/ai/Scream-1070/engine/p100_compat.h'
$includes = '-I' + $repo + '\engine\src -I' + $repo + '\engine\tools -I' + $repo + '\third_party\llama.cpp\ggml\src\ggml-cuda -I' + $repo + '\third_party\llama.cpp\ggml\src -I' + $repo + '\third_party\llama.cpp\ggml\include -isystem ' + $cuda + '\include'
$objs_arg = ($objects | ForEach-Object { '"' + (Join-Path $build $_) + '"' }) -join ' '
$libs = 'cublas.lib cuda.lib cublasLt.lib cudadevrt.lib cudart.lib kernel32.lib user32.lib gdi32.lib winspool.lib shell32.lib ole32.lib oleaut32.lib uuid.lib comdlg32.lib advapi32.lib'

$bat = Join-Path $out 'build_dumpdrv.bat'
@"
@echo off
call "$vcvars" >nul 2>&1 || exit /b 1
set "PATH=$cuda\bin;%PATH%"
cd /d "$build"
echo === compiling wp20_dump_drv.cpp ===
"$nvcc" $defines $flags $includes -c "$src" -o "$obj" || exit /b 2
echo === linking wp20_dump_drv.exe ===
link.exe /machine:x64 /INCREMENTAL:NO /subsystem:console $objs_arg "$obj" /LIBPATH:$cuda\lib\x64 $libs /OUT:"$exe" || exit /b 3
"@ | Set-Content -Path $bat -Encoding ascii

cmd /c "`"$bat`" > `"$log`" 2>&1"
if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 40; throw "build failed (rc=$LASTEXITCODE); log: $log" }

foreach ($d in 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll') {
    $s = Join-Path $build "split\$d"
    if (-not (Test-Path $s)) { $s = Join-Path $cuda "bin\$d" }
    Copy-Item $s $out -Force
}

$manifest = Join-Path $out 'dumpdrv_build_manifest.txt'
$lines = @('wp20_dump_drv build ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
foreach ($o in $objects) {
    $p = Join-Path $build $o
    $lines += ((Get-FileHash $p -Algorithm SHA256).Hash + '  ' + $o)
}
$lines += ((Get-FileHash $exe -Algorithm SHA256).Hash + '  wp20_dump_drv.exe')
$lines += ((Get-FileHash $src -Algorithm SHA256).Hash + '  scripts\win\wp20_dump_drv\wp20_dump_drv.cpp')
Set-Content -Path $manifest -Value $lines -Encoding ascii
Write-Host "built: $exe"
Write-Host "manifest: $manifest"