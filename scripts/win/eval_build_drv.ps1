# eval_build_drv.ps1 - WP21: build the eval gate's engine-side driver against the build tree's
# own split_fnx_run objects (minus tools\fnx_run.cpp.obj, whose main scripts\win\wp18_drv\
# wp18_drv.cpp replaces - WP18's proven setup: its driver's logits were byte-identical to
# split_fnx_run's, logs\wp18-run\validate\STATUS). The driver loops the whole prompt manifest in
# ONE process (one model load), writing per prompt a teacher-forced top-64 .lgr and a free greedy
# run - exactly what the gate measures.
#
# Differences from wp18_build_drv.ps1 (WP18, done):
#   - the object list is PARSED from build\build.ninja's split_fnx_run.exe link line (continuation
#     lines joined), so an engine build that adds/removes a source file cannot silently leave the
#     driver linked against a stale object set;
#   - staleness: if eval_drv.exe + its manifest exist and every object hash + the source hash
#     still match, nothing is rebuilt (exit 0, "up to date"); a rebuild by another worker of any
#     engine object therefore forces a relink on the next gate run;
#   - outputs land in %TEMP%\opencode\eval (WP21's area), not WP18's.
#
# The nvcc flags and the link line's libs are copied from build\build.ninja's split_fnx_run rules
# (DEFINES/FLAGS/INCLUDES + CXX_EXECUTABLE_LINKER), toolchain as STATE.md section 4: CUDA 12.9.1 +
# VS 2022 (vswhere [17,18)) via vcvars64. No GPU needed; ~1-2 min when it builds.
param([switch]$Force)
$ErrorActionPreference = 'Stop'
$repo = 'C:\git\ai\Scream-1070'
$build = Join-Path $repo 'build'
$out = Join-Path $env:TEMP 'opencode\eval'
New-Item -ItemType Directory -Force -Path $out | Out-Null
$cuda = 'C:\git\PolyStrata-data\cuda-12.9.1'
$nvcc = Join-Path $cuda 'bin\nvcc.exe'
if (-not (Test-Path $nvcc)) { throw "no nvcc at $nvcc" }

$src = Join-Path $repo 'scripts\win\wp18_drv\wp18_drv.cpp'
$obj = Join-Path $out 'eval_drv.obj'
$exe = Join-Path $out 'eval_drv.exe'
$log = Join-Path $out 'build_drv.log'
$manifest = Join-Path $out 'drv_build_manifest.txt'

# ---- the object list from build.ninja ------------------------------------------------------
$ninja = Join-Path $build 'build.ninja'
if (-not (Test-Path $ninja)) { throw "no $ninja (build the engine first: build.bat 1 q35)" }
# join ninja line continuations (a trailing $ merges the next physical line), then find the link line
$logical = New-Object System.Collections.Generic.List[string]
$buf = $null
foreach ($cur in [System.IO.File]::ReadAllLines($ninja)) {
    if ($null -eq $buf) { $buf = $cur } else { $buf = $buf + $cur.TrimStart() }
    if ($buf.EndsWith('$')) { $buf = $buf.Substring(0, $buf.Length - 1) }
    else { $logical.Add($buf); $buf = $null }
}
$line = $logical | Where-Object { $_ -like 'build split\split_fnx_run.exe:*' } | Select-Object -First 1
if ($null -eq $line) { throw 'build.ninja has no split\split_fnx_run.exe link line' }
# take the fields after the linker rule, keep the .obj entries, drop tools\fnx_run.cpp.obj (its
# main is replaced) and stop at a '|' (implicit deps / libs come after it in CMake's ninja output)
$fields = $line -split '\s+'
$objects = @()
foreach ($f in $fields[3..($fields.Length - 1)]) {
    if ($f -eq '|') { break }
    if ($f -like '*.obj' -and $f -notlike '*fnx_run.cpp.obj') { $objects += $f }
}
if ($objects.Count -lt 10) { throw "parsed only $($objects.Count) objects from the link line - inspect build.ninja" }
Write-Host ("link line: {0} objects (fnx_run.cpp.obj excluded)" -f $objects.Count)
foreach ($o in $objects) {
    if (-not (Test-Path (Join-Path $build $o))) { throw "missing engine object: $build\$o (rebuild the engine?)" }
}

# ---- staleness ------------------------------------------------------------------------------
function Hash16([string]$path) { (Get-FileHash $path -Algorithm SHA256).Hash }
if ((Test-Path $exe) -and (Test-Path $manifest) -and -not $Force) {
    $want = @{}
    foreach ($l in Get-Content $manifest) {
        if ($l -match '^([0-9A-Fa-f]{64})\s+(.+)$') { $want[$matches[2]] = $matches[1] }
    }
    $stale = @()
    if (-not $want.ContainsKey('scripts\win\wp18_drv\wp18_drv.cpp') -or $want['scripts\win\wp18_drv\wp18_drv.cpp'] -ne (Hash16 $src)) { $stale += 'source' }
    foreach ($o in $objects) {
        $key = $o -replace '^split\\CMakeFiles\\split_fnx_run\.dir\\', ''
        if (-not $want.ContainsKey($key) -or $want[$key] -ne (Hash16 (Join-Path $build $o))) { $stale += $key }
    }
    if ($stale.Count -eq 0) {
        Write-Host "up to date: $exe (all $($objects.Count) object hashes + the source match the manifest); -Force to rebuild"
        exit 0
    }
    Write-Host ("stale ({0}): {1}" -f $stale.Count, (($stale | Select-Object -First 6) -join ', '))
}

# ---- build ------------------------------------------------------------------------------------
$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
$vs = & $vswhere -version '[17.0,18.0)' -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1
if (-not $vs) { throw 'no VS 2022 with the C++ toolset (vswhere)' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
if (-not (Test-Path $vcvars)) { throw "vcvars64 not found at $vcvars" }

# the compile line: build.ninja's CUDA_COMPILER rule for split_fnx_run's fnx_run.cpp, verbatim
# (as wp18_build_drv.ps1 had them; if a future engine build changes the toolchain flags here, the
# compile fails loudly and this script gets the new line)
$defines = '-DFNX_27B=0 -DFNX_ARCH=61 -DFNX_DIR=\"C:/git/ai/Scream-1070/engine\" -DFNX_HOSTRING=1 -DFNX_NCARD=1 -DFNX_Q35=1'
$flags = '-D_WINDOWS -Xcompiler=" /EHsc" -Xcompiler="-O2 -Ob2" -DNDEBUG -std=c++17 "--generate-code=arch=compute_61,code=[sm_61]" -Xcompiler=-MD --use_fast_math --expt-relaxed-constexpr -Wno-deprecated-gpu-targets -include C:/git/ai/Scream-1070/engine/p100_compat.h'
$includes = '-I' + $repo + '\engine\src -I' + $repo + '\engine\tools -I' + $repo + '\third_party\llama.cpp\ggml\src\ggml-cuda -I' + $repo + '\third_party\llama.cpp\ggml\src -I' + $repo + '\third_party\llama.cpp\ggml\include -isystem ' + $cuda + '\include'
$objs_arg = ($objects | ForEach-Object { '"' + (Join-Path $build $_) + '"' }) -join ' '
$libs = 'cublas.lib cuda.lib cublasLt.lib cudadevrt.lib cudart.lib kernel32.lib user32.lib gdi32.lib winspool.lib shell32.lib ole32.lib oleaut32.lib uuid.lib comdlg32.lib advapi32.lib'

$bat = Join-Path $out 'build_drv.bat'
@"
@echo off
call "$vcvars" >nul 2>&1 || exit /b 1
set "PATH=$cuda\bin;%PATH%"
cd /d "$build"
echo === compiling wp18_drv.cpp ===
"$nvcc" $defines $flags $includes -c "$src" -o "$obj" || exit /b 2
echo === linking eval_drv.exe ===
link.exe /machine:x64 /INCREMENTAL:NO /subsystem:console $objs_arg "$obj" /LIBPATH:$cuda\lib\x64 $libs /OUT:"$exe" || exit /b 3
"@ | Set-Content -Path $bat -Encoding ascii

cmd /c "`"$bat`" > `"$log`" 2>&1"
if ($LASTEXITCODE -ne 0) { Get-Content $log -Tail 40; throw "build failed (rc=$LASTEXITCODE); log: $log" }

# the runtime DLLs beside the exe (the same ones build\split carries, as build.bat does)
foreach ($d in 'cudart64_12.dll', 'cublas64_12.dll', 'cublasLt64_12.dll') {
    $s = Join-Path $build "split\$d"
    if (-not (Test-Path $s)) { $s = Join-Path $cuda "bin\$d" }
    Copy-Item $s $out -Force
}

# pin the record: what this exe was built from (object hashes + the exe's + the source's)
$lines = @('eval_drv build ' + (Get-Date -Format 'yyyy-MM-dd HH:mm:ss'))
foreach ($o in $objects) {
    $p = Join-Path $build $o
    $key = $o -replace '^split\\CMakeFiles\\split_fnx_run\.dir\\', ''
    $lines += ((Get-FileHash $p -Algorithm SHA256).Hash + '  ' + $key)
}
$lines += ((Get-FileHash $exe -Algorithm SHA256).Hash + '  eval_drv.exe')
$lines += ((Get-FileHash $src -Algorithm SHA256).Hash + '  scripts\win\wp18_drv\wp18_drv.cpp')
Set-Content -Path $manifest -Value $lines -Encoding ascii
Write-Host "built: $exe"
Write-Host "manifest: $manifest"