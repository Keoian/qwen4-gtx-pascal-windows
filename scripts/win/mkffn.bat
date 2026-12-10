@echo off
rem mkffn.bat: build probe_ffn.cu (standalone micro-benchmark of the decode-window MoE FFN kernels) with nvcc, so a kernel
rem change can be A/B'd in seconds instead of a 20-minute engine build. Mirrors mkstarve.bat: cd to this dir, build, then put
rem the exe + log under C:\Users\Faile\AppData\Local\Temp\opencode\ccProbe\.
rem
rem WP5 (2026-12-09): the probe gained a --sweep mode (the decode operating point T=1, n=8 for the gu/down types, one
rem machine-greppable SWEEP line per (G, kernel, T) plus an OCC line with the kernel's regs/occupancy). FNX_ROW_G
rem (lanes a row) is compile-time (p100_moe_rows.cuh:13-16), so this bat builds the probe once per G in {1,2,4,8}
rem (probe_ffn_g<N>.exe), runs the baseline (full T x n table, default G=2 build) and --sweep for every G, and appends
rem it all - with each nvcc/ptxas build log and a compact ptxas extraction - to probe_ffn.log. Also fixed: -lcuda is
rem now passed (the probe's --selflock mode calls the driver API cuInit/cuStreamWriteValue32; without it the link fails).
rem
rem WP14 (2026-12-09): the probe's default workload is now the engine's shape (job.n = T; WP8: the old job.n = 0
rem default measured a load-only workload the engine never runs). This bat now also runs the baseline once with
rem --n0 (the legacy weights-only shape, explicitly labelled, for continuity with the pre-WP14 numbers), pins
rem FNX_ROWS_GU_G=0 (WP10's knob, default off) for determinism, and gained a "buildonly" arg (CPU-only builds,
rem no runs - build without the GPU lock, then "nobuild" under it).
rem
rem Requires: a CUDA 12.x toolkit (CUDA env var, else C:\git\PolyStrata-data\cuda-12.9.1) and VS 2022 with "Desktop development
rem with C++" (vcvars64 gives cl; nvcc's host compiler needs real cl, not clang-cl). sm_61 only.
rem
rem Run with no engine loaded (Get-Process strata-split-1 empty) and the GPU idle. Orchestrator rule: the runs inside need
rem the GPU lock (C:\git\ai\orchestration\gpu.lock) - the builds do not.
setlocal enabledelayedexpansion

set HERE=%~dp0
pushd "%HERE%" || exit /b 1

rem engine sources (p100_*.cuh) and the ggml headers (ggml-common.h) - the only two include roots this probe needs
set "ENGH=%HERE%..\..\engine\src"
set "GGML=%HERE%..\..\third_party\llama.cpp\ggml\src"

rem CUDA toolkit
if "%CUDA%"=="" set CUDA=C:\git\PolyStrata-data\cuda-12.9.1
if not exist "%CUDA%\bin\nvcc.exe" goto nocuda
set "PATH=%CUDA%\bin;%PATH%"
goto cuda_ok
:nocuda
echo mkffn.bat: no nvcc at %CUDA%\bin\nvcc.exe - set CUDA to a CUDA 12.x toolkit root and retry >&2
popd & exit /b 1
:cuda_ok

rem MSVC: vswhere finds the install, vcvars64 puts cl, link and the Windows SDK on PATH
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto novc
set "VSTMP=%TEMP%\mkffn_vswhere.txt"
set VSINSTALL=
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%VSTMP%" 2>nul
set /p VSINSTALL=<"%VSTMP%"
if not defined VSINSTALL (
  "%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%VSTMP%" 2>nul
  set /p VSINSTALL=<"%VSTMP%"
)
if not defined VSINSTALL goto novc
if not exist "!VSINSTALL!\VC\Auxiliary\Build\vcvars64.bat" goto novc
call "!VSINSTALL!\VC\Auxiliary\Build\vcvars64.bat" >nul || goto novc
where cl >nul 2>&1 || goto novc
echo mkffn.bat: MSVC at !VSINSTALL!
del "%VSTMP%" 2>nul
goto vc_ok
:novc
echo mkffn.bat: no Visual Studio with the C++ toolset (install VS 2019/2022 + "Desktop development with C++") >&2
popd & exit /b 1
:vc_ok

rem output dir (exe + log)
set "CC=C:\Users\Faile\AppData\Local\Temp\opencode\ccProbe"
if not exist "%CC%" mkdir "%CC%"
set "LOG=%CC%\probe_ffn.log"
set "EXE=%CC%\probe_ffn.exe"

rem deterministic probe environment: the engine's own knobs rows_launch reads; the probe must measure the
rem default path whatever the shell has set (rows_bt's defaults are 256/256, the rest off)
set "FNX_ROWS_BT=256"
set "FNX_ROWS_BT2=256"
set "FNX_ROWS_G1=0"
set "FNX_ROWS_LDCG=0"
set "FNX_ROWS_W=0"
set "FNX_ROWS_GU_G=0"

rem build once per FNX_ROW_G in {1,2,4,8} (compile-time, so the lanes-a-row sweep is a rebuild sweep);
rem --ptxas-options=-v records each kernel's registers/spills into that build's log.
rem "mkffn.bat nobuild" skips the nvcc invocations and re-runs everything else against the existing
rem probe_ffn_g*.exe + their %TEMP% build logs (the fast A/B path after the first full build).
> "%LOG%" (
  echo === mkffn: nvcc builds ^(sm_61^), one per FNX_ROW_G ===
)
for %%G in (1 2 4 8) do (
  set "BLDLOG=%TEMP%\mkffn_probe_ffn_g%%G.log"
  if /i "%~1"=="nobuild" (
    if not exist "%CC%\probe_ffn_g%%G.exe" (
      echo mkffn.bat: nobuild but probe_ffn_g%%G.exe is missing - run the full build first >&2
      popd & exit /b 1
    )
  ) else (
    if exist "%CC%\probe_ffn_g%%G.exe" del "%CC%\probe_ffn_g%%G.exe"
    "%CUDA%\bin\nvcc.exe" -arch=sm_61 -O3 -std=c++17 -Wno-deprecated-gpu-targets --ptxas-options=-v -DFNX_DIAG -DFNX_ROW_G=%%G ^
      -I"%ENGH%" -I"%GGML%" ^
      probe_ffn.cu -lcuda -o "%CC%\probe_ffn_g%%G.exe" > "!BLDLOG!" 2>&1
    if not exist "%CC%\probe_ffn_g%%G.exe" (
      echo mkffn.bat: build failed for FNX_ROW_G=%%G ^(no exe produced; see !BLDLOG!^) >&2
      >> "%LOG%" (
        echo --- nvcc build log, FNX_ROW_G=%%G: FAILED ---
        type "!BLDLOG!"
      )
      popd & exit /b 1
    )
  )
  >> "%LOG%" (
    echo.
    echo --- nvcc build log, FNX_ROW_G=%%G ---
    type "!BLDLOG!"
  )
)

rem "mkffn.bat buildonly" stops after the four nvcc builds (CPU-only: no GPU lock needed for the builds
rem themselves; run "mkffn.bat nobuild" under the lock for the runs)
if /i "%~1"=="buildonly" (
  echo mkffn.bat: buildonly done. exes: probe_ffn_g1/g2/g4/g8.exe in %CC%
  popd
  exit /b 0
)

rem the CUDA runtime's DLL beside the exe so it runs without %CUDA%\bin on PATH
if exist "%CUDA%\bin\cudart64_12.dll" copy /y "%CUDA%\bin\cudart64_12.dll" "%CC%" >nul

rem the baseline exe keeps its historical name: the header default (FNX_ROW_G=2) is the same code as the
rem explicit -DFNX_ROW_G=2 build, so g2 stands in for probe_ffn.exe
copy /y "%CC%\probe_ffn_g2.exe" "%EXE%" >nul
rem compact ptxas report: k_moe_rows<TY,1,256,G> (TY 18/21/23 = gu, down IQ3_S, down IQ4_XS - the launch the
rem sweep measures) regs + spills out of each build log; the full logs above carry everything else
>> "%LOG%" (
  echo.
  echo === ptxas: k_moe_rows TT=1 BT=256, per FNX_ROW_G build ===
)
powershell -NoProfile -Command "foreach ($g in 1,2,4,8) { $f = Join-Path $env:TEMP ('mkffn_probe_ffn_g' + $g + '.log'); Write-Output ('--- FNX_ROW_G=' + $g + ' ---'); if (Test-Path $f) { $lines = Get-Content $f; $pat = 'Compiling entry function.*k_moe_rowsILi(18|21|23)ELi1ELi256ELi' + $g + 'E'; for ($i = 0; $i -lt $lines.Count; $i++) { if ($lines[$i] -match $pat) { $ty = $Matches[1]; for ($j = $i + 1; $j -lt [Math]::Min($i + 6, $lines.Count); $j++) { if ($lines[$j] -match 'stack frame|Used \d+ registers') { Write-Output ('  TY=' + $ty + ': ' + $lines[$j].Trim()) } } } } } else { Write-Output '  (no build log)' } }" >> "%LOG%" 2>&1

rem run with no engine loaded; its stdout (tables + verdict + --diag, then the sweeps) appends to the log
>> "%LOG%" (
  echo.
  echo === run: baseline, default config ^(FNX_ROW_G=2, full T x n table, WP14 engine shape job.n=T^) ===
)
"%EXE%" >> "%LOG%"
>> "%LOG%" (
  echo.
  echo === run: baseline, LEGACY weights-only shape ^(job.n=0, --n0; the pre-WP14 workload - continuity only, the engine never runs it^) ===
)
"%EXE%" --n0 >> "%LOG%"
for %%G in (1 2 4 8) do (
  >> "%LOG%" (
    echo.
    echo --- run: --sweep, FNX_ROW_G=%%G ---
  )
  "%CC%\probe_ffn_g%%G.exe" --sweep >> "%LOG%"
)

rem NB: never put "->" in an echo here - cmd reads the ">" as a redirect (this clobbered the exe and the
rem log at the end of the 17:06 run; the committed original bat carried the same latent bug).
echo mkffn.bat: done. exe: %EXE%  variants: probe_ffn_g1/g4/g8.exe in %CC%
echo mkffn.bat: log: %LOG%
popd
exit /b 0