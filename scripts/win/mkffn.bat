@echo off
rem mkffn.bat: build probe_ffn.cu (standalone micro-benchmark of the decode-window MoE FFN kernels) with nvcc, so a kernel
rem change can be A/B'd in seconds instead of a 20-minute engine build. Mirrors mkstarve.bat: cd to this dir, build, then put
rem the exe + log under C:\Users\Faile\AppData\Local\Temp\opencode\ccProbe\.
rem
rem Requires: a CUDA 12.x toolkit (CUDA env var, else C:\git\PolyStrata-data\cuda-12.9.1) and VS 2022 with "Desktop development
rem with C++" (vcvars64 gives cl; nvcc's host compiler needs real cl, not clang-cl). sm_61 only.
rem
rem Run with no engine loaded (Get-Process strata-split-1 empty) and the GPU idle.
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
set "BLDLOG=%TEMP%\mkffn_probe_ffn_build.log"

rem build (nvcc, sm_61; --ptxas-options=-v records each kernel's registers/shared into the log)
"%CUDA%\bin\nvcc.exe" -arch=sm_61 -O3 -std=c++17 -Wno-deprecated-gpu-targets --ptxas-options=-v -DFNX_DIAG ^
  -I"%ENGH%" -I"%GGML%" ^
  probe_ffn.cu -o "%EXE%" > "%BLDLOG%" 2>&1
if not exist "%EXE%" (
  echo mkffn.bat: build failed (no exe produced; see %LOG%)
  copy /y "%BLDLOG%" "%LOG%" >nul
  echo === build failed === >> "%LOG%"
  type "%BLDLOG%" >> "%LOG%"
  popd & exit /b 1
)

rem the CUDA runtime's DLL beside the exe so it runs without %CUDA%\bin on PATH
for %%d in (cudart64_12.dll) do if exist "%CUDA%\bin\%%d" copy /y "%CUDA%\bin\%%d" "%CC%" >nul

rem log: build (nvcc/ptxas) then the run
(
  echo === nvcc build (sm_61) ===
  type "%BLDLOG%"
  echo === run ===
) > "%LOG%"

rem run with no engine loaded; its stdout (tables + verdict + --diag) appends to the log
"%EXE%" >> "%LOG%"

echo mkffn.bat: done -> %EXE%
echo mkffn.bat: log  -> %LOG%
popd
exit /b 0
