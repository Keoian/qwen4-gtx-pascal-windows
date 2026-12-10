@echo off
rem wp13_build.bat: build wp13_probe.cu (WP13's FNX_ROWS_F32 evaluation probe) with nvcc sm_61. Mirrors
rem wp8_build.bat's recipe (same flags, same include roots) with one addition: --ptxas-options=-v, so the
rem build log carries the register counts of every k_moe_rows instantiation — including WP13's new
rem F32=true ones (and WP10's FNX_ROWS_GU_G ones) — which the probe's translation unit instantiates
rem through p100_moe_rows_phase -> rows_launch. Output dir: %TEMP%\opencode\wp13\.
rem
rem The build is CPU-only (no GPU lock needed); the RUNS need the lock (RULES.md) and no engine loaded.
setlocal enabledelayedexpansion

set HERE=%~dp0
pushd "%HERE%" || exit /b 1

set "ENGH=%HERE%..\..\engine\src"
set "GGML=%HERE%..\..\third_party\llama.cpp\ggml\src"

if "%CUDA%"=="" set CUDA=C:\git\PolyStrata-data\cuda-12.9.1
if not exist "%CUDA%\bin\nvcc.exe" goto nocuda
set "PATH=%CUDA%\bin;%PATH%"
goto cuda_ok
:nocuda
echo wp13_build.bat: no nvcc at %CUDA%\bin\nvcc.exe >&2
popd & exit /b 1
:cuda_ok

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto novc
set "VSTMP=%TEMP%\wp13_vswhere.txt"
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
del "%VSTMP%" 2>nul
goto vc_ok
:novc
echo wp13_build.bat: no Visual Studio with the C++ toolset >&2
popd & exit /b 1
:vc_ok

set "WP=%TEMP%\opencode\wp13"
if not exist "%WP%" mkdir "%WP%"
set "BLDLOG=%WP%\build.log"
set "EXE=%WP%\wp13_probe.exe"
if exist "%EXE%" del "%EXE%"

"%CUDA%\bin\nvcc.exe" -arch=sm_61 -O3 -std=c++17 -Wno-deprecated-gpu-targets --ptxas-options=-v -I"%ENGH%" -I"%GGML%" wp13_probe.cu -lcuda -o "%EXE%" > "%BLDLOG%" 2>&1
if not exist "%EXE%" (
  echo wp13_build.bat: build FAILED, see %BLDLOG% >&2
  type "%BLDLOG%"
  popd & exit /b 1
)
if exist "%CUDA%\bin\cudart64_12.dll" copy /y "%CUDA%\bin\cudart64_12.dll" "%WP%" >nul
echo wp13_build.bat: done. exe: %EXE%  build log: %BLDLOG%
popd
exit /b 0