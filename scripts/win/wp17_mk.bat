@echo off
rem wp17_mk.bat: build wp17_gemm.cu (WP17 Run C's cuBLAS rate probe) with nvcc sm_61 + cublas.
rem Mirrors wp8_build.bat's recipe (vswhere for MSVC, CUDA 12.9.1), output %TEMP%\opencode\wp17\.
rem The build is CPU-only (no GPU lock needed); the RUN needs the lock (RULES.md) and no engine loaded.
setlocal enabledelayedexpansion

set HERE=%~dp0
pushd "%HERE%" || exit /b 1

if "%CUDA%"=="" set CUDA=C:\git\PolyStrata-data\cuda-12.9.1
if not exist "%CUDA%\bin\nvcc.exe" goto nocuda
set "PATH=%CUDA%\bin;%PATH%"
goto cuda_ok
:nocuda
echo wp17_mk.bat: no nvcc at %CUDA%\bin\nvcc.exe >&2
popd & exit /b 1
:cuda_ok

set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto novc
set "VSTMP=%TEMP%\wp17_vswhere.txt"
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
echo wp17_mk.bat: no Visual Studio with the C++ toolset >&2
popd & exit /b 1
:vc_ok

set "WP=%TEMP%\opencode\wp17"
if not exist "%WP%" mkdir "%WP%"
set "BLDLOG=%WP%\build.log"
set "EXE=%WP%\wp17_gemm.exe"
if exist "%EXE%" del "%EXE%"

"%CUDA%\bin\nvcc.exe" -arch=sm_61 -O3 -std=c++17 -Wno-deprecated-gpu-targets wp17_gemm.cu -lcublas -o "%EXE%" > "%BLDLOG%" 2>&1
if not exist "%EXE%" (
  echo wp17_mk.bat: build FAILED, see %BLDLOG% >&2
  type "%BLDLOG%"
  popd & exit /b 1
)
if exist "%CUDA%\bin\cudart64_12.dll" copy /y "%CUDA%\bin\cudart64_12.dll" "%WP%" >nul
rem the probe links cublas: its DLL must sit beside the exe too (a missing one shows up as a hidden
rem loader dialog — the process then hangs at CPU 0; found 21 Dec... 2026-12-09 by WP17's first Run C)
if exist "%CUDA%\bin\cublas64_12.dll" copy /y "%CUDA%\bin\cublas64_12.dll" "%WP%" >nul
if exist "%CUDA%\bin\cublasLt64_12.dll" copy /y "%CUDA%\bin\cublasLt64_12.dll" "%WP%" >nul
echo wp17_mk.bat: done. exe: %EXE%  build log: %BLDLOG%
popd
exit /b 0