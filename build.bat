@echo off
rem build.bat: builds the split engine on Windows (Scream-1070) — build\split\strata-split-<cards>.exe, one GeForce
rem 10-series card (sm_61: GTX 1050/1050 Ti/1060/1070/1080/1080 Ti...) or a Tesla P100 (sm_60) on request.
rem The Windows twin of build.sh: the same flags as the production build, except nvcc's host compiler (MSVC's cl.exe
rem here; build.sh uses g++ — nvcc does not take clang-cl on Windows) and the generator (Ninja, as on Linux; the
rem Visual Studio generator needs the CUDA VS integration, which a portable CUDA toolkit does not carry).
rem VS 2022 is preferred: CUDA 12.9's nvcc knows its MSVC (14.4x).
rem
rem   build.bat                     one card (strata-split-1), Qwen4-35B-A3B's engine (MODEL=q35), sm_61
rem   build.bat 2 q35               two cards (strata-split-2)
rem   build.bat 1 fnx               Qwen3.8-Flash-Next's engine instead
rem   set ARCH=60 & build.bat 1 q35   Tesla P100's engine (the sm_60 dp4a emulations)
rem
rem Environment:
rem   CUDA   CUDA toolkit root, 12.x (CUDA 13 dropped Pascal). Default: C:\git\PolyStrata-data\cuda-12.9.1.
rem   NINJA  ninja.exe; found on PATH when unset.
rem   JOBS   parallel compile jobs (default 8). Each nvcc job takes 1-2 GB of RAM; never build beside a loaded
rem          engine on a box whose RAM the engine fills (it pins most of it).
rem   GG     llama.cpp checkout (default third_party\llama.cpp); fetched at the pinned commit when missing.
rem   TESTS  1 to also build the CPU unit tests (then run ctest --test-dir build -C Release); 0 (default): engine only.
setlocal enabledelayedexpansion

set HERE=%~dp0
pushd "%HERE%" || exit /b 1

set CARDS=%~1
if "%CARDS%"=="" set CARDS=1
set MODEL=%~2
if "%MODEL%"=="" set MODEL=q35
if "%MODEL%"=="q35" goto model_ok
if "%MODEL%"=="fnx" goto model_ok
echo build.bat: MODEL=%MODEL%: q35 (Qwen4-35B-A3B) or fnx (Qwen3.8-Flash-Next) >&2
popd & exit /b 1
:model_ok

set JOBS=%JOBS%
if "%JOBS%"=="" set JOBS=8
set TESTS=%TESTS%
if "%TESTS%"=="" set TESTS=0
set PF_JOB=96
set SPLIT_ARCH=%ARCH%
if "%SPLIT_ARCH%"=="" set SPLIT_ARCH=61
if "%SPLIT_ARCH%"=="60" goto arch_ok
if "%SPLIT_ARCH%"=="61" goto arch_ok
echo build.bat: ARCH=%SPLIT_ARCH%: 60 (Tesla P100) or 61 (GeForce 10-series) >&2
popd & exit /b 1
:arch_ok

rem --- the CUDA toolkit
if "%CUDA%"=="" set CUDA=C:\git\PolyStrata-data\cuda-12.9.1
if not exist "%CUDA%\bin\nvcc.exe" goto nocuda
set "PATH=%CUDA%\bin;%PATH%"
goto cuda_ok
:nocuda
echo build.bat: no nvcc at %CUDA%\bin\nvcc.exe — set CUDA to a CUDA 12.x toolkit root ^&^& retry >&2
popd & exit /b 1
:cuda_ok

rem --- MSVC: vswhere finds the install (VS 2022 first), vcvars64 puts cl, link and the Windows SDK on PATH.
rem The version range goes through a file: its ")" would end a for /f backquote block
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if not exist "%VSWHERE%" goto novc
set "VSTMP=%TEMP%\scream1070_vswhere.txt"
set VSINSTALL=
"%VSWHERE%" -version "[17.0,18.0)" -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%VSTMP%" 2>nul
set /p VSINSTALL=<"%VSTMP%"
if defined VSINSTALL goto vs_found
"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath > "%VSTMP%" 2>nul
set /p VSINSTALL=<"%VSTMP%"
:vs_found
if not defined VSINSTALL goto novc
if not exist "!VSINSTALL!\VC\Auxiliary\Build\vcvars64.bat" goto novc
call "!VSINSTALL!\VC\Auxiliary\Build\vcvars64.bat" >nul || goto novc
where cl >nul 2>&1 || goto novc
echo build.bat: MSVC at !VSINSTALL!
del "%VSTMP%" 2>nul
goto vc_ok
:novc
echo build.bat: no Visual Studio with the C++ toolset (vswhere found none) — install VS 2019/2022 + "Desktop development with C++" >&2
popd & exit /b 1
:vc_ok

rem --- cmake and ninja
where cmake >nul 2>&1 || goto nocmake
where ninja >nul 2>&1 && goto tools_ok
if defined NINJA if exist "%NINJA%" for %%f in ("%NINJA%") do set "PATH=%%~dpf;%PATH%"
where ninja >nul 2>&1 && goto tools_ok
echo build.bat: no ninja on PATH (set NINJA to its ninja.exe) >&2
popd & exit /b 1
:nocmake
echo build.bat: no cmake on PATH >&2
popd & exit /b 1
:tools_ok

rem --- the pinned llama.cpp headers (build.sh fetches them the same way; only its ggml-cuda headers are used)
set GG=%HERE%third_party\llama.cpp
set LLAMA_COMMIT=3cf03257f219afbe7334045ff7c6a06ac68c627d
if exist "%GG%\.git" goto gg_have
mkdir "%GG%" 2>nul
git -C "%GG%" init -q
git -C "%GG%" remote add origin https://github.com/ggml-org/llama.cpp.git
:gg_have
set GGHEAD=
for /f "tokens=*" %%h in ('git -C "%GG%" rev-parse HEAD 2^>nul') do set GGHEAD=%%h
if "!GGHEAD!"=="%LLAMA_COMMIT%" goto gg_ok
echo build.bat: fetching llama.cpp %LLAMA_COMMIT% into %GG%
git -C "%GG%" fetch --depth 1 origin %LLAMA_COMMIT% || goto ggf
git -C "%GG%" -c advice.detachedHead=false checkout -q FETCH_HEAD || goto ggf
:gg_ok
if not exist "%GG%\ggml\src\ggml-cuda\vecdotq.cuh" goto ggf
echo build.bat: llama.cpp headers at %LLAMA_COMMIT%
goto gg_done
:ggf
echo build.bat: could not get the pinned llama.cpp headers into %GG% >&2
popd & exit /b 1
:gg_done

rem --- configure and build (Ninja, single-config as on Linux: build\split\strata-split-<cards>.exe)
set BUILDDIR=%HERE%build
cmake -S "%HERE%." -B "%BUILDDIR%" -G Ninja -DCMAKE_BUILD_TYPE=Release -DSCREAM_ENGINE_DIR="%HERE%engine" ^
  -DCMAKE_CUDA_COMPILER="%CUDA%\bin\nvcc.exe" -DCMAKE_CUDA_ARCHITECTURES=%SPLIT_ARCH% -DSTRATA_SPLIT_ARCH=%SPLIT_ARCH% ^
  -DSTRATA_SPLIT_CARDS=%CARDS% -DSTRATA_SPLIT_PF_JOB=%PF_JOB% -DSCREAM_MODEL=%MODEL% -DSTRATA_GGML_DIR="%GG%" ^
  -DCUDAToolkit_ROOT="%CUDA%" -DSTRATA_BUILD_TESTS=%TESTS% || goto cfgf
echo build.bat: building with %JOBS% jobs, sm_%SPLIT_ARCH%, %CARDS% card(s), model %MODEL%, prompt-path jobs of %PF_JOB% rows
cmake --build "%BUILDDIR%" --target strata-split-%CARDS% -j %JOBS% || goto buildf
if not "%TESTS%"=="1" goto skip_tests
cmake --build "%BUILDDIR%" -j %JOBS% || goto buildf
:skip_tests

set EXE=%BUILDDIR%\split\strata-split-%CARDS%.exe
if not exist "%EXE%" goto noexe
rem the CUDA runtime's DLLs beside the exe (the build links cudart/cuBLAS shared, as the Linux production build does)
for %%f in ("%EXE%") do set "EXEDIR=%%~dpf"
for %%d in (cudart64_12.dll cublas64_12.dll cublasLt64_12.dll) do if exist "%CUDA%\bin\%%d" copy /y "%CUDA%\bin\%%d" "%EXEDIR%" >nul
echo build.bat: built %EXE%
echo build.bat: run it with %CUDA%\bin on PATH (or the DLLs copied beside the exe); the driver API's nvcuda.dll
echo build.bat: comes with the NVIDIA driver — the 580 branch is the last for Pascal.
popd & exit /b 0

:noexe
echo build.bat: no %EXE% >&2
popd & exit /b 1
:cfgf
echo build.bat: cmake configure failed >&2
popd & exit /b 1
:buildf
echo build.bat: build failed >&2
popd & exit /b 1