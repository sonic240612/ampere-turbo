@echo off
setlocal
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"

REM Locate Visual Studio 2022 (BuildTools, Community, Professional, or Enterprise)
set "VS_ROOT="
set "VSWHERE=%ProgramFiles(x86)%\Microsoft Visual Studio\Installer\vswhere.exe"
if exist "%VSWHERE%" (
  for /f "usebackq tokens=*" %%i in (`"%VSWHERE%" -latest -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath`) do set "VS_ROOT=%%i"
)
if not defined VS_ROOT set "VS_ROOT=C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools"

if not exist "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" (
  echo [ERROR] Visual Studio C++ Build Tools not found at "%VS_ROOT%".
  echo         Install Visual Studio 2022 with the "Desktop development with C++" workload.
  exit /b 1
)

call "%VS_ROOT%\VC\Auxiliary\Build\vcvars64.bat" >nul

set "TEMP=%ROOT%\.tmp"
set "TMP=%ROOT%\.tmp"
if not exist "%TEMP%" mkdir "%TEMP%"

set "CMAKE=%VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA=%VS_ROOT%\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"
if not exist "%CMAKE%" set "CMAKE=cmake"
if not exist "%NINJA%" set "NINJA=ninja"

if not defined CUDA_ARCH set "CUDA_ARCH=86"
if not defined JOBS set "JOBS=12"
set "BDIR=%ROOT%\llama.cpp\build-z7"

if not exist "%ROOT%\llama.cpp\CMakeLists.txt" (
  echo [ERROR] "%ROOT%\llama.cpp" not found. Run "git submodule update --init" and apply patches\*.patch first.
  exit /b 1
)

"%CMAKE%" -G Ninja -DCMAKE_MAKE_PROGRAM="%NINJA%" ^
  -S "%ROOT%\llama.cpp" -B "%BDIR%" ^
  -DCMAKE_BUILD_TYPE=Release ^
  -DGGML_CUDA=ON ^
  -DCMAKE_CUDA_ARCHITECTURES=%CUDA_ARCH% ^
  -DAMPERE_KERNELS_DIR="%ROOT%\kernels\sm86" ^
  -DAMPERE_BRIDGE_DIR="%ROOT%\crates\ampere-ffi\bridge" ^
  -DCMAKE_POLICY_DEFAULT_CMP0141=NEW ^
  -DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded ^
  -DCMAKE_C_FLAGS_DEBUG="/MDd /Z7 /Ob0 /Od" ^
  -DCMAKE_CXX_FLAGS_DEBUG="/MDd /Z7 /Ob0 /Od" ^
  -DCMAKE_CUDA_FLAGS_INIT="-Xcompiler=/Z7"
if errorlevel 1 exit /b %errorlevel%

"%CMAKE%" --build "%BDIR%" --target llama-server ampere-bridge -j %JOBS%
exit /b %errorlevel%
