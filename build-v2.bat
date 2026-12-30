@echo off
setlocal
cd /d "%~dp0"

echo [1/3] Building llama-server, ggml-cuda (kernels/sm86), and ampere-bridge.dll...
call "%~dp0build-ninja.bat"
if errorlevel 1 (
    echo [ERROR] C++/CUDA build failed.
    exit /b 1
)

echo [2/3] Auditing Ampere sm_86 kernel register spills (strict)...
powershell -ExecutionPolicy Bypass -File "%~dp0tools\audit-ptxas.ps1" -Strict
if errorlevel 1 (
    echo [ERROR] Kernel spill audit failed.
    exit /b 1
)

echo [3/3] Building ampere-turbo.exe (Rust release)...
cargo build --release -p ampere-cli
if errorlevel 1 (
    echo [ERROR] Rust build failed.
    exit /b 1
)

echo [OK] Built llama-server.exe, ampere-bridge.dll, and target\release\ampere-turbo.exe
