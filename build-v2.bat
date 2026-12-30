@echo off
setlocal
cd /d "%~dp0"
cargo build --release -p ampere-cli
if errorlevel 1 (
    echo [ERROR] Build failed.
    exit /b 1
)
echo [OK] Built target\release\ampere-turbo.exe
