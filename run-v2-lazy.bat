@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0target\release\ampere-turbo.exe" (
    echo [ERROR] target\release\ampere-turbo.exe not found. Run build-v2.bat first.
    pause
    exit /b 1
)
"%~dp0target\release\ampere-turbo.exe" serve --config "%~dp0ampere_config.json" --lazy --backend auto %*
if errorlevel 1 pause
