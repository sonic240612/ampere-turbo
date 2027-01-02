@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0target\release\ampere-turbo.exe" (
    echo [ERROR] target\release\ampere-turbo.exe not found. Run build-v2.bat first.
    pause
    exit /b 1
)
if not defined PORT set "PORT=8080"
set "OPEN_DASH=1"
if /i "%~1"=="--help" set "OPEN_DASH=0"
if /i "%~1"=="-h" set "OPEN_DASH=0"
if /i "%~1"=="--version" set "OPEN_DASH=0"
if /i "%~1"=="-V" set "OPEN_DASH=0"
if "%OPEN_DASH%"=="1" (
    start "" /b powershell -NoProfile -WindowStyle Hidden -Command "$u='http://127.0.0.1:%PORT%/'; for($i=0;$i -lt 360;$i++){Start-Sleep -Milliseconds 500; try{if((Invoke-WebRequest -Uri ($u+'health') -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200){Start-Process $u; break}}catch{}; if($i -ge 6 -and -not (Get-Process ampere-turbo -ErrorAction SilentlyContinue)){break}}"
)
"%~dp0target\release\ampere-turbo.exe" serve --config "%~dp0ampere_config.json" --lazy --backend auto %*
if errorlevel 1 pause
