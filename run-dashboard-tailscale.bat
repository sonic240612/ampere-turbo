@echo off
setlocal
cd /d "%~dp0"

if not defined PORT set "PORT=8080"
set "SCHEME=http"
set "TS_IP="
for /f "delims=" %%i in ('tailscale ip -4 2^>nul') do if not defined TS_IP set "TS_IP=%%i"
if not defined TS_IP (
    echo [ERROR] Failed to get Tailscale IPv4 via "tailscale ip -4". Make sure Tailscale is running.
    pause
    exit /b 1
)

title Ampere Turbo Dashboard (Tailscale: %TS_IP%:%PORT%)
echo ====================================================================
echo   Ampere Turbo - Tailscale Remote Dashboard
echo ====================================================================
echo   - Binding IP: %TS_IP%:%PORT% (Tailscale Only)
echo   - Web UI:     %SCHEME%://%TS_IP%:%PORT%
echo   - API:        %SCHEME%://%TS_IP%:%PORT%/v1
echo ====================================================================
echo.

set "PYTHONUTF8=1"
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "$u='%SCHEME%://%TS_IP%:%PORT%/'; for($i=0;$i -lt 360;$i++){Start-Sleep -Milliseconds 500; try{if((Invoke-WebRequest -Uri ($u+'health') -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200){Start-Process $u; break}}catch{}}"
python -u "%~dp0serve\server.py" --config "%~dp0ampere_config.json" --host %TS_IP% --port %PORT% %*
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" (
    echo.
    echo [EXIT] Ampere Turbo exited with code %ERR% ^(log: %~dp0ampere_dashboard.log^)
    pause
)
