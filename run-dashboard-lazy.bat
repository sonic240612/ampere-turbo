@echo off
setlocal
cd /d "%~dp0"

if not defined PORT set "PORT=8080"
if not defined HOST set "HOST=127.0.0.1"
set "SCHEME=http"

title Ampere Turbo Dashboard - Lazy (%HOST%:%PORT%)
echo ====================================================================
echo   Ampere Turbo - Dashboard (Lazy Load Mode)
echo ====================================================================
echo   - Web UI: %SCHEME%://%HOST%:%PORT%
echo   - API:    %SCHEME%://%HOST%:%PORT%/v1
echo   - Load a model from the top-bar picker whenever ready.
echo ====================================================================
echo.

set "PYTHONUTF8=1"
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "$u='%SCHEME%://%HOST%:%PORT%/'; for($i=0;$i -lt 120;$i++){Start-Sleep -Milliseconds 300; try{if((Invoke-WebRequest -Uri ($u+'health') -UseBasicParsing -TimeoutSec 2).StatusCode -eq 200){Start-Process $u; break}}catch{}}"
python -u "%~dp0serve\server.py" --config "%~dp0ampere_config.json" --host %HOST% --port %PORT% --lazy %*
set "ERR=%ERRORLEVEL%"
if not "%ERR%"=="0" (
    echo.
    echo [EXIT] Ampere Turbo exited with code %ERR% ^(log: %~dp0ampere_dashboard.log^)
    pause
)
