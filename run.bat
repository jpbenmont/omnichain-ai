@echo off
title OmniChain AI v4.0 - Demand Forecasting & S&OP Control Tower
cd /d "%~dp0"
where python >nul 2>&1
if %errorlevel%==0 (
    set PY=python
) else (
    set "PY=C:\Program Files (x86)\Google\Cloud SDK\google-cloud-sdk\platform\bundledpython\python.exe"
    set "PYTHONPATH=%LOCALAPPDATA%\Programs\Python\Python313\Lib\site-packages"
)
if not exist "data\omnichain.db" (
    echo [SETUP] Downloading real public dataset and building SQLite warehouse...
    "%PY%" scripts\download_data.py
)
echo [START] Launching OmniChain AI on http://127.0.0.1:8000
start "" http://127.0.0.1:8000
"%PY%" app.py
pause
