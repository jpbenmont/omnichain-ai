@echo off
title OmniChain AI - Demand Forecasting & S&OP Engine
cd /d "%~dp0"
if not exist "data\omnichain.db" (
    echo [SETUP] Downloading real public dataset and building SQLite warehouse...
    python scripts\download_data.py
)
echo [START] Launching OmniChain AI on http://127.0.0.1:8000
start "" http://127.0.0.1:8000
python app.py
pause
