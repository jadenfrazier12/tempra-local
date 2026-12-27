@echo off
title AutoApply Local - First-Time Setup
echo ==================================================
echo   Setting up AutoApply Local (Free AI Job Copilot)
echo ==================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python 3.11+ is not installed or not in PATH.
    echo Download Python from https://www.python.org/downloads/
    echo Make sure to check "Add Python to PATH" during install.
    pause
    exit /b 1
)

echo [1/3] Creating local Python virtual environment...
python -m venv venv

echo [2/3] Installing AI and web server libraries...
call venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt

echo [3/3] Installing local Chromium browser for automation...
playwright install chromium

echo.
echo ==================================================
echo   Setup Complete!
echo   Double-click "start.bat" anytime to open the app.
echo ==================================================
pause