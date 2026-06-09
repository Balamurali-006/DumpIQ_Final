@echo off
echo ==========================================================
echo        DumpIQ V2 — Setup Script for Windows
echo ==========================================================
echo.

:: Check if Python is installed
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in PATH! Please install Python 3.10+.
    pause
    exit /b 1
)

:: Check if Node.js is installed
node --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Node.js is not installed or not in PATH! Please install Node.js.
    pause
    exit /b 1
)

echo [1/3] Creating Python Virtual Environment (venv)...
if not exist venv (
    python -m venv venv
    echo Virtual environment created successfully.
) else (
    echo Virtual environment already exists. Skipping.
)
echo.

echo [2/3] Installing Python dependencies...
call .\venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
echo Python dependencies installed successfully.
echo.

echo [3/3] Installing Frontend dependencies...
cd frontend
call npm install
cd ..
echo Frontend dependencies installed successfully.
echo.

echo ==========================================================
echo Setup Complete! 
echo.
echo To run the unified simulation stack:
echo.
echo 1. Open PowerShell in this folder and run:
echo    .\start.ps1
echo.
echo 2. Open your browser to:
echo    http://localhost:5173
echo ==========================================================
pause
