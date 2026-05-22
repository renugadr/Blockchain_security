@echo off
title AI Threat Detection System
echo ========================================
echo   AI Threat Detection with Blockchain
echo ========================================
echo.

REM Change to the directory where this batch file is located
cd /d "%~dp0"

REM Check if Python is installed
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not in PATH.
    echo Please install Python 3.8+ from https://python.org
    pause
    exit /b 1
)

echo [OK] Python found.

REM Install required packages
echo.
echo Installing required Python packages...
pip install flask pandas numpy scikit-learn xgboost matplotlib openpyxl --quiet

if errorlevel 1 (
    echo [WARNING] Some packages could not be installed.
    echo The app may still work if they are already present.
) else (
    echo [OK] All packages installed.
)

REM Create uploads folder if missing
if not exist "uploads" mkdir uploads

REM Set Flask environment variables (optional)
set FLASK_APP=app.py
set FLASK_ENV=development
set FLASK_DEBUG=1

echo.
echo Starting Flask server...
echo Open http://127.0.0.1:5000 in your browser.
echo Press Ctrl+C to stop the server.
echo.

python app.py

pause