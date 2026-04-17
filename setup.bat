@echo off
REM TFADS-Analysis - Windows Setup Script
REM Usage: setup.bat

echo ============================================
echo  TFADS-Analysis Setup
echo ============================================
echo.

REM Check Python installation
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH.
    echo Please install Python 3.11+ from https://www.python.org/downloads/
    pause
    exit /b 1
)

for /f "tokens=2" %%i in ('python --version 2^>^&1') do set PYTHON_VER=%%i
echo Python version: %PYTHON_VER%
echo.

REM Create virtual environment
if exist .venv (
    echo Virtual environment already exists at .venv
    echo To recreate it, delete .venv and run this script again.
    echo.
) else (
    echo Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo Virtual environment created.
    echo.
)

REM Activate and install dependencies
echo Installing dependencies...
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -e ".[dev]"
if errorlevel 1 (
    echo ERROR: Failed to install dependencies.
    pause
    exit /b 1
)

echo.
echo ============================================
echo  Setup complete!
echo ============================================
echo.
echo To activate the environment:
echo   call .venv\Scripts\activate.bat
echo.
echo To run the application:
echo   tfads
echo   or
echo   python -m tfads.app
echo.
echo To run tests:
echo   pytest
echo.
pause
