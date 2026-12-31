@echo off
chcp 65001 >nul
cd /d "%~dp0"
title FNDS - Hybrid Fake News Detection System
echo ======================================================================
echo    FNDS - Hybrid Fake News Detection System (Option A ~1B ML + AI)
echo ======================================================================
echo.

:: 1. Verify Python availability and version >= 3.10
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python is not found in your PATH!
    echo Please install Python 3.10, 3.11, or 3.12 from https://www.python.org/
    echo NOTE: Ensure you check "Add Python to PATH" during installation.
    echo.
    pause
    exit /b 1
)
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)"
if %errorlevel% neq 0 (
    echo [ERROR] Python 3.10+ is required.
    python --version
    echo.
    pause
    exit /b 1
)

:: 2. Create virtual environment if not already present
if not exist "venv\Scripts\activate.bat" (
    echo [1/3] Creating virtual environment (venv)...
    python -m venv venv
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo       Virtual environment created successfully.
)

:: 3. Activate virtual environment
call venv\Scripts\activate.bat
if %errorlevel% neq 0 (
    echo [ERROR] Failed to activate virtual environment.
    pause
    exit /b 1
)

:: 4. Install dependencies if stamp missing or when --update is passed
set "DEPS_STAMP=venv\.deps_installed"
if not exist "%DEPS_STAMP%" goto do_install
if /I "%~1"=="--update" goto do_install
echo [2/3] Using existing venv (pass --update to reinstall dependencies).
goto run_app

:do_install
echo [2/3] Installing / updating dependencies...
python -m pip install --upgrade pip --quiet
python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install requirements.
    pause
    exit /b 1
)

:: 5. Ensure Playwright Chromium browser is installed before writing stamp
echo [3/3] Checking Playwright Chromium browser...
playwright install chromium
if %errorlevel% neq 0 (
    echo [WARN] Playwright Chromium installation failed; URL JS fallback may be limited.
) else (
    echo installed > "%DEPS_STAMP%"
)

:run_app
:: 6. Launch Application
if "%HOST%"=="" set "APP_HOST=127.0.0.1"
if not "%HOST%"=="" set "APP_HOST=%HOST%"
if "%PORT%"=="" set "APP_PORT=8000"
if not "%PORT%"=="" set "APP_PORT=%PORT%"
echo.
echo ======================================================================
echo   SUCCESS: Environment ready!
echo   Starting FNDS Server at: http://%APP_HOST%:%APP_PORT%
echo   Open your browser and navigate to http://%APP_HOST%:%APP_PORT%
echo   Press Ctrl+C in this terminal to stop the server.
echo ======================================================================
echo.

python main.py
pause
