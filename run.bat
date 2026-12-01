@echo off
setlocal enabledelayedexpansion

echo ===================================================
echo               Property AI Launcher
echo ===================================================

:: Check for Astral uv
where uv >nul 2>nul
if %ERRORLEVEL% equ 0 (
    echo [OK] Detected Astral 'uv' package manager.
    echo Starting Streamlit app with uv...
    echo.
    uv run streamlit run main.py
    goto :end
)

:: Check for Python
where python >nul 2>nul
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Neither 'uv' nor 'python' was found in PATH.
    echo Please install Python 3.9+ from https://www.python.org/ or uv from https://astral.sh/uv
    echo.
    pause
    exit /b 1
)

:: Check or create virtual environment
if not exist ".venv" (
    echo [INFO] Creating virtual environment in .venv...
    python -m venv .venv
    if %ERRORLEVEL% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
    echo [INFO] Installing required dependencies...
    call .venv\Scripts\activate.bat
    python -m pip install --upgrade pip -q
    pip install -r requirements.txt -q
) else (
    call .venv\Scripts\activate.bat
)

echo [OK] Environment ready. Launching Property AI...
echo.
streamlit run main.py

:end
endlocal
