@echo off
title "RACE"
echo =====================================================================
echo                                RACE
echo =====================================================================
echo.

:: Ensure we are running from the exact project directory
cd /d "%~dp0"

:: 1. Check Python
where python >nul 2>nul
if %errorlevel% neq 0 (
    echo [ERROR] Python is not installed or not in your PATH.
    echo Please install Python 3.10+ and try again.
    pause
    exit /b 1
)

:: 2. Synchronize Dependencies
echo [INFO] Verifying and updating python packages from requirements.txt...
python -m pip install -r requirements.txt --quiet
if %errorlevel% neq 0 (
    echo [WARNING] Dependency synchronization completed with some warnings.
) else (
    echo [SUCCESS] Python dependencies are up to date.
)
echo.

:: 3. Run Automated Unit Tests
echo [INFO] Executing RACE unit tests...
python -m unittest tests/test_race.py
if %errorlevel% neq 0 (
    echo [ERROR] Unit tests failed!
    choice /M "[WARNING] Do you want to proceed with launching the application anyway"
    if errorlevel 2 exit /b 1
) else (
    echo [SUCCESS] Unit tests passed successfully.
)
echo.

:: 4. Launch Streamlit Application
echo [INFO] Starting RACE Streamlit application...
echo [INFO] Opening RACE dashboard at http://localhost:8501 ...

python -m streamlit run app.py
pause
