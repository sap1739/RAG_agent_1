@echo off
setlocal

cd /d "%~dp0"

set "APP_HOST=127.0.0.1"
set "APP_PORT=8501"
set "VENV_DIR=.venv"

echo.
echo ==========================================
echo  LocalRAG Test Case Generator - Windows
echo ==========================================
echo.

where py >nul 2>nul
if %errorlevel%==0 (
    set "PYTHON_CMD=py -3"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PYTHON_CMD=python"
    ) else (
        echo Python 3.10 or later was not found.
        echo Install Python from https://www.python.org/downloads/windows/
        echo Make sure "Add python.exe to PATH" is selected during install.
        echo.
        pause
        exit /b 1
    )
)

if not exist "%VENV_DIR%\Scripts\python.exe" (
    echo Creating local virtual environment...
    %PYTHON_CMD% -m venv "%VENV_DIR%"
    if errorlevel 1 goto fail
)

call "%VENV_DIR%\Scripts\activate.bat"
if errorlevel 1 goto fail

echo Upgrading pip...
python -m pip install --upgrade pip
if errorlevel 1 goto fail

echo Installing required packages...
python -m pip install -r requirements.txt
if errorlevel 1 goto fail

echo.
echo Starting LocalRAG at http://%APP_HOST%:%APP_PORT%
echo Press Ctrl+C in this window to stop the app.
echo.
python -m localrag.cli serve --host %APP_HOST% --port %APP_PORT%
exit /b %errorlevel%

:fail
echo.
echo LocalRAG failed to start. Review the error message above.
pause
exit /b 1
