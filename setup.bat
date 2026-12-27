@echo off
setlocal
cd /d "%~dp0"

set "PY="
python -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
if not errorlevel 1 set "PY=python"
if not defined PY (
    py -3 -c "import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY=py -3"
)
if not defined PY (
    echo Install Python 3.10+ from python.org and tick 'Add Python to PATH'.
    pause
    exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
    echo Creating the virtual environment...
    %PY% -m venv .venv
    if errorlevel 1 goto failed
)

call ".venv\Scripts\activate.bat"

echo Installing packages. This can take 10 to 30 minutes...
pip install -r requirements.txt
if errorlevel 1 goto failed

if not exist "indexes\" (
    echo Building the search indexes...
    python -m src.ingest
    if errorlevel 1 goto failed
)

echo.
echo Setup done. Run run.bat to start the app.
pause
exit /b 0

:failed
echo.
echo Setup did not finish. Read the message above, fix the problem and run setup.bat again.
pause
exit /b 1
