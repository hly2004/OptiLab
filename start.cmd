@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv || goto fail
)
".venv\Scripts\python.exe" -c "import numpy" 2>nul || ".venv\Scripts\python.exe" -m pip install "numpy>=1.26" || goto fail
".venv\Scripts\python.exe" -m optilab --port 0
if errorlevel 1 goto fail
exit /b 0
:fail
echo See README.md for installation instructions.
pause
exit /b 1
