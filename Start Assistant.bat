@echo off
setlocal
cd /d "%~dp0"

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" main.py
    exit /b 0
)

if exist ".venv\Scripts\python.exe" (
    start "" ".venv\Scripts\python.exe" main.py
    exit /b 0
)

echo Setting up Offline AI Assistant for the first time...
py -3.9 -m venv .venv
if errorlevel 1 (
    python -m venv .venv
    if errorlevel 1 (
        echo Could not find Python 3.9 or later. Please install Python from python.org and try again.
        pause
        exit /b 1
    )
)

".venv\Scripts\python.exe" -m pip install --upgrade pip
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (
    echo Setup could not finish installing packages. See the message above.
    pause
    exit /b 1
)

start "" ".venv\Scripts\pythonw.exe" main.py
endlocal
