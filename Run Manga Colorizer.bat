@echo off
setlocal
set "VENV_PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%VENV_PYW%" (
    echo Error: Virtual environment pythonw.exe not found at:
    echo   "%VENV_PYW%"
    pause
    exit /b 1
)
start "" "%VENV_PYW%" "%~dp0manga_colorizer_gui.py"
