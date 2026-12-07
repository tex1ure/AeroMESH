@echo off
setlocal
title AeroMESH Desktop App
cd /d "%~dp0"
echo Launching AeroMESH Desktop Window...
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" "scripts\launch-desktop.py"
) else (
    python "scripts\launch-desktop.py"
)
exit /b %errorlevel%
