@echo off
setlocal
cd /d "%~dp0"
py -3.10 -m venv .venv-windows
if errorlevel 1 goto failed
.venv-windows\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
.venv-windows\Scripts\python.exe scripts\install_lsl.py
if errorlevel 1 goto failed
echo Ready: run .venv-windows\Scripts\python.exe -m app.main
pause
exit /b 0
:failed
echo Setup failed. Install Python 3.10 with the Python Launcher, then retry.
pause
exit /b 1
