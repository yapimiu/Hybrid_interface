@echo off
setlocal
cd /d "%~dp0"
py -3.10 -m venv .venv-windows
if errorlevel 1 goto failed
call .venv-windows\Scripts\activate.bat
if errorlevel 1 goto activation_failed
python -m pip install -r requirements.txt -r requirements-dev.txt
if errorlevel 1 goto failed
python scripts\install_lsl.py
if errorlevel 1 goto failed
python -c "import torch; print(torch.__version__)"
if errorlevel 1 goto torch_failed
python scripts\build_app.py
if errorlevel 1 goto failed
python scripts\check_bundle.py
if errorlevel 1 goto failed
echo.
echo Built: dist\HybridInterface.exe
pause
exit /b 0
:activation_failed
echo Could not activate .venv-windows. Build stopped; check the environment and folder permissions.
goto failed
:torch_failed
echo PyTorch import failed in .venv-windows. Build stopped before PyInstaller.
echo Check the error above, Python 3.10 x64, and Microsoft Visual C++ 2015-2022 Redistributable x64.
goto failed
:failed
echo.
echo Build failed. See the error above.
pause
exit /b 1
