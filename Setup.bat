@echo off
rem First run: a Python environment in this folder, then ComfyUI and the FLUX.2 Klein files (asks before it downloads).
title Forge - Setup
cd /d "%~dp0"
if exist .venv\Scripts\python.exe goto packages
echo Making a Python environment...
py -3 -m venv .venv 2>nul || python -m venv .venv
if not exist .venv\Scripts\python.exe (
  echo Python was not found. Install Python 3.12 or newer from python.org, then run this again.
  pause
  exit /b 1
)
:packages
.venv\Scripts\python.exe -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
  echo The Python packages did not install. Check the internet connection and run this again.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m kit.setup --install
pause
