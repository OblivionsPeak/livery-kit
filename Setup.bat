@echo off
rem First run: a Python environment in this folder, then ComfyUI and the FLUX.2 Klein files (asks before it downloads).
title Forge - Setup
cd /d "%~dp0"
rem The free-threaded Python (3.14t) crashes the image packages, and "py -3" prefers it: ask for the normal ones by name.
if not exist .venv\Scripts\python.exe goto make
.venv\Scripts\python.exe -c "import sysconfig, sys; sys.exit(bool(sysconfig.get_config_var('Py_GIL_DISABLED')))" && goto packages
rmdir /s /q .venv
:make
echo Making a Python environment...
for %%v in (3.14 3.13 3.12) do if not exist .venv\Scripts\python.exe py -%%v -m venv .venv 2>nul
if not exist .venv\Scripts\python.exe python -m venv .venv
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
.venv\Scripts\python.exe -c "import cv2, scipy.ndimage, psd_tools, PIL.Image, tkinter"
if errorlevel 1 (
  echo The Python packages do not start with this Python. Install Python 3.12 or newer from python.org, the normal version, delete the .venv folder here and run this again.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m kit.setup --install
pause
