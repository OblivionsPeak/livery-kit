@echo off
rem F9 calibration capture for any car in cars\. Pass the car id or type it when asked.
title Livery Kit - Calibration capture
cd /d "%~dp0"
set "car=%~1"
if not "%car%"=="" goto run
dir /b cars
set /p "car=Car id (folder name above, e.g. porsche963gtp): "
:run
set "py=python"
if exist .venv\Scripts\python.exe set "py=.venv\Scripts\python.exe"
"%py%" tools\studio_capture.py "%car%"
pause
