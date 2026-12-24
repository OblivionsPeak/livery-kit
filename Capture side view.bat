@echo off
rem Adds the straight side-on view to a car that is already captured (one F9 press).
title Livery Kit - Side view capture
cd /d "%~dp0"
set "car=%~1"
if not "%car%"=="" goto run
dir /b cars
set /p "car=Car id (folder name above, e.g. porsche963gtp): "
:run
set "py=python"
if exist .venv\Scripts\python.exe set "py=.venv\Scripts\python.exe"
"%py%" tools\studio_capture.py "%car%" --side
pause
