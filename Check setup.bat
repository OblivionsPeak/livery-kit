@echo off
rem Lists what is ready and what is missing. Changes nothing.
title Forge - Check setup
cd /d "%~dp0"
set "py=python"
if exist .venv\Scripts\python.exe set "py=.venv\Scripts\python.exe"
"%py%" -m kit.setup
pause
