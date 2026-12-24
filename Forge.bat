@echo off
rem Opens Forge: brief to concepts to paint on the car (no terminal window).
cd /d "%~dp0"
set "py=pythonw"
if exist .venv\Scripts\pythonw.exe set "py=.venv\Scripts\pythonw.exe"
start "" "%py%" -m kit.forge.ui
