@echo off
rem Double-click: record tonight with the Muse (record only, no sound). See rig\README.md
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto run
echo The Python environment .venv is missing. In this folder run:
echo   py -m venv .venv
echo   .venv\Scripts\python -m pip install -e ".[live]"
pause
exit /b 1
:run
start "Sleep recorder" ".venv\Scripts\python.exe" -m rig night --pause
