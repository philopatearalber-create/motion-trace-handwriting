@echo off
title Motion Trace Handwriting
cd /d "%~dp0"
echo Installing what the project needs, first time only...
where py >nul 2>nul
if %errorlevel%==0 (
  py -m pip install -r requirements.txt
  py main.py
) else (
  python -m pip install -r requirements.txt
  python main.py
)
echo.
echo The project stopped. If you see an error above, screenshot it and send it.
pause
