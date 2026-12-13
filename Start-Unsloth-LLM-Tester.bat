@echo off
cd /d "%~dp0"
echo Unsloth LLM Tester
echo http://127.0.0.1:8792/
start "" cmd /c "ping -n 3 127.0.0.1 >nul & start http://127.0.0.1:8792/"
py -3.15 server.py
echo.
pause
