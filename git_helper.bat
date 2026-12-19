@echo off
REM Pure ASCII launcher - delegates interactive UI to Python to avoid cmd.exe UTF-8/GBK bugs.
cd /d "%~dp0"
setlocal

set "PY=D:\SoftEnv\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=D:\software\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" "%~dp0scripts\git_helper.py"
if errorlevel 1 pause
endlocal
