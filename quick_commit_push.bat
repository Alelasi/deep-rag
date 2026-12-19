@echo off
REM Pure ASCII launcher for Chinese-capable Python commit & direct push UI.
REM Keeping .bat pure ASCII avoids cmd.exe UTF-8/GBK byte-offset bugs;
REM Python prints clean Chinese prompts in UTF-8.
cd /d "%~dp0"
setlocal

set "PY=D:\SoftEnv\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=D:\software\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" "%~dp0scripts\quick_commit_push.py"
if errorlevel 1 pause
endlocal
