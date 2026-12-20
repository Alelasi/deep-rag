@echo off
REM Pure ASCII launcher for Chinese-capable cloud BGE-M3 reindex menu.
REM Keeping .bat pure ASCII avoids cmd.exe UTF-8/GBK byte-offset crashes;
REM Python renders UTF-8 Chinese prompts safely in a child process.
cd /d "%~dp0"
setlocal

set "PY=D:\SoftEnv\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=D:\software\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" "%~dp0scripts\cloud_reindex_menu.py"
if errorlevel 1 pause
endlocal
