@echo off
REM ================================================================
REM  DeepRAG detached launcher: opens each service in its own window,
REM  then exits, so services do not die with the caller's shell.
REM  ASCII only - cmd reads .bat in the OEM codepage.
REM ================================================================
cd /d "%~dp0"
setlocal

set "PY=D:\SoftEnv\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=D:\software\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=python"

echo [1/3] GPU check
"%PY%" -c "import logging;logging.basicConfig(level=logging.INFO,force=True);from src.config import assert_gpu_ready;assert_gpu_ready('start-bg.bat')"
if errorlevel 1 (
    echo   [x] refused by GPU policy
    pause
    exit /b 1
)

echo [2/3] Qdrant
netstat -ano | findstr ":6335" | findstr LISTENING >nul
if not errorlevel 1 goto QDRANT_OK
set "QDRANT__SERVICE__HTTP_PORT=6335"
set "QDRANT__SERVICE__GRPC_PORT=6336"
set "QDRANT__STORAGE__STORAGE_PATH=%cd%\qdrant_storage"
start "Qdrant 6335" /min cmd /c "bin\qdrant.exe"
ping -n 5 127.0.0.1 >nul
goto AFTER_QDRANT

:QDRANT_OK
echo   already listening on 6335

:AFTER_QDRANT
echo [3/3] API (cold import ~20-60s)
netstat -ano | findstr ":8000" | findstr LISTENING >nul
if not errorlevel 1 goto API_OK
start "DeepRAG API 8000" /min cmd /c "%PY% -m uvicorn api:app --host 0.0.0.0 --port 8000"
echo   waiting for port 8000 ...
set /a TRIES=0

:WAIT_API
netstat -ano | findstr ":8000" | findstr LISTENING >nul
if not errorlevel 1 goto API_READY
set /a TRIES+=1
if %TRIES% GEQ 90 goto API_TIMEOUT
ping -n 2 127.0.0.1 >nul
goto WAIT_API

:API_READY
echo   API listening on http://127.0.0.1:8000/
goto DONE

:API_TIMEOUT
echo   [!] API not listening yet after 90s, check DeepRAG API 8000 window
goto DONE

:API_OK
echo   already listening on 8000

:DONE
echo done. open http://127.0.0.1:8000/
endlocal
