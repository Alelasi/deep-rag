@echo off
REM ================================================================
REM  DeepRAG detached launcher: opens each service in its own window,
REM  then exits, so services do not die with the caller's shell.
REM  ASCII only - cmd reads .bat in the OEM codepage.
REM ================================================================
cd /d "%~dp0"
setlocal

set "PY=D:\software\Anaconda3\python.exe"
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
if errorlevel 1 (
    set "QDRANT__SERVICE__HTTP_PORT=6335"
    set "QDRANT__SERVICE__GRPC_PORT=6336"
    set "QDRANT__STORAGE__STORAGE_PATH=%cd%\qdrant_storage"
    start "Qdrant 6335" /min cmd /c "bin\qdrant.exe"
    timeout /t 4 >nul
) else (
    echo   already listening on 6335
)

echo [3/3] API (cold import ~15-25s)
netstat -ano | findstr ":8000" | findstr LISTENING >nul
if errorlevel 1 (
    start "DeepRAG API 8000" /min cmd /c "%PY% -m uvicorn api:app --host 0.0.0.0 --port 8000"
    echo   waiting for http://127.0.0.1:8000/health ...
    "%PY%" -c "import time,urllib.request;ok=False
for _ in range(90):
    try:
        with urllib.request.urlopen('http://127.0.0.1:8000/health',timeout=1) as r:
            if r.status==200: ok=True; break
    except Exception: time.sleep(0.5)
print('  API ready' if ok else '  [!] API still starting, check DeepRAG API 8000 window')"
) else (
    echo   already listening on 8000
)

echo done. open http://127.0.0.1:8000/
endlocal
