@echo off
REM ================================================================
REM  DeepRAG local launcher
REM  Order: GPU check -> Qdrant(6335) -> API(8000)
REM  GPU is mandatory by default; no silent fallback to CPU.
REM  NOTE: keep this file ASCII-only. cmd.exe reads .bat in the OEM
REM  codepage (GBK here); UTF-8 Chinese breaks line parsing.
REM ================================================================
cd /d "%~dp0"
setlocal

set "PY=D:\SoftEnv\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=D:\software\ComfyUI-aki-v1.3\.ext\python.exe"
if not exist "%PY%" set "PY=python"

echo [1/3] GPU check
REM Single source of truth: src.config.assert_gpu_ready decides by policy.
REM policy=require -> refuse without CUDA; policy=prefer -> warn and use CPU.
"%PY%" -c "import logging;logging.basicConfig(level=logging.INFO,force=True);from src.config import assert_gpu_ready;assert_gpu_ready('start.bat')"
if errorlevel 1 (
    echo   [x] startup refused by GPU policy - see message above
    echo       GPU is default. No-GPU machine: drop DEEP_RAG_GPU_POLICY=require from .env
    pause
    exit /b 1
)

echo [2/3] vector db
netstat -ano | findstr ":6335" | findstr LISTENING >nul
if errorlevel 1 (
    if not exist "bin\qdrant.exe" (
        echo   [x] bin\qdrant.exe missing - download v1.16.1 first
        pause
        exit /b 1
    )
    set "QDRANT__SERVICE__HTTP_PORT=6335"
    set "QDRANT__SERVICE__GRPC_PORT=6336"
    set "QDRANT__STORAGE__STORAGE_PATH=%cd%\qdrant_storage"
    start "Qdrant 6335" /min cmd /c "bin\qdrant.exe"
    echo   Qdrant started on 6335, waiting 5s
    timeout /t 5 >nul
) else (
    echo   Qdrant already listening on 6335, skip
)

echo [3/3] API  http://127.0.0.1:8000
"%PY%" -m uvicorn api:app --host 0.0.0.0 --port 8000

endlocal
