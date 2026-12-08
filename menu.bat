@echo off
REM ================================================================
REM  DeepRAG v2.9 多功能菜单批处理脚本
REM  功能：启动服务 / 构建知识库 / 运行测试 / 部署种子数据
REM  UI 对齐交互原型（navy #1F3B73 顶栏 + 卡片菜单），VT 不支持时自动降级黑白
REM ================================================================
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion
cd /d "%~dp0"

REM ===== 终端能力探测：VT 支持 → 彩色；否则纯线框 =====
set "ESC="
set "VT=0"
if defined WT_SESSION (
    set "VT=1"
) else (
    reg query "HKCU\Console" /v VirtualTerminalLevel 2>nul | findstr /ri "0x1$" >nul && set "VT=1"
)
if not "!VT!"=="1" (
    for /f %%i in ('powershell -NoProfile -Command "try{$a=Add-Type -MemberDefinition '[DllImport(\"kernel32\")]public static extern bool SetConsoleMode(System.IntPtr h,int m);[DllImport(\"kernel32\")]public static extern bool GetConsoleMode(System.IntPtr h,out int m);[DllImport(\"kernel32\")]public static extern System.IntPtr GetStdHandle(int h);' -Name W -PassThru;[int]$o=0;$h=$a::GetStdHandle(-11);$a::GetConsoleMode($h,[ref]$o);if($a::SetConsoleMode($h,$o -bor 7)){'1'}else{'0'}}catch{'0'}" 2^>nul') do set "VT=%%i"
)
if "!VT!"=="1" for /f %%a in ('echo prompt $E^| cmd') do set "ESC=%%a"

if defined ESC (
    set "C_RESET=!ESC![0m"
    set "C_NAVY=!ESC![48;2;31;59;115m!ESC![97m"
    set "C_TEXT=!ESC![38;2;75;85;99m"
    set "C_TITLE=!ESC![38;2;31;59;115m!ESC![1m"
    set "C_NUM=!ESC![38;2;37;99;235m!ESC![1m"
    set "C_KEY=!ESC![38;2;37;99;235m"
    set "C_OK=!ESC![38;2;5;150;105m!ESC![1m"
    set "C_WARN=!ESC![38;2;217;119;6m!ESC![1m"
    set "C_ERR=!ESC![38;2;220;38;38m!ESC![1m"
    set "C_INFO=!ESC![38;2;37;99;235m"
    set "C_DIM=!ESC![38;2;156;163;175m"
    color 0F
) else (
    set "C_RESET="
    set "C_NAVY="
    set "C_TEXT="
    set "C_TITLE="
    set "C_NUM="
    set "C_KEY="
    set "C_OK="
    set "C_WARN="
    set "C_ERR="
    set "C_INFO="
    set "C_DIM="
    color 0F
)
title DeepRAG v2.9 控制台

call :HEADER "DeepRAG v2.9 控制台" "Agentic RAG 知识库 · 个人项目"

REM ===== 环境检查 =====
if not exist "app.py" (
    call :BOX_ERROR "未找到 app.py" "请确认在 deep-rag 根目录下运行此脚本"
    pause
    exit /b 1
)
call :STATUS OK "目录检查通过 - 已找到 app.py"

python --version >nul 2>&1
if errorlevel 1 (
    call :BOX_ERROR "未找到 Python" "请先安装 Python 并添加到 PATH"
    pause
    exit /b 1
)
for /f "tokens=*" %%i in ('python --version 2^>^&1') do set "PYVER=%%i"
call :STATUS OK "Python 检测通过 - !PYVER!"

if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
    call :STATUS OK "已激活虚拟环境 (.venv)"
) else if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
    call :STATUS OK "已激活虚拟环境 (venv)"
) else (
    call :STATUS WARN "未找到虚拟环境，使用系统 Python"
)
echo.

REM ===== 主菜单 =====
:MENU
cls
call :HEADER "DeepRAG v2.9 多功能菜单" "Agentic RAG 知识库 · 个人项目"
echo   !C_DIM!┌──────────────────────────────────────────────┐!C_RESET!
echo   !C_DIM!│!C_RESET! !C_NUM![1]!C_RESET!  启动所有服务      !C_DIM!Qdrant + Streamlit!C_RESET!        !C_DIM!│!C_RESET!
echo   !C_DIM!│!C_RESET! !C_NUM![2]!C_RESET!  构建知识库                              !C_DIM!│!C_RESET!
echo   !C_DIM!│!C_RESET! !C_NUM![3]!C_RESET!  运行测试                                !C_DIM!│!C_RESET!
echo   !C_DIM!│!C_RESET! !C_NUM![4]!C_RESET!  部署种子数据      !C_DIM!Qdrant Cloud!C_RESET!           !C_DIM!│!C_RESET!
echo   !C_DIM!│!C_RESET! !C_NUM![5]!C_RESET!  退出                                    !C_DIM!│!C_RESET!
echo   !C_DIM!└──────────────────────────────────────────────┘!C_RESET!
echo.
set "choice="
set /p "choice=请选择操作 !C_KEY![1-5]!C_RESET!: "
if "!choice!"=="1" goto START_SERVICES
if "!choice!"=="2" goto BUILD_KB
if "!choice!"=="3" goto RUN_TESTS
if "!choice!"=="4" goto SEED_QDRANT
if "!choice!"=="5" goto EXIT_MENU
call :STATUS WARN "无效输入，请选择 1-5 之间的数字"
timeout /t 2 >nul
goto :MENU

REM ===== [1] 启动所有服务 =====
:START_SERVICES
cls
call :HEADER "[1] 启动所有服务" "Qdrant + Streamlit"

set "QDRANT_RUNNING=0"
netstat -ano | findstr ":6333 " | findstr "LISTENING" >nul 2>&1
if errorlevel 1 (
    call :STATUS OK "端口 6333 空闲 - 准备启动 Qdrant 服务器"
) else (
    set "QDRANT_RUNNING=1"
    call :STATUS WARN "端口 6333 已被占用 - Qdrant 可能已在运行"
)

set "STREAMLIT_RUNNING=0"
netstat -ano | findstr ":8501 " | findstr "LISTENING" >nul 2>&1
if errorlevel 1 (
    call :STATUS OK "端口 8501 空闲 - 准备启动 Streamlit 应用"
) else (
    set "STREAMLIT_RUNNING=1"
    call :STATUS WARN "端口 8501 已被占用 - Streamlit 可能已在运行"
)
echo.

if "!QDRANT_RUNNING!"=="1" goto :STREAMLIT_START

call :STATUS INFO "正在启动向量数据库服务器..."
if not exist ".qdrant" goto :TRY_CHROMA
where qdrant >nul 2>&1
if errorlevel 1 goto :QDRANT_NOT_FOUND
start "Qdrant Server" cmd /k qdrant --config-dir .qdrant
call :STATUS OK "Qdrant 服务器已在新窗口启动 (端口 6333)"
timeout /t 3 >nul
goto :STREAMLIT_START

:TRY_CHROMA
where chroma >nul 2>&1
if errorlevel 1 goto :NO_VECTOR_DB
start "ChromaDB Server" cmd /k chroma run --path chroma_data --port 8000
call :STATUS OK "ChromaDB 服务器已在新窗口启动 (端口 8000)"
timeout /t 3 >nul
goto :STREAMLIT_START

:QDRANT_NOT_FOUND
call :STATUS ERROR "未找到 qdrant 命令，请先安装 Qdrant"
goto :STREAMLIT_START

:NO_VECTOR_DB
call :STATUS ERROR "未找到 qdrant 或 chroma 命令，请先安装向量数据库"

:STREAMLIT_START
echo.
if "!STREAMLIT_RUNNING!"=="1" (
    call :STATUS INFO "Streamlit 应用已在运行，跳过启动"
    goto :SERVICES_DONE
)
call :STATUS INFO "正在启动 Streamlit 应用..."
start "Streamlit App" cmd /k streamlit run app.py
call :STATUS OK "Streamlit 应用已在新窗口启动"
call :STATUS INFO "浏览器访问: !C_KEY!http://localhost:8501!C_RESET!"

:SERVICES_DONE
echo.
call :STATUS OK "服务启动流程完成"
echo.
pause
goto :MENU

REM ===== [2] 构建知识库 =====
:BUILD_KB
cls
call :HEADER "[2] 构建知识库" "python scripts/build_all_projects_qdrant.py"
echo.
call :STATUS INFO "正在执行: python scripts/build_all_projects_qdrant.py"
echo.
python scripts/build_all_projects_qdrant.py
if errorlevel 1 (
    echo.
    call :STATUS ERROR "构建知识库失败! 请检查上方错误信息"
) else (
    echo.
    call :STATUS OK "知识库构建完成"
)
echo.
pause
goto :MENU

REM ===== [3] 运行测试 =====
:RUN_TESTS
cls
call :HEADER "[3] 运行测试" "python scripts/run_pyramid_tests.py --level all"
echo.
call :STATUS INFO "正在执行: python scripts/run_pyramid_tests.py --level all"
echo.
python scripts/run_pyramid_tests.py --level all
if errorlevel 1 (
    echo.
    call :STATUS ERROR "测试运行失败! 请检查上方错误信息"
) else (
    echo.
    call :STATUS OK "所有测试运行完成"
)
echo.
pause
goto :MENU

REM ===== [4] 部署种子数据到 Qdrant Cloud =====
:SEED_QDRANT
cls
call :HEADER "[4] 部署种子数据到 Qdrant Cloud" "python scripts/seed_qdrant_cloud.py"
echo.
call :STATUS INFO "正在执行: python scripts/seed_qdrant_cloud.py"
call :STATUS WARN "此操作需要配置 QDRANT_CLOUD_URL 和 QDRANT_CLOUD_KEY 环境变量"
echo.
python scripts/seed_qdrant_cloud.py
if errorlevel 1 (
    echo.
    call :STATUS ERROR "种子数据部署失败! 请检查上方错误信息"
) else (
    echo.
    call :STATUS OK "种子数据部署完成"
)
echo.
pause
goto :MENU

REM ===== [5] 退出 =====
:EXIT_MENU
cls
call :HEADER "感谢使用 DeepRAG v2.9" "再见!"
timeout /t 2 >nul
exit /b 0

REM ================================================================
REM  绘制子程序
REM ================================================================

:HEADER
REM %1 = 标题, %2 = 副标（navy 顶栏风格，对齐交互原型）
echo.
echo   !C_NAVY!                                                        !C_RESET!
echo   !C_NAVY!   %~1!C_RESET!
echo   !C_NAVY!   %~2!C_RESET!
echo   !C_NAVY!                                                        !C_RESET!
echo.
goto :eof

:STATUS
REM %1 = OK/WARN/ERROR/INFO, %2 = 文本
if "%~1"=="OK"   echo   !C_OK![OK]!C_RESET!  %~2
if "%~1"=="WARN" echo   !C_WARN![WARN]!C_RESET!  %~2
if "%~1"=="ERROR" echo   !C_ERR![ERROR]!C_RESET!  %~2
if "%~1"=="INFO" echo   !C_INFO![INFO]!C_RESET!  %~2
goto :eof

:BOX_ERROR
REM %1/%2 = 错误标题/详情（红框）
echo.
echo   !C_DIM!┌──────────────────────────────────────────────┐!C_RESET!
echo   !C_ERR!│ ERROR: %~1!C_RESET!
echo   !C_ERR!│        %~2!C_RESET!
echo   !C_DIM!└──────────────────────────────────────────────┘!C_RESET!
echo.
goto :eof
