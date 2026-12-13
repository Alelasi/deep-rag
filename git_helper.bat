@echo off
chcp 65001 >nul 2>&1
setlocal enabledelayedexpansion
cd /d "%~dp0"
set "GIT_PAGER="
title DeepRAG Git 助手

where git >nul 2>&1
if errorlevel 1 (
    echo [错误] 未检测到 git，请先安装 Git 并加入 PATH。
    set /p "_WAIT=按回车键退出..."
    exit /b 1
)

for /f "delims=" %%R in ('git rev-parse --show-toplevel 2^>nul') do set "REPO_ROOT=%%R"
if not defined REPO_ROOT (
    echo [错误] 当前目录不是有效的 Git 仓库。
    set /p "_WAIT=按回车键退出..."
    exit /b 1
)

:MENU
cls
for /f "delims=" %%B in ('git branch --show-current 2^>nul') do set "CUR_BRANCH=%%B"
if not defined CUR_BRANCH set "CUR_BRANCH=HEAD"
echo ============================================================
echo   DeepRAG Git 常用操作助手
echo   仓库: !REPO_ROOT!
echo   分支: !CUR_BRANCH!
echo ============================================================
echo   [1] 查看状态与改动摘要 (status + diff --stat)
echo   [2] 查看最近 10 条提交日志 (log)
echo   [3] 暂存全部改动并提交 (add -A + commit，含敏感文件检查)
echo   [4] 仅提交已暂存改动 (commit)
echo   [5] 推送当前分支到远程 (push，禁用 --force)
echo   [6] 拉取远程最新提交 (pull --ff-only)
echo   [7] 提交前运行 L1 离线测试
echo   [8] 导出当前改动补丁备份 (git diff)
echo   [0] 退出
echo ============================================================
set "CHOICE="
set /p "CHOICE=请选择操作编号 [0-8]: "

if "!CHOICE!"=="1" goto DO_STATUS
if "!CHOICE!"=="2" goto DO_LOG
if "!CHOICE!"=="3" goto DO_ADD_COMMIT
if "!CHOICE!"=="4" goto DO_COMMIT_STAGED
if "!CHOICE!"=="5" goto DO_PUSH
if "!CHOICE!"=="6" goto DO_PULL
if "!CHOICE!"=="7" goto DO_L1_TEST
if "!CHOICE!"=="8" goto DO_EXPORT_PATCH
if "!CHOICE!"=="0" goto END

echo.
echo [提示] 无效选项，请重新输入。
timeout /t 1 >nul
goto MENU

:DO_STATUS
echo.
git --no-pager status -sb
echo.
echo --- 已跟踪文件改动统计 ---
git --no-pager diff --stat
echo.
set /p "_WAIT=按回车键返回主菜单..."
goto MENU

:DO_LOG
echo.
git --no-pager log --oneline -n 10 --decorate
echo.
set /p "_WAIT=按回车键返回主菜单..."
goto MENU

:DO_ADD_COMMIT
echo.
echo --- 当前变更预览 ---
git --no-pager status -s
echo.
set "SENSITIVE_HIT=0"
for /f "delims=" %%F in ('git --no-pager status --porcelain') do (
    echo %%F | findstr /ri "\.env$ \.env\. credentials secret _key settings\.local\.json" >nul && (
        echo [警告] 发现疑似敏感文件: %%F
        set "SENSITIVE_HIT=1"
    )
)
if "!SENSITIVE_HIT!"=="1" (
    set "GO_ON="
    set /p "GO_ON=检测到疑似敏感文件，仍要继续暂存并检查提交吗？输入 YES 继续: "
    if /i not "!GO_ON!"=="YES" (
        echo [已取消] 未执行暂存或提交。
        set /p "_WAIT=按回车键返回主菜单..."
        goto MENU
    )
)

set "MSG="
set /p "MSG=请输入提交说明 (直接回车取消): "
if not defined MSG (
    echo [已取消] 提交说明为空。
    set /p "_WAIT=按回车键返回主菜单..."
    goto MENU
)

git add -A
if errorlevel 1 (
    echo [错误] git add 失败。
    set /p "_WAIT=按回车键返回主菜单..."
    goto MENU
)
echo.
git --no-pager diff --cached --stat
echo.
set "CONFIRM="
set /p "CONFIRM=确认提交以上内容？(Y/N): "
if /i not "!CONFIRM!"=="Y" (
    echo [提示] 已取消提交；改动仍留在暂存区。
    set /p "_WAIT=按回车键返回主菜单..."
    goto MENU
)
git commit -m "!MSG!"
echo.
set /p "_WAIT=按回车键返回主菜单..."
goto MENU

:DO_COMMIT_STAGED
echo.
git --no-pager diff --cached --stat
echo.
set "MSG="
set /p "MSG=请输入提交说明 (直接回车取消): "
if not defined MSG (
    echo [已取消] 提交说明为空。
    set /p "_WAIT=按回车键返回主菜单..."
    goto MENU
)
git commit -m "!MSG!"
echo.
set /p "_WAIT=按回车键返回主菜单..."
goto MENU

:DO_PUSH
echo.
for /f "delims=" %%B in ('git branch --show-current 2^>nul') do set "CUR_BRANCH=%%B"
echo 当前将推送分支: !CUR_BRANCH!
git --no-pager log --oneline @{u}..HEAD 2>nul
if errorlevel 1 (
    echo [提示] 当前分支尚未绑定上游分支，将尝试推送到 origin/!CUR_BRANCH!。
)
echo.
set "CONFIRM="
set /p "CONFIRM=确认执行普通推送 git push（不含 --force）？(Y/N): "
if /i not "!CONFIRM!"=="Y" (
    echo [已取消]
    set /p "_WAIT=按回车键返回主菜单..."
    goto MENU
)
git push -u origin !CUR_BRANCH!
echo.
set /p "_WAIT=按回车键返回主菜单..."
goto MENU

:DO_PULL
echo.
git fetch --prune
if errorlevel 1 (
    echo [错误] git fetch 失败，请检查网络或代理。
    set /p "_WAIT=按回车键返回主菜单..."
    goto MENU
)
git pull --ff-only
if errorlevel 1 (
    echo [提示] 无法快进合并（本地与远程存在分叉），请先手工检查分支后再合并。
)
echo.
set /p "_WAIT=按回车键返回主菜单..."
goto MENU

:DO_L1_TEST
echo.
set "PY_CMD=python"
if exist "D:\software\Anaconda3\python.exe" (
    set "PY_CMD=D:\software\Anaconda3\python.exe"
) else if exist "D:\软件\ComfyUI-aki-v1.3\.ext\python.exe" (
    set "PY_CMD=D:\软件\ComfyUI-aki-v1.3\.ext\python.exe"
)
echo 使用解释器: !PY_CMD!
"!PY_CMD!" -m pytest -o addopts="" -m L1 --tb=line -W ignore -r s
echo.
set /p "_WAIT=按回车键返回主菜单..."
goto MENU

:DO_EXPORT_PATCH
echo.
if not exist "..\temp" mkdir "..\temp"
for /f %%T in ('powershell -NoProfile -Command "Get-Date -Format yyyyMMdd_HHmmss"') do set "TS=%%T"
set "PATCH_FILE=..\temp\deeprag_diff_!TS!.patch"
git --no-pager diff HEAD > "!PATCH_FILE!"
echo 已导出补丁至: !PATCH_FILE!
echo.
set /p "_WAIT=按回车键返回主菜单..."
goto MENU

:END
endlocal
exit /b 0
