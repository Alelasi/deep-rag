# -*- coding: utf-8 -*-
"""DeepRAG 一键中文提交与智能推送工具（供 quick_commit_push.bat 调用）。

为什么不在 .bat 里直接写中文或 `git add -A -- . ":!.env"`：
1. Windows cmd.exe 按字节偏移解析 `.bat`，混写 `chcp 65001` 与 UTF-8 中文容易闪退。
2. Git 在 `.env` 已被 `.gitignore` 忽略时，对显式 pathspec `":!.env"` 会把 `.gitignore`
   命中项当报错返回非零，导致 `git add` 整体失败（2026-12-19 实测复现）。
本脚本改用逐文件过滤方式跳过 `test_rag_results.json` 与敏感文件，只暂存安全改动；
推送时优先绕过代理直推 `origin/main`，直连失败或超时则自动回退使用 `.git/config` 或环境代理重试。
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MSG_FILE = ROOT / "temp" / "pending_commit_msg.txt"

EXCLUDE_EXACT = {"test_rag_results.json"}
SAFE_ALLOWLIST = {".env.example"}
SENSITIVE_RE = re.compile(
    r"(^\.env$|^\.env\.|credentials|secrets?|_cloud_key|settings\.local\.json)",
    re.IGNORECASE,
)


def _git(
    args: list[str],
    *,
    capture: bool = False,
    env: dict[str, str] | None = None,
    timeout: int = 120,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "--no-pager", *args],
        cwd=str(ROOT),
        env=env,
        capture_output=capture,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def _safe_files_to_stage() -> tuple[list[str], list[str]]:
    """从 `git status --porcelain -z` 解析可暂存文件，自动排除敏感与临时结果文件。"""
    proc = _git(["status", "--porcelain", "-z"], capture=True)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.strip() or "git status 失败")
    to_add: list[str] = []
    skipped: list[str] = []
    entries = [e for e in proc.stdout.split("\0") if e]
    i = 0
    while i < len(entries):
        entry = entries[i]
        status = entry[:2]
        path_str = entry[3:]
        # 重命名/拷贝在 -z 模式下后面紧跟旧路径
        if "R" in status or "C" in status:
            i += 1
        i += 1
        norm = path_str.replace("\\", "/")
        name = Path(norm).name
        if norm in EXCLUDE_EXACT or (
            name not in SAFE_ALLOWLIST and SENSITIVE_RE.search(name)
        ):
            skipped.append(norm)
            continue
        to_add.append(norm)
    return to_add, skipped


def _load_default_msg() -> str:
    if MSG_FILE.is_file():
        text = MSG_FILE.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            return text
    return "chore: update deep-rag"


def _push_with_fallback(direct_timeout: int = 35, proxy_timeout: int = 120) -> bool:
    """先清代理直推；若直连超时或失败，自动回退用 .git/config 或环境代理再推一次。"""
    push_env = os.environ.copy()
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        push_env.pop(k, None)
    try:
        push_proc = _git(
            ["-c", "http.proxy=", "-c", "https.proxy=", "push"],
            env=push_env,
            timeout=direct_timeout,
        )
        if push_proc.returncode == 0:
            return True
    except subprocess.TimeoutExpired:
        print("\n[提示] 绕代理直推超时，准备回退代理重试...")

    print("\n[提示] 绕代理直推失败，自动回退使用本地/仓库代理重试推送...")
    try:
        proxy_proc = _git(["push"], env=os.environ.copy(), timeout=proxy_timeout)
        return proxy_proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def main() -> int:
    if any(arg in ("-h", "--help", "--dry-run") for arg in sys.argv[1:]):
        print(
            "用法：python scripts/quick_commit_push.py  （交互确认后暂存、提交并绕代理直推；暂不支持非交互参数）"
        )
        return 0
    os.chdir(ROOT)
    reconf = getattr(sys.stdout, "reconfigure", None)
    if callable(reconf):
        reconf(encoding="utf-8", errors="replace")
    # 切换控制台代码页到 UTF-8，确保中文打印与输入不乱码（在子进程内调用不影响 .bat 解析）
    if os.name == "nt":
        subprocess.run(["cmd", "/c", "chcp 65001 >nul"], check=False, timeout=10)

    print("=" * 60)
    print("  DeepRAG 一键中文提交与直推（直接回车 = 确认执行）")
    print("=" * 60)
    print()

    to_add, skipped = _safe_files_to_stage()
    _git(["status", "-s"])
    if skipped:
        print("\n[已自动跳过] 不纳入提交的文件：", ", ".join(skipped))

    default_msg = _load_default_msg()
    print("\n预设提交说明：")
    print(f"  {default_msg}")
    print()

    try:
        user_input = input(
            "直接按回车 = 暂存+提交+直推（输入新文字可替换说明，输入 q 取消）: "
        ).strip()
    except EOFError:
        print("\n[已取消] 检测到非交互 stdin，拒绝自动提交或推送。")
        return 0

    if user_input.lower() == "q":
        print("\n[已取消] 未做任何提交或推送。")
        return 0

    commit_msg = user_input or default_msg

    if to_add:
        add_proc = _git(["add", "-A", "--", *to_add])
        if add_proc.returncode != 0:
            print("\n[错误] git add 失败，请检查上方提示。")
            return 1
    else:
        print("\n[提示] 工作区没有需要暂存的新改动，检查是否有待推送本地提交...")

    print("\n--- 暂存区变更摘要 ---")
    _git(["diff", "--cached", "--stat"])

    quiet = _git(["diff", "--cached", "--quiet"])
    if quiet.returncode == 0:
        print("\n[提示] 暂存区为空，跳过 commit，仅尝试推送已有本地提交...")
    else:
        cm_proc = _git(["commit", "-m", commit_msg])
        if cm_proc.returncode != 0:
            print("\n[错误] git commit 失败，请检查上方提示。")
            return 1

    print("\n正在绕过本地代理直推到 GitHub origin...")
    if not _push_with_fallback():
        print("\n[错误] 直推与代理回退推送均失败，请检查网络、本地代理或 GitHub 凭据。")
        return 1

    if MSG_FILE.is_file():
        MSG_FILE.unlink()
    print("\n[完成] 已成功提交并推送到 GitHub。")
    try:
        input("\n按回车键关闭窗口...")
    except EOFError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
