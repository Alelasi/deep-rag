"""DeepRAG Git 交互式助手（避免 Windows cmd.exe 解析 UTF-8 中文批处理的乱码与括号截断问题）。"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SENSITIVE_RE = re.compile(
    r"(\.env$|\.env\.|credentials|secret|_key|settings\.local\.json)",
    re.IGNORECASE,
)


def _run(args: list[str], *, check: bool = False, timeout: int = 120) -> int:
    proc = subprocess.run(["git", "--no-pager", *args], cwd=str(ROOT), timeout=timeout)
    if check and proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} exited with {proc.returncode}")
    return proc.returncode


def _capture(args: list[str], timeout: int = 60) -> str:
    proc = subprocess.run(
        ["git", "--no-pager", *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return proc.stdout.strip()


def _pause(msg: str = "按回车键返回主菜单...") -> None:
    try:
        input(f"\n{msg}")
    except EOFError:
        pass


def _check_sensitive() -> bool:
    porcelain = _capture(["status", "--porcelain"])
    hits = [line for line in porcelain.splitlines() if SENSITIVE_RE.search(line)]
    if not hits:
        return True
    print("\n[警告] 检测到疑似敏感文件:")
    for h in hits:
        print("  ", h)
    ans = input("仍要继续暂存并检查提交吗？输入 YES 继续: ").strip()
    return ans.upper() == "YES"


def _do_commit(*, also_push: bool) -> None:
    print("\n--- 当前变更预览 ---")
    _run(["status", "-s"])
    if not _capture(["status", "--porcelain"]):
        print("[提示] 当前工作区无未提交改动。")
        if also_push:
            _do_push(ask_confirm=True)
        else:
            _pause()
        return

    if not _check_sensitive():
        print("[已取消] 未执行暂存或提交。")
        _pause()
        return

    msg = input(
        "\n请输入提交说明 (直接回车默认 'chore: update deep-rag', 输入 q 取消): "
    ).strip()
    if msg.lower() == "q":
        print("[已取消]")
        _pause()
        return
    if not msg:
        msg = "chore: update deep-rag"

    if _run(["add", "-A"]) != 0:
        print("[错误] git add 失败。")
        _pause()
        return

    print("\n--- 暂存区统计 ---")
    _run(["diff", "--cached", "--stat"])
    confirm = (
        input(
            "\n确认提交" + ("并推送到远程" if also_push else "") + "？(Y/N，默认 Y): "
        )
        .strip()
        .lower()
    )
    if confirm not in ("", "y", "yes"):
        print("[提示] 已取消提交；改动保留在暂存区。")
        _pause()
        return

    if _run(["commit", "-m", msg]) != 0:
        print("[错误] git commit 失败。")
        _pause()
        return

    if also_push:
        _do_push(ask_confirm=False)
    else:
        _pause()


def _do_push(*, ask_confirm: bool = True) -> None:
    branch = _capture(["branch", "--show-current"]) or "main"
    print(f"\n当前将推送分支: {branch}")
    ahead = _capture(["log", "--oneline", "@{u}..HEAD"])
    if ahead:
        print("待推送提交:")
        print(ahead)
    else:
        print("[提示] 无待推送本地提交或尚未绑定上游分支。")

    if ask_confirm:
        confirm = (
            input("确认执行普通推送 git push（禁用 --force）？(Y/N，默认 Y): ")
            .strip()
            .lower()
        )
        if confirm not in ("", "y", "yes"):
            print("[已取消]")
            _pause()
            return

    rc = _run(["push", "-u", "origin", branch])
    if rc == 0:
        print("\n[完成] 推送成功。")
    else:
        print("\n[错误] 推送失败，请检查网络、代理或 GitHub 凭据。")
    _pause()


def main() -> int:
    os.chdir(ROOT)
    reconf = getattr(sys.stdout, "reconfigure", None)
    if callable(reconf):
        reconf(encoding="utf-8", errors="replace")

    if not _capture(["rev-parse", "--show-toplevel"]):
        print("[错误] 当前目录不是有效的 Git 仓库。")
        _pause("按回车键退出...")
        return 1

    while True:
        branch = _capture(["branch", "--show-current"]) or "HEAD"
        print("\n" + "=" * 60)
        print("  DeepRAG Git 常用操作助手")
        print(f"  仓库: {ROOT}")
        print(f"  分支: {branch}")
        print("=" * 60)
        print("  [1] 查看状态与改动摘要 (status + diff --stat)")
        print("  [2] 查看最近 10 条提交日志 (log)")
        print("  [3] 一键暂存 + 提交 + 推送远程 (推荐)")
        print("  [4] 仅暂存并提交本地 (不推送)")
        print("  [5] 仅推送已有本地提交到远程 (禁用 --force)")
        print("  [6] 拉取远程最新提交 (pull --ff-only)")
        print("  [7] 提交前运行 L1 离线测试")
        print("  [8] 导出当前改动补丁备份 (git diff)")
        print("  [0] 退出")
        print("=" * 60)
        try:
            choice = input("请选择操作编号 [0-8]: ").strip()
        except EOFError:
            return 0

        if choice == "1":
            print()
            _run(["status", "-sb"])
            print("\n--- 已跟踪文件改动统计 ---")
            _run(["diff", "--stat"])
            _pause()
        elif choice == "2":
            print()
            _run(["log", "--oneline", "-n", "10", "--decorate"])
            _pause()
        elif choice == "3":
            _do_commit(also_push=True)
        elif choice == "4":
            _do_commit(also_push=False)
        elif choice == "5":
            _do_push(ask_confirm=True)
        elif choice == "6":
            print()
            if _run(["fetch", "--prune"]) == 0:
                if _run(["pull", "--ff-only"]) != 0:
                    print("[提示] 无法快进合并（本地与远程存在分叉），请先手工检查。")
            _pause()
        elif choice == "7":
            print()
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-o",
                    "addopts=",
                    "-m",
                    "L1",
                    "--tb=line",
                    "-W",
                    "ignore",
                    "-r",
                    "s",
                ],
                cwd=str(ROOT),
                timeout=600,
            )
            _pause()
        elif choice == "8":
            temp_dir = ROOT.parent / "temp"
            temp_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            patch_file = temp_dir / f"deeprag_diff_{ts}.patch"
            patch_file.write_text(_capture(["diff", "HEAD"]), encoding="utf-8")
            print(f"\n已导出补丁至: {patch_file}")
            _pause()
        elif choice == "0":
            return 0
        else:
            print("[提示] 无效选项，请输入 0-8。")


if __name__ == "__main__":
    raise SystemExit(main())
