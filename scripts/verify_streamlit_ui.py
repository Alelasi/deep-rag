#!/usr/bin/env python3
"""
DeepRAG Streamlit UI 自动化截图/断言测试。

用法：
    python scripts/verify_streamlit_ui.py [--auth-key KEY] [--screenshot-dir DIR] [--keep-alive]

功能：
- 按需启动本地 Qdrant（独立临时 storage，不污染 qdrant_storage）
- 按需启动 Streamlit（默认 passthrough；传 --auth-key 则验证登录页）
- 用 agent-browser 自动截图、抓取 accessibility snapshot
- 断言关键元素可见：主标题、向量DB 标签页、Qdrant 连接状态（不含"未连接"）

退出码：
    0 = 全部断言通过
    1 = 有断言失败或服务启动失败

────────────────────────────────────────────────────────────────────
设计要点
────────────────────────────────────────────────────────────────────
1) **用独立临时 storage 起 Qdrant**
   这一点是刻意的、也是最重要的：如果直接连开发用的 qdrant_storage，
   测试过程（尤其带写入的用例）会污染真实数据。用临时目录意味着
   跑测试不会动到任何既有知识库，可以放心反复运行。

2) **按需启动、--keep-alive 可控**
   默认跑完就关（临时 Qdrant + Streamlit 一起收），适合 CI 一次性跑；
   加 --keep-alive 则保留服务，方便人工接着看页面。

3) **断言用 accessibility snapshot 而非像素比对**
   像素比对对字体渲染、主题差异极度敏感，一换机器就红。改成断言
   "关键文本/控件在无障碍树里可见"，跨环境稳定得多。

4) **stdout 强制行缓冲**（见文件下方 reconfigure）
   被非 TTY 调用时（CI 日志重定向）默认是块缓冲，进程结束前看不到任何
   输出。一旦卡住，日志里就是一片空白，无法判断是启动失败还是断言挂起。
    强制行缓冲 + write_through 保证每条输出即时可见。

⚠️ 本脚本需要浏览器自动化可用（agent-browser）。环境不具备时会在
   启动阶段失败并返回 1，属于环境问题而非 UI 缺陷。
"""

from __future__ import annotations

import argparse
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

# 避免从非 TTY 调用时输出缓冲导致"空输出"误判
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(line_buffering=True, write_through=True)
    sys.stderr.reconfigure(line_buffering=True, write_through=True)

# 兜底：所有 print 默认 flush，确保长时间静默的 agent-browser 操作也不会被调用方误判
_orig_print = __builtins__.print if isinstance(__builtins__, dict) else __builtins__.print

def _print(*args, **kwargs):
    kwargs.setdefault("flush", True)
    return _orig_print(*args, **kwargs)

if isinstance(__builtins__, dict):
    __builtins__["print"] = _print
else:
    __builtins__.print = _print

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SCREENSHOT_DIR = PROJECT_ROOT / "temp" / "ui_test"
QDRANT_PORT = 6333
STREAMLIT_PORT = 8501
STREAMLIT_URL = f"http://localhost:{STREAMLIT_PORT}"


def node_exe() -> Path:
    """定位 node 可执行文件：优先用受管环境的版本，缺失则退回 PATH 里的 node。

    ⚠️ 受管路径的用户名部分已改为 Path.home() 动态拼接，版本号固定 22.22.2。
    换机器会自动适配用户名；升级 Node 后版本目录失效时有 PATH 兜底，不会直接崩，
    只会在 PATH 里也没有 node 时才失败。
    """
    managed = Path.home() / ".workbuddy/binaries/node/versions/22.22.2/node.exe"
    return managed if managed.exists() else Path("node")


def agent_browser_js() -> Path:
    """浏览器自动化脚本（agent-browser）的路径。

    用户名部分用 Path.home() 动态拼接，换机器自动适配；
    脚本不存在时会在启动阶段报错。
    """
    return Path.home() / ".workbuddy/binaries/node/workspace/node_modules/agent-browser/bin/agent-browser.js"


def venv_python() -> Path:
    """项目虚拟环境的 Python 解释器（Streamlit 要用它启动）。"""
    return PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"


def qdrant_exe() -> Path:
    """随项目分发的 qdrant 可执行文件（bin/qdrant.exe）。

    用项目内的副本而不是全局安装的 qdrant，是为了保证版本一致——
    不同版本的 Qdrant 存储格式可能不兼容。
    """
    return PROJECT_ROOT / "bin" / "qdrant.exe"


def is_port_open(port: int, host: str = "127.0.0.1", timeout: float = 1.0) -> bool:
    """探测端口是否可连接（超时 1 秒）。

    这是"端口已被占用/已就绪"的统一判据：连得上说明有服务在听。
    用真正的 TCP 连接而不是解析 netstat 输出——后者在不同系统上格式不一，
    且容易把 TIME_WAIT 状态的残留连接误判成活跃服务。
    """
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def wait_for_port(port: int, timeout: float = 60.0) -> bool:
    """轮询等待端口就绪，每 0.5 秒探一次，直到超时。

    超时后**再探最后一次**并返回其结果（而不是直接返回 False）：
    服务可能恰好在超时的那一刻起来了，多探一次能避免这种边界上的假阴性。
    """
    deadline = time.time() + timeout
    while time.time() < deadline:
        if is_port_open(port):
            return True
        time.sleep(0.5)
    return is_port_open(port)


def run_agent_browser(
    *commands: str, timeout: float = 60.0, check: bool = True
) -> subprocess.CompletedProcess:
    """调用 agent-browser CLI；stdout/stderr 写入临时文件，避免大 snapshot 撑爆 pipe buffer 死锁。"""
    cmd = [str(node_exe()), str(agent_browser_js()), *commands]
    with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stdout_f, tempfile.TemporaryFile(
        mode="w+t", encoding="utf-8"
    ) as stderr_f:
        proc = subprocess.run(cmd, stdout=stdout_f, stderr=stderr_f, timeout=timeout, check=False)
        stdout_f.seek(0)
        stderr_f.seek(0)
        stdout_text = stdout_f.read()
        stderr_text = stderr_f.read()

    cp = subprocess.CompletedProcess(
        args=cmd, returncode=proc.returncode, stdout=stdout_text, stderr=stderr_text
    )
    if check and cp.returncode != 0:
        raise subprocess.CalledProcessError(
            cp.returncode, cmd, output=stdout_text, stderr=stderr_text
        )
    return cp


def start_qdrant(storage_dir: Path) -> subprocess.Popen:
    """用**指定目录**作为 storage 启动 Qdrant，返回进程句柄。

    关键在 QDRANT__STORAGE__STORAGE_PATH 这个环境变量：它让本次启动
    使用调用方给的临时目录，而不是默认的 qdrant_storage。
    这正是"测试不污染真实知识库"的实现方式——务必不要改成默认路径。

    注意这是**另起一个 Qdrant 进程**。如果本机已经有一个 Qdrant 占着
    6333 端口，这里会启动失败（端口冲突）。调用方应先探测端口再决定。
    """
    env = os.environ.copy()
    env["QDRANT__STORAGE__STORAGE_PATH"] = str(storage_dir)
    proc = subprocess.Popen(
        [str(qdrant_exe())],
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    if not wait_for_port(QDRANT_PORT, timeout=60):
        proc.kill()
        raise RuntimeError("Qdrant 未能在 60s 内在端口 6333 启动")
    return proc


def start_streamlit(api_key: Optional[str] = None) -> subprocess.Popen:
    """启动 Streamlit 应用，返回进程句柄。

    api_key 的三种语义要分清：
        传了字符串  → 设进 DEEP_RAG_API_KEY，用于验证**登录页**流程
        None        → 设为**空串**，走 passthrough（免登录）模式
        不设这个变量 → 会读到 shell 里可能存在的密钥，导致测试意外跳到登录页

    所以这里对 None 的处理是**显式清空**而不是"不设置"——后者会让
    环境里的残留密钥渗透进来，把免登录测试变成登录页测试。
    """
    env = os.environ.copy()
    if api_key is not None:
        env["DEEP_RAG_API_KEY"] = api_key
    else:
        # 测试默认用 passthrough 模式；如 shell 里已有密钥，强制清空避免跳到登录页
        env["DEEP_RAG_API_KEY"] = ""
    cmd = [
        str(venv_python()),
        "-m",
        "streamlit",
        "run",
        "app.py",
        "--server.port=8501",
        "--server.address=0.0.0.0",
        "--server.headless=true",
    ]
    proc = subprocess.Popen(
        cmd,
        cwd=PROJECT_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
    )
    if not wait_for_port(STREAMLIT_PORT, timeout=90):
        proc.kill()
        raise RuntimeError("Streamlit 未能在 90s 内在端口 8501 启动")
    # 再等 5 秒让 Streamlit 完成首屏初始化（首次 import 较重，避免 agent-browser 抓到 loading 状态）
    time.sleep(5)
    return proc


def kill_process(proc: subprocess.Popen) -> None:
    """强制结束进程及其子进程树（taskkill /F /T）。

    /T 是必需的：Streamlit 和 Qdrant 都会派生子进程，只杀父进程会留下
    孤儿进程继续占着端口，导致下一次运行"端口被占用"。
    先 poll() 判断是否还活着，已退出就不必杀（也避免 PID 被复用后误杀）。
    """
    if proc.poll() is None:
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
            )
        except Exception:
            pass
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        pass


def _dump_output(proc: Optional[subprocess.Popen], label: str) -> None:
    if proc is None:
        return
    try:
        out, _ = proc.communicate(timeout=2)
        if out:
            print(f"\n--- {label} 输出 ---")
            print(out[-2000:])
    except Exception:
        pass


def _save_snapshot(text: str, path: Path) -> None:
    path.write_text(text, encoding="utf-8")


def verify_main_ui(snapshot_path: Path, screenshot_path: Path) -> dict[str, bool]:
    run_agent_browser("open", STREAMLIT_URL)
    run_agent_browser("wait", "10000")
    result = run_agent_browser("snapshot")
    _save_snapshot(result.stdout, snapshot_path)
    run_agent_browser("screenshot", str(screenshot_path))

    return {
        "主标题 DeepRAG v2.9 可见": "DeepRAG v2.9" in result.stdout,
        "向量DB 标签页可见": "🗄️ 向量DB" in result.stdout,
        "页面未出现未连接错误": "未连接" not in result.stdout,
    }


def verify_vector_db_tab(snapshot_path: Path, screenshot_path: Path) -> dict[str, bool]:
    run_agent_browser("find", "role", "tab", "click", "--name", "🗄️ 向量DB")
    run_agent_browser("wait", "2000")
    result = run_agent_browser("snapshot")
    _save_snapshot(result.stdout, snapshot_path)
    run_agent_browser("screenshot", str(screenshot_path))

    return {
        "向量DB 标签已选中": "selected" in result.stdout and "🗄️ 向量DB" in result.stdout,
        "Qdrant 已连接（无未连接字样）": "Qdrant" in result.stdout and "未连接" not in result.stdout,
    }


def verify_auth_gate(snapshot_path: Path, screenshot_path: Path) -> dict[str, bool]:
    run_agent_browser("open", STREAMLIT_URL)
    run_agent_browser("wait", "8000")
    result = run_agent_browser("snapshot")
    _save_snapshot(result.stdout, snapshot_path)
    run_agent_browser("screenshot", str(screenshot_path))

    return {
        "登录页标题可见": "🔐 DeepRAG 访问控制" in result.stdout,
        "API Key 输入框可见": "API Key" in result.stdout,
        "登录按钮可见": "登录" in result.stdout,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="DeepRAG Streamlit UI 自动化验证")
    parser.add_argument("--screenshot-dir", type=Path, default=DEFAULT_SCREENSHOT_DIR)
    parser.add_argument("--auth-key", help="测试鉴权登录页时传入的 API Key；不传则验证 passthrough 主界面")
    parser.add_argument("--keep-alive", action="store_true", help="测试结束后不关闭本次启动的服务")
    parser.add_argument(
        "--use-existing-services",
        action="store_true",
        help="不启动新服务，复用已在运行的 Qdrant/Streamlit",
    )
    args = parser.parse_args()

    if not node_exe().exists():
        print("❌ 未找到 Node.js，无法运行 agent-browser", file=sys.stderr)
        return 1
    if not agent_browser_js().exists():
        print("❌ 未找到 agent-browser JS 入口，无法运行 UI 测试", file=sys.stderr)
        return 1
    if not venv_python().exists():
        print("❌ 未找到项目虚拟环境 (.venv/Scripts/python.exe)", file=sys.stderr)
        return 1

    screenshot_dir: Path = args.screenshot_dir
    screenshot_dir.mkdir(parents=True, exist_ok=True)

    qdrant_proc: Optional[subprocess.Popen] = None
    streamlit_proc: Optional[subprocess.Popen] = None
    temp_storage: Optional[Path] = None
    exit_code = 0

    try:
        if not args.use_existing_services:
            print("▶ 检查/启动 Qdrant...")
            if not is_port_open(QDRANT_PORT):
                temp_storage = Path(tempfile.mkdtemp(prefix="qdrant_test_", dir=PROJECT_ROOT))
                qdrant_proc = start_qdrant(temp_storage)
                print(f"  ✓ Qdrant 已启动（临时 storage: {temp_storage.name}）")
            else:
                print("  ✓ Qdrant 已在运行（6333）")

            print("▶ 检查/启动 Streamlit...")
            if not is_port_open(STREAMLIT_PORT):
                streamlit_proc = start_streamlit(api_key=args.auth_key)
                print("  ✓ Streamlit 已启动（8501）")
            else:
                print("  ✓ Streamlit 已在运行（8501）；如需要测试鉴权，请先停掉当前实例再传 --auth-key")

        print("▶ 开始 UI 断言与截图...")
        all_pass = True

        if args.auth_key:
            checks = verify_auth_gate(
                screenshot_dir / "auth_snapshot.txt",
                screenshot_dir / "auth.png",
            )
        else:
            checks_main = verify_main_ui(
                screenshot_dir / "main_snapshot.txt",
                screenshot_dir / "main.png",
            )
            checks_vector = verify_vector_db_tab(
                screenshot_dir / "vector_db_snapshot.txt",
                screenshot_dir / "vector_db.png",
            )
            checks = {**checks_main, **checks_vector}

        for label, ok in checks.items():
            print(f"  {'✓' if ok else '✗'} {label}")
        all_pass = all_pass and all(checks.values())

        if not all_pass:
            exit_code = 1
            print("\n❌ 部分 UI 断言未通过")
        else:
            print("\n✅ 全部 UI 断言通过")

        print(f"📸 截图与快照已保存到: {screenshot_dir}")

    except Exception as e:
        print(f"\n❌ 测试失败: {e}", file=sys.stderr)
        _dump_output(qdrant_proc, "Qdrant")
        _dump_output(streamlit_proc, "Streamlit")
        exit_code = 1
    finally:
        run_agent_browser("close", "--all", check=False)
        if not args.keep_alive:
            if streamlit_proc:
                print("▶ 关闭 Streamlit...")
                kill_process(streamlit_proc)
            if qdrant_proc:
                print("▶ 关闭 Qdrant...")
                kill_process(qdrant_proc)
            if temp_storage and temp_storage.exists():
                shutil.rmtree(temp_storage, ignore_errors=True)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
