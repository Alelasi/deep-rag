"""
Streamlit 前端 UI 自动化截图/断言测试（pytest 包装器）。

运行方式：
    pytest tests/test_streamlit_ui.py -v -m ui
    pytest tests/test_streamlit_ui.py -v -m ui --runslow

环境要求：
- agent-browser 已安装（默认路径见 scripts/verify_streamlit_ui.py）
- 项目虚拟环境 (.venv) 可用
- 可选：export STREAMLIT_UI_AUTH_KEY=your-key 以同时验证鉴权登录页

说明：
本测试默认会启动独立的 Qdrant（临时 storage）和 Streamlit，测试结束后自动关闭。
如希望复用已在运行的服务，可设置环境变量 STREAMLIT_UI_USE_EXISTING=1。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VERIFY_SCRIPT = PROJECT_ROOT / "scripts" / "verify_streamlit_ui.py"
NODE_EXE = Path.home() / ".workbuddy/binaries/node/versions/22.22.2/node.exe"
AGENT_BROWSER_JS = Path(
    Path.home() / ".workbuddy/binaries/node/workspace/node_modules/agent-browser/bin/agent-browser.js"
)


pytestmark = [pytest.mark.L3, pytest.mark.ui, pytest.mark.slow]


def _agent_browser_available() -> bool:
    return NODE_EXE.exists() and AGENT_BROWSER_JS.exists()


def _run_verify(extra_args: list[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(VERIFY_SCRIPT), *extra_args]
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=300,
    )


@pytest.mark.skipif(not _agent_browser_available(), reason="agent-browser 未安装")
@pytest.mark.skipif(
    not (PROJECT_ROOT / ".venv" / "Scripts" / "python.exe").exists(),
    reason="项目虚拟环境不存在",
)
def test_streamlit_ui_passthrough() -> None:
    """验证无鉴权时 Streamlit 主界面与向量DB标签页渲染正常。"""
    args: list[str] = ["--screenshot-dir", str(PROJECT_ROOT / "temp" / "ui_test_passthrough")]
    if os.environ.get("STREAMLIT_UI_USE_EXISTING"):
        args.append("--use-existing-services")

    result = _run_verify(args)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
    assert result.returncode == 0, "Streamlit UI passthrough 模式自动化验证失败"


@pytest.mark.skipif(not _agent_browser_available(), reason="agent-browser 未安装")
@pytest.mark.skipif(
    not (PROJECT_ROOT / ".venv" / "Scripts" / "python.exe").exists(),
    reason="项目虚拟环境不存在",
)
def test_streamlit_ui_auth_gate() -> None:
    """验证设置 DEEP_RAG_API_KEY 后 Streamlit 显示登录门禁。"""
    auth_key = os.environ.get("STREAMLIT_UI_AUTH_KEY")
    if not auth_key:
        pytest.skip("未设置环境变量 STREAMLIT_UI_AUTH_KEY，跳过鉴权页测试")

    screenshot_dir = PROJECT_ROOT / "temp" / "ui_test_auth"
    if screenshot_dir.exists():
        shutil.rmtree(screenshot_dir, ignore_errors=True)

    args = [
        "--auth-key",
        auth_key,
        "--screenshot-dir",
        str(screenshot_dir),
    ]
    result = _run_verify(args)
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr, file=sys.stderr)
    assert result.returncode == 0, "Streamlit UI 鉴权登录页自动化验证失败"
