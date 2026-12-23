"""Pytest 全局配置：CI 环境自动跳过依赖外部服务的测试 + 测试金字塔分层标记

在 GitHub Actions 中，无 ChromaDB/Qdrant/Ollama/LM Studio 等外部服务，
这些测试会无限等待连接，导致 CI 挂死。本文件在 collection 阶段自动跳过它们。

测试金字塔分层：
  L1 — 单元测试（无外部依赖，纯逻辑验证）
  L2 — 集成测试（需要外部服务：Qdrant/Ollama/API）
  L3 — 端到端测试（完整 RAG 管道）
  L4 — 性能基准（响应时间、吞吐量、召回率）
"""

import os

import pytest

# 接口/界面测试不验登录层：关掉网页鉴权，否则每个用例先吃 401，断言全被冲掉。
# 鉴权自己的用例在 tests/test_security.py，会单独打开。
os.environ.setdefault("DEEP_RAG_WEB_AUTH", "off")

# pyarrow 预热：规避 sklearn→pandas→pyarrow 在特定加载顺序下的 Windows access violation。
# 在 pytest 启动早期加载可让其 C 扩展在干净环境下初始化，避免后续崩溃。
try:
    import pyarrow  # noqa: F401
except Exception:
    pass

# CI 环境标记
IN_CI = os.getenv("GITHUB_ACTIONS") == "true" or os.getenv("CI") == "true"


def pytest_configure(config):
    """注册测试金字塔分层标记"""
    config.addinivalue_line("markers", "L1: 单元测试（无外部依赖）")
    config.addinivalue_line("markers", "L2: 集成测试（需要外部服务）")
    config.addinivalue_line("markers", "L3: 端到端测试（完整RAG管道）")
    config.addinivalue_line("markers", "L4: 性能基准（响应时间/吞吐量/召回率）")
    config.addinivalue_line(
        "markers",
        "requires_internet: 测试体直接发 HTTP 请求，离线跑用 -m 'not requires_internet' 排除",
    )
    config.addinivalue_line(
        "markers", "socket_enabled: 显式放行该测试联网（pytest-socket 哨兵）"
    )


# ── L1 禁网哨兵（2026-11-22，pytest-socket 仲裁后固化）────────────────────────
# 仲裁结论：禁网（放行 localhost）跑 L1 = 335 passed, 7 skipped（2026-12-19 实测），
# 零偷连外网依赖。此哨兵把该性质永久化：任何新增 L1 测试若偷连外网，
# 立即失败而不是混进绿层。
# 软导入：未装 pytest-socket 时打印警告并降级禁用哨兵，不再静默失效。
try:
    import pytest_socket as _socket_guard
except ImportError:
    import warnings as _warnings

    _socket_guard = None
    _warnings.warn(
        "pytest-socket 未安装，L1 离线禁网哨兵已降级禁用（pip install pytest-socket）。",
        UserWarning,
        stacklevel=1,
    )


def pytest_runtest_setup(item):
    """L1 测试默认禁外网（放行 localhost），防止偷联网制造假绿。"""
    if _socket_guard is None:
        return
    # 显式标 requires_internet / socket_enabled 的测试留网；只管 L1 层
    if item.get_closest_marker("requires_internet") or item.get_closest_marker(
        "socket_enabled"
    ):
        return
    if item.get_closest_marker("L1") is None:
        return
    # socket_allow_hosts 已通过替换 socket.socket.connect 拦截一切外网连接并放行回环；
    # 不可紧接着再调 disable_socket()，否则后者会用 GuardedSocket 覆写 socket.socket
    # 导致 localhost 白名单失效并引发 SocketBlockedError。
    _socket_guard.socket_allow_hosts(["localhost", "127.0.0.1", "::1"])


def pytest_runtest_teardown(item):
    """恢复 socket，避免影响后续测试与外部服务。"""
    if _socket_guard is not None:
        _socket_guard.enable_socket()


# 真发外网 HTTP 的测试模块（经 grep 逐个核实，只列真调用，不列 mock/注释/import 检查）：
# - test_lm_studio_models: httpx.post/get -> localhost:11434 (L42/L99)
# - test_intent_comparison: httpx.get -> localhost:11434 (L268)
INTERNET_DEPENDENT = {
    "test_lm_studio_models",
    "test_intent_comparison",
}

# 演示模拟套件：数字全为硬编码假设、mock 函数从不调用，文件头 2026-10-01 已自述
# 「不是真实评测」。它不该混入 pytest 绿层凑 passed 数，收集阶段显式跳过。
# 保留文件（警示说明有回归价值），只解除其测试身份。
DEMO_FAKE_GREEN = {"test_quick_validation"}


def chroma_reachable() -> bool:
    """探测 Chroma 服务是否可达（一次性 socket 连接后立即关闭，不影响服务）。

    用于本地判定：未启动 Chroma 时，Chroma 依赖测试应 skip 而非 fail。
    """
    import socket

    host = os.getenv("CHROMA_SERVER_HOST", "localhost")
    port = int(os.getenv("CHROMA_SERVER_PORT", "8000"))
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


def lm_studio_reachable() -> bool:
    """探测 LM Studio 本地服务（默认 1234）。"""
    import socket

    host = os.getenv("LM_STUDIO_HOST", "127.0.0.1")
    port = int(os.getenv("LM_STUDIO_PORT", "1234"))
    try:
        with socket.create_connection((host, port), timeout=1):
            return True
    except OSError:
        return False


# 依赖 LM Studio 本地模型的测试：服务没开时 skip，别拿"连接被拒"当失败
LM_STUDIO_DEPENDENT = {"test_agent_complete"}


# 全局 LLM 配置快照：历史上有用例把 backend 换成 LM Studio 或打开模型路由，
# 后面的真实链路用例就打到了不存在的服务上。每个用例结束恢复原值。
_LLM_CONFIG_KEYS = (
    "LLM_BACKEND",
    "LLM_MODEL",
    "LLM_BASE_URL",
    "LLM_API_KEY",
)


@pytest.fixture(autouse=True)
def _restore_llm_config():
    try:
        import src.config as cfg
    except Exception:
        yield
        return
    snap_cfg = {k: getattr(cfg, k, None) for k in _LLM_CONFIG_KEYS}
    snap_env = {
        k: v
        for k, v in os.environ.items()
        if k in _LLM_CONFIG_KEYS or k.endswith("_API_KEY")
    }
    yield
    for k, v in snap_cfg.items():
        setattr(cfg, k, v)
    # test_v2_4_react 会 pop 掉 ZHIPU_API_KEY 并把 backend 设成 none 来测降级，
    # 不还原的话后面 reload config 的用例就全打空了
    for k in [
        k
        for k in os.environ
        if (k in _LLM_CONFIG_KEYS or k.endswith("_API_KEY")) and k not in snap_env
    ]:
        os.environ.pop(k, None)
    os.environ.update(snap_env)


# 依赖 Chroma HttpClient 的测试（本地无 Chroma 服务时应 skip，而非 fail）
CHROMA_DEPENDENT = {
    "test_ragas",
}


def pytest_collection_modifyitems(config, items):
    """CI 自动跳过需要外部服务的测试模块；
    Chroma 依赖模块在本地无 Chroma 服务时也自动跳过（避免无谓失败）。"""
    skip_external = pytest.mark.skip(reason="无外部服务（Chroma/CI），跳过")

    # 这些测试文件需要真实 ChromaDB/Qdrant/Ollama/LM Studio/数据文件
    external_markers = [
        "test_e2e",
        "test_qdrant_e2e_real",
        "test_lm_studio_models",
        "test_realtime_query",
        "test_full_agent",
        "test_agentic_integration",
        "test_web_fallback",
        "test_web_fallback_free",
        "test_qdrant_stability",
        "test_app_features",
        "test_v2_4_react",
        "test_integration_v2_2",
        "test_agentic_tools",
        "test_agent_router",
        "test_intent_comparison",
        "test_streamlit_ui",
        "test_e2e_benchmark",
        "test_e2e_comprehensive",
        # 注意：test_qdrant_server_integration 与 test_cerebras_real_smoke 自带环境变量闸门
        # （QDRANT_INTEGRATION / RUN_REAL_LLM），且专用 CI job 仍设 GITHUB_ACTIONS=true，不能放进此处。
        # 依赖 Chroma HttpClient 服务（本地/CI 无服务时连接拒绝）
        "test_ragas",
    ]

    chroma_up = chroma_reachable()
    lm_up = lm_studio_reachable()
    for item in items:
        module_name = item.module.__name__.split(".")[-1]
        # 本地没起 LM Studio 时，这些用例连的是 1234，直接 skip
        if module_name in LM_STUDIO_DEPENDENT and not lm_up:
            item.add_marker(
                pytest.mark.skip(reason="LM Studio 未启动（默认 1234），跳过")
            )
            continue
        # 演示模拟套件（数字硬编码）不计入绿层，显式跳过
        if module_name in DEMO_FAKE_GREEN:
            item.add_marker(
                pytest.mark.skip(
                    reason="演示模拟套件，数字为硬编码假设，不计入测试绿层"
                )
            )
            continue
        # 真外网测试统一打 requires_internet 标记，便于 -m 'not requires_internet' 确定性排除
        if module_name in INTERNET_DEPENDENT:
            item.add_marker(pytest.mark.requires_internet)
        if module_name in external_markers:
            if module_name in CHROMA_DEPENDENT:
                # Chroma 依赖：CI 或 本地无 Chroma 服务时跳过
                if IN_CI or not chroma_up:
                    item.add_marker(skip_external)
            elif IN_CI:
                item.add_marker(skip_external)
