"""DeepRAG v2.9 — Streamlit 生产演示界面（6-Tab）

本文件是**表现层**，本身不含业务逻辑：所有问答都委托给 src.pipeline.run，
这里只负责收集输入、渲染结果、管理会话状态。

开头那一串环境变量设置（前 60 行）不是随手写的，每一条都对应一个踩过的坑，
改动前请先读旁边的注释：

    1. KMP_DUPLICATE_LIB_OK —— 绕过 OpenMP 重复加载 libiomp 导致的直接 abort
       （torch 与某些库各带一份 OpenMP 时会撞车）
    2. HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE —— 强制离线加载模型。
       不设的话 transformers 每次启动都去 HuggingFace 探活，
       无网时要白等超时，有网时也白白拖慢启动
    3. no_proxy / NO_PROXY —— 让 localhost 与 127.0.0.1 绕过系统代理。
       否则本机代理会把"连自己"的请求也转发出去，导致连不上本地服务
    4. QDRANT_MODE / HOST / PORT —— 向量库连接参数。
       **刻意不给 QDRANT_PATH 兜底**，原因见第 17-21 行注释
       （一旦兜底就会覆盖正确默认值，把库指到不存在的空目录）
    5. TEMP / TMP / TMPDIR 重定向 —— 规避第三方软件劫持系统 TEMP 后
       引发的偶发 `[Errno 22] Invalid argument`

全局异常钩子（_sys_excepthook / _thread_excepthook）把未捕获异常落盘到
logs/global_errors.log：Streamlit 会吞掉后台线程抛的异常，不落盘就完全查不到。

页面主体（6 个 Tab）在文件后半部分的 main() 里组装，各 Tab 的渲染函数
以 render_ 前缀命名，可按名字直接跳转。
"""
import os
from pathlib import Path

# 项目根 = 本文件所在目录（不写死盘符，便于跨机器 / 跨平台运行）
APP_ROOT = Path(__file__).resolve().parent

# Streamlit Cloud 的 Secrets 只保存在 st.secrets，不会自动注入 os.environ；
# 本项目各处都用 os.getenv 读配置，所以要在第一次读取之前桥接一次
# （下面 QDRANT_* 的 setdefault 也依赖它，桥接晚一步就会被默认值占住）。
try:
    from collections.abc import Mapping as _Mapping
    import streamlit as _st_boot

    def _inject_secrets(obj) -> None:
        if not isinstance(obj, _Mapping):
            return
        for _k, _v in obj.items():
            if isinstance(_v, _Mapping):
                _inject_secrets(_v)
            elif _v is not None and isinstance(_v, (str, int, float, bool)):
                os.environ.setdefault(str(_k), str(_v))

    _inject_secrets(_st_boot.secrets)
except Exception:
    pass

# 演示集群地址写在这里而不是 Secrets：这一行 78 字符，Streamlit 的 Secrets
# 输入框会在粘贴时折行，TOML 要求值与等号同行，一折就整份报 invalid。
# 地址本身不是密钥（无 key 访问一律 401），Secrets 里仍可用同名键覆盖。
os.environ.setdefault(
    'QDRANT_CLOUD_URL',
    'https://f0b57af8-74b3-45c7-bacf-d21f9347724f.us-east4-0.gcp.cloud.qdrant.io:6333',
)

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ['no_proxy'] = 'localhost,127.0.0.1'
os.environ['NO_PROXY'] = 'localhost,127.0.0.1'
# 向量数据库配置：优先读环境变量，本地 Windows 路径仅作 fallback
os.environ.setdefault('QDRANT_MODE', os.getenv('QDRANT_MODE', 'server'))
os.environ.setdefault('QDRANT_HOST', os.getenv('QDRANT_HOST', '127.0.0.1'))
os.environ.setdefault('QDRANT_PORT', os.getenv('QDRANT_PORT', '6333'))
# 注意：不要在这里给 QDRANT_PATH 兜底。
# local(嵌入) 模式的默认数据目录由 src/retrieval/qdrant_client_factory.py 统一推导。
# 在此 setdefault 会覆盖掉那份正确默认值，把库指到不存在的空目录。
# 需要自定义时，请在 .env 显式设置 QDRANT_PATH。
os.environ.setdefault('VECTOR_DB', os.getenv('VECTOR_DB', 'qdrant'))
os.environ.setdefault('OMP_NUM_THREADS', '2')

import sys
import time
import json
import re
import shutil
import tempfile
import threading


# v2.9.x: 规避系统 TEMP 被第三方软件(如 Wondershare CreatorTemp)劫持到异常目录，
# 导致 httpx / tokenizers / torch 等在该目录建临时文件或套接字时偶发
# `[Errno 22] Invalid argument`（表现为查询偶发失败或进程崩溃）。
# 统一把临时目录重定向到项目内的干净目录。
import tempfile as _tempfile
_RUNTIME_TMP = APP_ROOT / "temp" / "runtime_tmp"
try:
    _RUNTIME_TMP.mkdir(parents=True, exist_ok=True)
    # 探针只写不删：删除会触发部分环境的文件守卫 / 杀软实时扫描钩子（实测可卡住
    # 10s 以上甚至拖崩进程），而探针文件仅 2 字节，覆盖写即可，无需清理。
    _probe = _RUNTIME_TMP / ".write_test"
    _probe.write_text("ok", encoding="utf-8")
    _clean_tmp = str(_RUNTIME_TMP)
    os.environ["TMPDIR"] = _clean_tmp
    os.environ["TEMP"] = _clean_tmp
    os.environ["TMP"] = _clean_tmp
    _tempfile.tempdir = None  # 重置 tempfile 缓存，使其重新读取上面的环境变量
except Exception:
    pass



# v2.9.x: 全局未捕获异常落盘（脚本线程 + 库后台线程），便于无头/真机定位偶发崩溃

def _fc_label(metrics: dict) -> str:
    """事实校验的三态标签（2026-09-21 补）。

    原实现是 `""if fact_check_passed else ""` 的二元判断，
    把"没校验成"与"校验通过"合并显示为 。现补第三态：
          已校验且通过
          已校验但未通过
         未校验（confidence<=0，或字段缺失）
    """
    _c = metrics.get("fact_check_confidence", None)
    if _c is None or float(_c) <= 0.0:
        return "未校验"
    return "通过" if metrics.get("fact_check_passed", True) else "未通过"

def _dump_unhandled(kind: str, exc: BaseException, tb_text: str):
    """把一条未捕获异常追加写入 logs/global_errors.log。

    kind 用于区分来源（"main" / "thread:<线程名>"），因为同一个日志文件里
    混着主线程和后台线程的异常，不标来源就分不清是谁炸的。
    写盘失败一律吞掉——异常处理器自己再抛异常，会让原始错误信息彻底丢失。
    """
    try:
        os.makedirs("logs", exist_ok=True)
        with open("logs/global_errors.log", "a", encoding="utf-8") as _gf:
            _gf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} [{kind}] ===\n")
            _gf.write(f"{exc.__class__.__name__}: {exc}\n")
            _gf.write(tb_text + "\n")
    except Exception:
        pass


def _sys_excepthook(exc_type, exc, tb):
    """替代 sys.excepthook：先落盘，再交给原始钩子。

    保留对 _orig_sys_excepthook 的调用是刻意的——不能因为要写日志
    就吃掉默认行为（终端打印、调试器接管等），否则会改变开发时的体验。
    """
    try:
        import traceback as _tb
        _dump_unhandled("main", exc, "".join(_tb.format_exception(exc_type, exc, tb)))
    except Exception:
        pass
    _orig_sys_excepthook(exc_type, exc, tb)


def _thread_excepthook(args):
    """替代 threading.excepthook：把后台线程的异常也落盘。

    为什么必须单独挂这个：线程里未捕获的异常默认只打到 stderr，
    在 Streamlit / 无头环境下 stderr 常被吞掉，导致"查询偶发失败但查无实据"。
    注意这里**不**调用任何原始钩子——threading 默认行为就是打印到 stderr，
    没必要也不容易链式调用。
    """
    # args: (exc_type, exc, tb, thread)
    try:
        import traceback as _tb
        _dump_unhandled(f"thread:{getattr(args.thread, 'name', '?')}",
                        args.exc, "".join(_tb.format_exception(args.exc_type, args.exc, args.tb)))
    except Exception:
        pass


_orig_sys_excepthook = sys.excepthook
sys.excepthook = _sys_excepthook
threading.excepthook = _thread_excepthook


sys.path.insert(0, str(APP_ROOT))

try:
    from src.logging_config import configure_logging, get_logger
    configure_logging()  # 幂等：重复调用不会叠加 handler
except Exception:
    import logging
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
    def get_logger(n):  # type: ignore
        """兜底 logger 工厂：src.logging_config 不可用时退回标准 logging。

        存在的意义：app.py 要保证"日志模块坏了也能起来"——界面起不来比
        日志格式不统一严重得多。签名与 src.logging_config.get_logger 一致，
        所以下面 logger = get_logger(__name__) 不必关心走的是哪条分支。
        """
        return logging.getLogger(n)
logger = get_logger(__name__)

import streamlit as st
import pandas as pd

st.set_page_config(page_title="DeepRAG v2.9.x · 知识问答台", page_icon="◈", layout="wide")


# === Qdrant 向量数据库（缓存首屏轻探活，避免阻塞首屏加载嵌入模型）===
@st.cache_resource
def _check_vector_store():
    """检查向量数据库状态：仅查询集合元信息，不触发嵌入模型冷加载。"""
    try:
        from src.retrieval.qdrant_retriever import list_collection_stats
        stats = list_collection_stats()
        nonempty = [s for s in stats if s.get("points", 0) > 0]
        if nonempty:
            best = max(nonempty, key=lambda x: x["points"])
            logger.info(
                f"[Qdrant] Connected collections={len(stats)} "
                f"best={best['name']} docs={best['points']}"
            )
            return True
        logger.info(f"[Qdrant] Connected collections={len(stats)}")
        return True
    except Exception as e:
        logger.error(f"[Qdrant] Connection failed: {e}")
        return False


_check_vector_store()


# === 前端鉴权闸门（与 API 同源：DEEP_RAG_API_KEY）===
def _require_frontend_auth():
    """若启用鉴权（DEEP_RAG_API_KEY 已配置），要求输入 Key 并通过才渲染主界面。

    - 开发模式（未配置 Key）→ 放行，便于本地无密钥启动。
    - 生产模式 → 显示登录表单，校验通过写入 st.session_state["deeprag_authed"] 并 rerun；
      否则 st.stop() 阻止后续渲染。与 src/security/api_auth 共用校验逻辑（常量时间比较）。
    """
    from src.security.api_auth import is_auth_enabled, verify_api_key
    if not is_auth_enabled():
        return
    if st.session_state.get("deeprag_authed"):
        return
    st.title("DeepRAG 访问控制")
    st.caption("本界面已启用 API Key 鉴权，请输入与后端一致的 DEEP_RAG_API_KEY。")
    with st.form("deeprag_login"):
        key = st.text_input("API Key", type="password", placeholder="DEEP_RAG_API_KEY")
        if st.form_submit_button("登录", type="primary"):
            if verify_api_key(key):
                st.session_state["deeprag_authed"] = True
                st.rerun()
            else:
                st.error("API Key 不正确，请重试。")
    st.stop()


_require_frontend_auth()

st.markdown(
    """
<style>
:root {
  --dr-bg: #0d0f12;
  --dr-surface: rgba(23, 26, 31, 0.78);
  --dr-surface-2: rgba(255, 255, 255, 0.04);
  --dr-ink: #e9e7e1;
  --dr-muted: #a9a59c;
  --dr-faint: #8a867e;
  --dr-line: rgba(255, 255, 255, 0.09);
  --dr-accent: #8cbec2;
  --dr-accent-soft: rgba(140, 190, 194, 0.14);
  --dr-ok: #63d3a4;
  --dr-warn: #e6b565;
  --dr-bad: #e68b8b;
  --dr-sans: -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", system-ui, sans-serif;
  --dr-mono: "JetBrains Mono", "Cascadia Mono", Consolas, "SF Mono", monospace;
}
html, body, .stApp, [data-testid="stAppViewContainer"] {
  font-family: var(--dr-sans) !important;
  color: var(--dr-ink);
}
.stApp {
  background:
    radial-gradient(1100px 560px at 12% -8%, rgba(76, 140, 148, 0.16), transparent 62%),
    radial-gradient(850px 480px at 92% 4%, rgba(120, 90, 160, 0.11), transparent 58%),
    var(--dr-bg) !important;
}
.stApp h1, .stApp h2, .stApp h3, .stApp h4 {
  font-family: var(--dr-sans) !important;
  color: var(--dr-ink) !important;
  letter-spacing: -0.01em;
}
code, pre, [data-testid="stMetricValue"] {
  font-family: var(--dr-mono) !important;
}
/* 统一提示框配色，去掉 Streamlit 默认亮蓝/亮黄/亮红块 */
div[data-testid="stAlert"] {
  background: var(--dr-surface) !important;
  border: 1px solid var(--dr-line) !important;
  border-radius: 12px !important;
  color: var(--dr-muted) !important;
}
div[data-testid="stAlert"] p, div[data-testid="stAlert"] div {
  color: var(--dr-ink) !important;
}
/* 稳定 HTML 指标表，规避部分 Streamlit 云端版本下 Canvas DataFrame 空白框 */
.dr-table-wrap {
  border: 1px solid var(--dr-line);
  border-radius: 12px;
  overflow: hidden;
  background: var(--dr-surface);
  margin: 6px 0 12px 0;
}
.dr-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 13px;
}
.dr-table th {
  text-align: left;
  padding: 9px 14px;
  font-weight: 600;
  color: var(--dr-muted);
  background: rgba(255, 255, 255, 0.03);
  border-bottom: 1px solid var(--dr-line);
}
.dr-table td {
  padding: 8px 14px;
  color: var(--dr-ink);
  border-bottom: 1px solid rgba(255, 255, 255, 0.05);
}
.dr-table tr:last-child td { border-bottom: none; }
.dr-table td.num {
  font-family: var(--dr-mono);
  color: var(--dr-accent);
  text-align: right;
  white-space: nowrap;
}
.dr-table th.num { text-align: right; }
section[data-testid="stSidebar"] {
  background: rgba(19, 22, 27, 0.92) !important;
  border-right: 1px solid var(--dr-line);
}
section[data-testid="stSidebar"] .stRadio > div {
  gap: 4px; padding: 6px; border: 1px solid var(--dr-line);
  border-radius: 16px; background: var(--dr-surface);
}
section[data-testid="stSidebar"] div[role="radiogroup"] label div:not([data-testid="stMarkdownContainer"]):not(:has([data-testid="stMarkdownContainer"])) {
  display: none !important;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding: 8px 12px !important; border-radius: 10px !important; margin: 0 !important;
  border: 1px solid transparent; transition: background .15s, color .15s;
  color: var(--dr-muted); width: 100%;
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {
  background: rgba(255,255,255,0.04); color: var(--dr-ink);
}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: rgba(140, 190, 194, 0.14) !important; color: var(--dr-ink) !important;
}
.dr-side-card {
  margin-top: 10px; padding: 12px 14px; border: 1px solid var(--dr-line);
  border-radius: 16px; background: var(--dr-surface); font-size: 12.5px;
}
.dr-side-row { display: flex; justify-content: space-between; gap: 8px; padding: 3px 0; color: var(--dr-faint); }
.dr-side-row b { color: var(--dr-ink); font-family: var(--dr-mono); font-size: 11.5px; font-weight: 500; }
.block-container { padding-top: 3.4rem !important; max-width: 1240px; }
.dr-topbar {
  display: flex; align-items: center; justify-content: space-between;
  flex-wrap: wrap; gap: 12px; padding: 12px 16px; margin-bottom: 14px;
  border: 1px solid var(--dr-line); border-radius: 14px;
  background: var(--dr-surface); backdrop-filter: blur(14px);
}
.dr-brand { display: flex; align-items: center; gap: 8px; }
.dr-brand .mark { color: var(--dr-accent); font-size: 18px; }
.dr-brand .name { font-weight: 650; font-size: 16px; color: var(--dr-ink); }
.dr-brand .ver { font-size: 12px; color: var(--dr-faint); font-family: var(--dr-mono); }
.dr-pills { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.dr-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 10px; border-radius: 999px; font-size: 12px;
  border: 1px solid var(--dr-line); background: var(--dr-surface-2); color: var(--dr-muted);
}
.dr-pill b { color: var(--dr-ink); font-weight: 560; }
.dr-dot-ok { color: var(--dr-ok); }
.dr-dot-warn { color: var(--dr-warn); }
.dr-user-row { display: flex; justify-content: flex-end; margin: 12px 0 6px 0; }
.dr-user-bubble {
  max-width: 78%; padding: 10px 16px; border-radius: 16px 16px 4px 16px;
  background: rgba(34, 48, 56, 0.88); border: 1px solid rgba(140, 190, 194, 0.25);
  color: var(--dr-ink); font-size: 15px; line-height: 1.55;
}
.dr-meta {
  display: flex; align-items: center; justify-content: space-between;
  font-size: 12px; color: var(--dr-faint); margin: 4px 0 6px 0;
}
.dr-meta .ok { color: var(--dr-ink); font-weight: 600; }
.dr-meta .stats { font-family: var(--dr-mono); color: var(--dr-accent); }
.stage-bar { display: flex; flex-wrap: wrap; gap: 8px; margin: 4px 0 10px 0; }
.stage-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 4px 10px; border-radius: 999px; font-size: 0.80rem;
  background: rgba(16, 185, 129, 0.10); border: 1px solid rgba(16, 185, 129, 0.30);
  color: #a7f3d0;
}
.stage-pill .t { color: #6ee7b7; font-weight: 600; font-variant-numeric: tabular-nums; }
.dr-fc-box {
  padding: 10px 14px; border-radius: 10px; margin: 10px 0; font-size: 13px; line-height: 1.5;
}
.dr-fc-warn {
  background: rgba(230, 181, 101, 0.08); border: 1px solid rgba(230, 181, 101, 0.35); color: #f3d7a3;
}
.dr-fc-ok {
  background: rgba(99, 211, 164, 0.08); border: 1px solid rgba(99, 211, 164, 0.32); color: #a7f3d0;
}
.dr-fc-bad {
  background: rgba(230, 139, 139, 0.10); border: 1px solid rgba(230, 139, 139, 0.38); color: #fca5a5;
}
.dr-empty {
  padding: 44px 20px; text-align: center; margin: 18px 0;
}
.dr-direct-box {
  margin: 6px 0 12px 0; padding: 12px 15px; border-radius: 12px;
  border: 1px solid rgba(140, 190, 194, 0.32);
  background: rgba(140, 190, 194, 0.11); color: var(--dr-ink);
  font-size: 15px; line-height: 1.6;
}
.dr-direct-box .tag {
  display: inline-block; margin-bottom: 4px; font-size: 11.5px;
  font-weight: 650; color: var(--dr-accent); letter-spacing: .04em;
}
.stButton > button {
  border-radius: 999px !important;
  border-color: var(--dr-line) !important;
  background: var(--dr-surface-2) !important;
  color: var(--dr-ink) !important;
  transition: border-color .15s, background .15s, filter .15s !important;
}
.stButton > button:hover {
  border-color: var(--dr-accent) !important;
  background: var(--dr-accent-soft) !important;
}
.stButton > button[kind="primary"],
button[data-testid="stBaseButton-primary"],
button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--dr-accent) !important;
  color: #0b1214 !important;
  border-color: transparent !important;
  font-weight: 600 !important;
}
.stButton > button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover,
button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  filter: brightness(1.06) !important;
}
header[data-testid="stHeader"] {
  background: rgba(13, 15, 18, 0.55) !important;
  backdrop-filter: blur(8px);
  border-bottom: 1px solid rgba(255, 255, 255, 0.04) !important;
}
[data-testid="stDecoration"] {
  display: none !important;
}
/* ── 抹平 Streamlit 1.4x–1.6x / BaseWeb 顽固默认框（对齐 frontend/style.css 玻璃拟态）── */
/* 底部聊天输入条外层容器：去掉原生实色大底栏 */
div[data-testid="stBottom"],
div[data-testid="stBottom"] > div {
  background: linear-gradient(180deg, rgba(13, 15, 18, 0) 0%, rgba(13, 15, 18, 0.88) 38%, rgba(13, 15, 18, 0.96) 100%) !important;
  border-top: none !important;
}
div[data-testid="stBottomBlockContainer"] {
  background: transparent !important;
  padding-top: 0.5rem !important;
  padding-bottom: 1.1rem !important;
}
div[data-testid="stChatInput"],
div[data-testid="stChatInput"] > div,
div[data-testid="stChatInput"] [data-baseweb="textarea"],
div[data-testid="stChatInput"] [data-baseweb="base-input"] {
  background: var(--dr-surface) !important;
  border-radius: 18px !important;
  box-shadow: none !important;
}
div[data-testid="stChatInput"] > div {
  border: 1px solid rgba(255, 255, 255, 0.16) !important;
  backdrop-filter: blur(18px) !important;
  -webkit-backdrop-filter: blur(18px) !important;
  box-shadow: 0 14px 36px rgba(0, 0, 0, 0.34) !important;
  transition: border-color .16s, box-shadow .16s !important;
}
div[data-testid="stChatInput"] > div:focus-within {
  border-color: var(--dr-accent) !important;
  box-shadow: 0 0 0 3px var(--dr-accent-soft), 0 14px 36px rgba(0, 0, 0, 0.36) !important;
}
div[data-testid="stChatInput"] [data-baseweb="textarea"],
div[data-testid="stChatInput"] [data-baseweb="base-input"] {
  border: none !important;
  background: transparent !important;
}
div[data-testid="stChatInput"] textarea,
div[data-testid="stChatInputTextArea"] {
  background: transparent !important;
  color: var(--dr-ink) !important;
  caret-color: var(--dr-accent) !important;
  font-family: var(--dr-sans) !important;
}
div[data-testid="stChatInput"] textarea::placeholder {
  color: var(--dr-faint) !important;
}
button[data-testid="stChatInputSubmitButton"] {
  background: var(--dr-accent) !important;
  color: #0b1214 !important;
  border: none !important;
  border-radius: 12px !important;
  transition: filter .15s, transform .12s !important;
}
button[data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {
  filter: brightness(1.08) !important;
}
button[data-testid="stChatInputSubmitButton"]:disabled {
  background: rgba(255, 255, 255, 0.08) !important;
  color: var(--dr-faint) !important;
}
/* BaseWeb 通用输入框 / 文本域 / 下拉框（覆盖 1.59–1.68 多层包裹 div） */
div[data-baseweb="input"],
div[data-baseweb="base-input"],
div[data-baseweb="textarea"],
div[data-baseweb="select"] > div {
  background: var(--dr-surface-2) !important;
  border-color: var(--dr-line) !important;
  border-radius: 10px !important;
  color: var(--dr-ink) !important;
  box-shadow: none !important;
}
div[data-baseweb="input"] > div,
div[data-baseweb="textarea"] > div,
div[data-baseweb="select"] > div > div {
  background: transparent !important;
  border-color: transparent !important;
}
div[data-baseweb="input"]:focus-within,
div[data-baseweb="textarea"]:focus-within,
div[data-baseweb="select"] > div:focus-within {
  border-color: var(--dr-accent) !important;
  box-shadow: 0 0 0 3px var(--dr-accent-soft) !important;
}
div[data-baseweb="input"] input,
div[data-baseweb="textarea"] textarea {
  color: var(--dr-ink) !important;
  background: transparent !important;
  -webkit-text-fill-color: var(--dr-ink) !important;
}
div[data-baseweb="input"] input::placeholder,
div[data-baseweb="textarea"] textarea::placeholder {
  color: var(--dr-faint) !important;
}
div[data-baseweb="select"] svg,
div[data-baseweb="input"] svg {
  fill: var(--dr-muted) !important;
  color: var(--dr-muted) !important;
}
/* 下拉浮层菜单（挂在 body 下 portal，需单独覆盖） */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
ul[data-baseweb="menu"] {
  background: #171a1f !important;
  border: 1px solid rgba(255, 255, 255, 0.14) !important;
  border-radius: 12px !important;
  color: var(--dr-ink) !important;
}
ul[data-baseweb="menu"] li[role="option"] {
  color: var(--dr-ink) !important;
  border-radius: 8px !important;
}
ul[data-baseweb="menu"] li[role="option"]:hover,
ul[data-baseweb="menu"] li[aria-selected="true"] {
  background: var(--dr-accent-soft) !important;
  color: var(--dr-ink) !important;
}
/* 折叠框 stExpander（兼容 details/summary 新结构与旧容器） */
div[data-testid="stExpander"],
div[data-testid="stExpander"] > details {
  border: 1px solid var(--dr-line) !important;
  border-radius: 12px !important;
  background: var(--dr-surface) !important;
  overflow: hidden;
}
div[data-testid="stExpander"] summary,
div[data-testid="stExpander"] summary:hover {
  background: rgba(255, 255, 255, 0.02) !important;
  color: var(--dr-ink) !important;
  border-bottom: none !important;
}
div[data-testid="stExpander"] details[open] > summary {
  border-bottom: 1px solid var(--dr-line) !important;
}
div[data-testid="stExpander"] div[data-testid="stExpanderDetails"] {
  background: transparent !important;
  border: none !important;
}
/* 复选框 stCheckbox：对齐 frontend/style.css 胶囊开关风格 */
div[data-testid="stCheckbox"] label {
  align-items: center !important;
  gap: 6px !important;
  color: var(--dr-muted) !important;
  font-size: 13px !important;
}
div[data-testid="stCheckbox"] label:hover {
  color: var(--dr-ink) !important;
}
div[data-testid="stCheckbox"] label span[data-baseweb="checkbox"],
div[data-testid="stCheckbox"] input[type="checkbox"] + div {
  border-radius: 6px !important;
  border-color: rgba(255, 255, 255, 0.22) !important;
}
/* 表单 / 上传框 / 滑块边框收敛 */
div[data-testid="stForm"] {
  border: 1px solid var(--dr-line) !important;
  border-radius: 14px !important;
  background: var(--dr-surface) !important;
  padding: 18px !important;
}
div[data-testid="stFileUploaderDropzone"] {
  border: 1px dashed rgba(255, 255, 255, 0.18) !important;
  border-radius: 12px !important;
  background: var(--dr-surface-2) !important;
}
div[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--dr-accent) !important;
  background: var(--dr-accent-soft) !important;
}
div[data-testid="stChatMessage"] {
  background: transparent !important;
  border: none !important;
}
/* 侧栏分割线淡化 */
section[data-testid="stSidebar"] hr,
.stApp hr {
  border-color: var(--dr-line) !important;
}
</style>
""",
    unsafe_allow_html=True,
)


def _render_kv_table(rows, col1: str, col2: str) -> None:
    """用纯 HTML 表格渲染双列指标，避免 Streamlit 云端 Canvas DataFrame 空白。"""
    import html as _html_tbl

    if not rows:
        st.caption("暂无数据")
        return
    body = "".join(
        f"<tr><td>{_html_tbl.escape(str(k))}</td>"
        f'<td class="num">{_html_tbl.escape(str(v))}</td></tr>'
        for k, v in rows
    )
    st.markdown(
        f'<div class="dr-table-wrap"><table class="dr-table">'
        f"<thead><tr><th>{_html_tbl.escape(col1)}</th>"
        f'<th class="num">{_html_tbl.escape(col2)}</th></tr></thead>'
        f"<tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


# === 缓存索引器（模块级定义，供多处调用）===
@st.cache_resource
def get_indexer_cached(_collection_name):
    """缓存索引器实例（带集合名参数）"""
    from src.graph import get_indexer
    return get_indexer(_collection_name)


# === 索引能力辅助（写保护 / 可解析格式 / 批次去重）===
# 这三个小函数都服务于同一件事：**让上传索引这个危险操作变得安全**。
#     collection_write_protected —— 防止误写生产库（proj_* 默认只读）
#     uploadable_types           —— 只允许选真正能解析的格式，避免"传了却解析不了"
#     upload_batch_signature     —— 防止 Streamlit rerun 把同一批文件重复索引
# 三者共同点是**都做了异常兜底并返回保守默认值**：辅助判断失败时不该让
# 整个上传流程崩掉，宁可退化成"更保守"的行为（如报"不可写"）。

def collection_write_protected(name: str) -> bool:
    """集合是否处于写保护（proj_* 且未设 ALLOW_WRITE_PROJ=true）。

    判断逻辑委托给 src.retrieval.incremental.is_write_protected，这里只做
    异常兜底：拿不准时返回 False（不保护）还是 True（保护）？——这里选了 False，
    因为真实保护逻辑在底层，上层误报"受保护"会让用户无法上传且找不到原因。
    """
    try:
        from src.retrieval.incremental import is_write_protected
        return bool(is_write_protected(name))
    except Exception:
        return False


def uploadable_types() -> list:
    """当前实际可解析的扩展名（去掉点号，供 st.file_uploader 的 type 参数用）。

    关键是"实际"两个字：从索引器动态问它能解析什么，而不是写死一份列表。
    写死的话，一旦后端增减了解析器，前端就会出现"能选但解析不了"或
    "明明支持却选不了"的不一致。
    拿到空列表时兜底成 ["md", "txt"]，保证上传框至少不是完全禁用状态。
    """
    try:
        from src.retrieval.parsers import supported_exts
        base = {".txt", ".md", ".py", ".json", ".yaml", ".yml", ".html"}
        exts = sorted(e.lstrip(".") for e in (base | set(supported_exts())) if e)
    except Exception:
        exts = ["md", "txt", "py", "json", "yaml", "yml", "html"]
    return exts or ["md", "txt"]


def upload_batch_signature(files) -> str:
    """上传批次指纹（文件名 + 大小），用于防止 Streamlit rerun 导致重复索引。

    为什么需要：Streamlit 每次界面交互都会重跑脚本，文件上传框在 rerun 后
    仍持有同一批文件。不加指纹判断的话，用户每点一次按钮都会把同一批文件
    重新索引一遍——既慢又会往库里灌重复数据。

    指纹只取"文件名 + 大小"而非内容哈希：内容哈希要读完整个文件，
    对几百 MB 的上传会让界面明显卡顿，而文件名+大小已经足够区分"是不是同一批"。
    排序后再拼，保证与文件顺序无关（用户在浏览器里调整顺序不应算新批次）。
    """
    import hashlib
    parts = []
    for f in files or []:
        try:
            size = getattr(f, "size", None)
            if size is None:
                size = len(f.getbuffer())
        except Exception:
            size = -1
        parts.append(f"{getattr(f, 'name', '?')}:{size}")
    return hashlib.md5("|".join(sorted(parts)).encode("utf-8")).hexdigest()


def index_stats_dict(stats) -> dict:
    """IndexStats -> dict（兼容已是 dict 的情况）"""
    as_dict = getattr(stats, "as_dict", None)
    if callable(as_dict):
        return as_dict()
    return dict(stats or {})


# === 辅助函数 ===

def _render_stage_pills(stages: list) -> str:
    """将管线阶段耗时事件渲染为横向药丸 HTML。"""
    import html as _html

    if not stages:
        return ""
    chips = []
    prev_ms = 0
    for stg in stages:
        label = _html.escape(str(stg.get("label") or stg.get("name") or ""))
        ms = int(stg.get("elapsed_ms") or 0)
        delta_s = max(0.0, (ms - prev_ms) / 1000.0)
        prev_ms = ms
        chips.append(f'<span class="stage-pill">✓ <span class="t">{delta_s:.1f}s</span> {label}</span>')
    return '<div class="stage-bar">' + "".join(chips) + "</div>"


def _render_chat_assistant_turn(msg: dict) -> None:
    """按对话台统一样式渲染一轮助手回答（状态行 + 阶段药丸 + 正文 + 校验卡 + 引用 + 轨迹）。"""
    import html as _html

    elapsed = float(msg.get("elapsed") or 0.0)
    mdl = _html.escape(str(msg.get("model") or "rule"))
    no_kb = bool(msg.get("no_knowledge"))
    status_txt = "无依据拒答" if no_kb else "已完成"
    st.markdown(
        f'<div class="dr-meta"><span class="ok">{status_txt}</span>'
        f'<span class="stats">{elapsed:.1f}s · 完成 · {mdl}</span></div>',
        unsafe_allow_html=True,
    )
    stages = msg.get("stages") or []
    if stages:
        st.markdown(_render_stage_pills(stages), unsafe_allow_html=True)

    render_answer(msg.get("answer", ""))

    # 事实校验横幅（对齐前端深色样式）
    cites = msg.get("citations") or []
    rel_cnt = int(msg.get("relevant_count") or 0)
    fc_skipped = bool(msg.get("fact_check_skipped"))
    fc_conf = msg.get("fact_check_confidence", None)
    fc_ok = msg.get("fact_check_passed", True)
    h_score = float(msg.get("hallucination_score") or 0.0)

    if fc_skipped or (fc_conf is not None and float(fc_conf) <= 0.0):
        st.markdown(
            f'<div class="dr-fc-box dr-fc-warn"><b>未做事实校验</b><br>'
            f'当前档位跳过逐句核查或校验不可用，不代表 0 风险。引用 {len(cites)} 条 · 相关片段 {rel_cnt} 个 · 校验：跳过</div>',
            unsafe_allow_html=True,
        )
    elif fc_ok is False:
        st.markdown(
            f'<div class="dr-fc-box dr-fc-bad"><b>事实校验未通过</b><br>'
            f'检测到未支撑断言（幻觉分 {h_score:.2f}）。引用 {len(cites)} 条 · 相关片段 {rel_cnt} 个</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="dr-fc-box dr-fc-ok"><b>事实校验通过</b><br>'
            f'回答断言与检索证据基本一致（幻觉分 {h_score:.2f}）。引用 {len(cites)} 条 · 相关片段 {rel_cnt} 个</div>',
            unsafe_allow_html=True,
        )

    if cites:
        st.caption("引用")
        for idx, c in enumerate(cites, 1):
            source = c.get("source", "?")
            page = c.get("file_page") or c.get("page", "?")
            loc_unit = "页" if c.get("file_page") else "块"
            text = c.get("text", c.get("content", ""))
            score = c.get("match_score")
            vec_s = c.get("vector_score")
            bm25_s = c.get("bm25_score")
            rrf_s = c.get("rrf_score")
            heading = (c.get("heading_path") or "").strip()
            collapsed = int(c.get("source_collapsed_count") or 0)
            bib_pen = bool(c.get("bib_penalized"))
            offset_s, offset_e = c.get("char_start"), c.get("char_end")
            badges = []
            if isinstance(vec_s, (int, float)):
                badges.append(f"vec {float(vec_s):.3f}")
            if isinstance(bm25_s, (int, float)):
                badges.append(f"BM25 {float(bm25_s):.2f}")
            if isinstance(rrf_s, (int, float)):
                badges.append(f"RRF {float(rrf_s):.4f}")
            if isinstance(score, (int, float)) and score > 0:
                badges.append(f"匹配度 {float(score):.0%}")
            if collapsed > 0:
                badges.append(f"同源折叠+{collapsed}")
            if bib_pen:
                badges.append("参考文献降权")
            badge = (" · " + " | ".join(badges)) if badges else ""
            loc = f" · 偏移 {offset_s}-{offset_e}" if isinstance(offset_s, int) and offset_e else ""
            with st.expander(f"[{idx}] {source} · 第 {page} {loc_unit}{badge}{loc} · 展开原文", expanded=False):
                if heading:
                    st.caption(f"章节路径：{heading}")
                st.markdown(text or "（无原文摘要）")

    history = msg.get("history") or []
    if history:
        with st.expander(f"执行轨迹（{len(history)} 步）", expanded=False):
            for h in history:
                st.text(f"  → {map_step_name(h)}")


def render_answer(answer_text: str):
    """渲染答案 — 尝试解析三段式结构（直接回答/详细解释/引用来源），否则直接展示。

    三段式是系统提示词约定的输出格式。这里做的是**尽力而为的结构化渲染**：
    能解析出三段就给三段各自合适的样式（结论用 info 高亮、解释用 markdown、
    引用折叠起来省空间）；解析不出就原样 markdown 展示。

    为什么不强求格式：模型不总是遵守格式约定，为了渲染好看而丢弃不符合
    格式的答案，代价远大于收益。所以解析只是"锦上添花"，兜底分支才是常态。

    三个正则都用 DOTALL，且中段用 lookahead (?=...) 而非贪婪匹配——
    否则"详细解释"会把"引用来源"整段一起吃掉。
    """
    if not answer_text or not answer_text.strip():
        st.warning("当前模型未返回有效正文，已保留上方检索参考或可切换纯规则模式查看依据。")
        return

    has_direct = "【直接回答】" in answer_text
    has_detail = "【详细解释】" in answer_text
    has_citation = "【引用来源】" in answer_text

    if has_direct or has_detail or has_citation:
        import html as _html_ans
        direct_match = re.search(r"【直接回答】(.*?)(?=【详细解释】|【引用来源】|$)", answer_text, re.DOTALL)
        detail_match = re.search(r"【详细解释】(.*?)(?=【引用来源】|$)", answer_text, re.DOTALL)
        citation_match = re.search(r"【引用来源】(.*?)$", answer_text, re.DOTALL)

        if direct_match and direct_match.group(1).strip():
            _d_html = _html_ans.escape(direct_match.group(1).strip())
            _d_html = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", _d_html).replace("\n", "<br>")
            st.markdown(
                f'<div class="dr-direct-box"><div class="tag">直接回答</div><div>{_d_html}</div></div>',
                unsafe_allow_html=True,
            )
        if detail_match and detail_match.group(1).strip():
            st.markdown(f"**详细解释**\n\n{detail_match.group(1).strip()}")
        if citation_match and citation_match.group(1).strip():
            with st.expander("引用来源", expanded=False):
                st.markdown(citation_match.group(1).strip())
    else:
        st.markdown(answer_text)


# 执行步骤名称映射
# 管线内部往 history 里写的是英文步骤名（Retrieved / Graded / Fact check…），
# 直接展示给用户既难看也难懂。这里做一层展示用的中文映射。
# 匹配方式是**子串包含**（见下面的 map_step_name），所以 key 只要足够独特即可，
# 不必与原始字符串完全相等；新增步骤时记得两边一起加。
STEP_NAME_MAP = {
    "query_rewritten": "查询预处理",
    "Retrieved": "多路召回（BM25+向量+RRF）",
    "Reranked": "精排重排序",
    "Graded": "文档评分（CRAG）",
    "Generated": "答案生成",
    "Fact check": "事实校验（Self-RAG）",
    "web_search": "Web搜索兜底",
    "Web": "Web搜索兜底",
}


def map_step_name(step_text: str) -> str:
    """将 history 中的英文步骤名映射为中文"""
    for key, val in STEP_NAME_MAP.items():
        if key in step_text:
            return step_text.replace(key, val)
    return step_text


# === 侧边栏 ===
# 侧边栏承担全部「运行时配置」：LLM 后端与模型、API Key、检索参数、知识库选择。
# 结构上是一串 if/elif 按 backend 分支渲染不同的输入控件——**每个分支都必须
# 给 llm_model 赋值**，否则下面的查询会拿到上一轮的值或直接 NameError。
#
# 配置的持久化策略（贯穿整个侧边栏）：
#     读 —— 启动时 load_env_dict() 读 .env，各控件用它当默认值
#     写 —— 用户改动后 save_to_env() 落盘，下次启动仍生效
# 所以这里的 value=saved_env.get(...) 不是多余写法，是"记住上次选择"的实现。
with st.sidebar:
    st.markdown(
        '<div class="dr-brand" style="margin-bottom:8px">'
        '<span class="mark">◈</span><span class="name">DeepRAG</span>'
        '<span class="ver">v2.9.x</span></div>',
        unsafe_allow_html=True,
    )
    nav_view = st.radio(
        "主导航",
        ["⌘ 问答台", "↺ 历史记录", "▤ 向量库", "▦ 评估报告", "◫ 测试集 · 错题", "◎ 成本与预算"],
        label_visibility="collapsed",
        key="nav_view",
    )
    _side_card_slot = st.empty()
    st.markdown("---")
    # 前端鉴权登出（与 API 同源 DEEP_RAG_API_KEY）
    if st.session_state.get("deeprag_authed"):
        if st.button("登出", help="清除本次会话的 API Key 鉴权状态"):
            st.session_state.pop("deeprag_authed", None)
            st.rerun()
    try:
        from src.config import ENABLE_SELF_RAG_LOOP, USE_LLM_PIPELINE_NODES, PACKAGE_VERSION
        st.caption(f"包 {PACKAGE_VERSION} | Self-RAG={ENABLE_SELF_RAG_LOOP} | LLM节点={USE_LLM_PIPELINE_NODES}")
    except Exception:
        pass

    # === GPU 状态 ===
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            st.caption(f"GPU: CUDA 可用 ({gpu_name})")
        else:
            st.caption("GPU: CPU 模式")
    except ImportError:
        st.caption("GPU: PyTorch 未安装")

    # === 加载已保存的配置 ===
    from src.ui.config_persistence import load_env_dict, save_to_env
    saved_env = load_env_dict()

    # 若未显式指定 LLM_BACKEND，优先匹配已配置的环境变量/Secrets Key
    _explicit_backend = (saved_env.get("LLM_BACKEND") or os.environ.get("LLM_BACKEND") or "").strip().lower()
    if not _explicit_backend:
        for _cand_b, _cand_k in (
            ("cerebras", "CEREBRAS_API_KEY"),
            ("zhipu", "ZHIPU_API_KEY"),
            ("siliconcloud", "SILICONFLOW_API_KEY"),
            ("groq", "GROQ_API_KEY"),
            ("anthropic", "ANTHROPIC_API_KEY"),
            ("openai", "OPENAI_API_KEY"),
        ):
            if os.environ.get(_cand_k):
                _explicit_backend = _cand_b
                break

    with st.expander("模型与 API 设置", expanded=False):
        backend_options = [
            "cerebras", "groq", "siliconcloud", "zhipu",
            "anthropic", "openai", "ollama", "lmstudio", "none",
        ]
        saved_backend = _explicit_backend or "cerebras"
        backend_idx = backend_options.index(saved_backend) if saved_backend in backend_options else 0

        llm_backend = st.selectbox(
            "LLM 后端",
            backend_options,
            index=backend_idx,
            format_func=lambda x: {
                "cerebras": "Cerebras（免费超快 · gpt-oss-120b）",
                "groq": "Groq（免费低延迟 · Llama3.1-8B）",
                "siliconcloud": "硅基流动 SiliconCloud（GLM-Z1-9B）",
                "zhipu": "智谱 AI（GLM-4-Flash）",
                "anthropic": "Anthropic Claude",
                "openai": "OpenAI GPT",
                "ollama": "本地 Ollama",
                "lmstudio": "本地 LM Studio",
                "none": "纯规则模式（无LLM）",
            }.get(x, x),
            help="推荐免费快链：Cerebras → Groq → Silicon → Zhipu（见 2026-07-18 评测）",
        )

        zhipu_key = ""
        siliconflow_key = ""
        cerebras_key = ""
        groq_key = ""
        anthropic_key = ""
        openai_key = ""
        ollama_url = "http://localhost:11434"
        _DEFAULT_MODEL_BY_BACKEND = {
            "cerebras": "gpt-oss-120b",
            "groq": "llama-3.1-8b-instant",
            "siliconcloud": "THUDM/GLM-Z1-9B-0414",
            "zhipu": "glm-4.7-flash",
            "anthropic": "claude-sonnet-4-20250514",
            "openai": "gpt-4o-mini",
            "ollama": "qwen2.5:7b",
            "lmstudio": "google/gemma-3-4b",
            "none": "",
        }
        saved_model = (
            saved_env.get("LLM_MODEL")
            or os.environ.get("LLM_MODEL")
            or _DEFAULT_MODEL_BY_BACKEND.get(llm_backend, "")
        ).strip()

        def _key_status_caption(env_name: str, local_val: str) -> None:
            if not local_val and os.environ.get(env_name):
                st.caption(f"`{env_name}` 已从环境变量 / Secrets 加载（留空沿用）")

        if llm_backend == "cerebras":
            cerebras_key = st.text_input(
                "Cerebras API Key",
                value=saved_env.get("CEREBRAS_API_KEY", ""),
                type="password",
                placeholder="https://cloud.cerebras.ai 注册（已配 Secrets 可留空）",
            )
            _key_status_caption("CEREBRAS_API_KEY", cerebras_key)
            _cb_models = ["gpt-oss-120b", "gemma-4-31b", "zai-glm-4.7"]
            default_idx = _cb_models.index(saved_model) if saved_model in _cb_models else 0
            llm_model = st.selectbox("选择模型", _cb_models, index=default_idx)
            st.caption("实测 ~0.8s · 综合分最高 · 日额度约 1M tokens")

        elif llm_backend == "groq":
            groq_key = st.text_input(
                "Groq API Key",
                value=saved_env.get("GROQ_API_KEY", ""),
                type="password",
                placeholder="https://console.groq.com 注册（已配 Secrets 可留空）",
            )
            _key_status_caption("GROQ_API_KEY", groq_key)
            _gq_models = [
                "llama-3.1-8b-instant",
                "qwen/qwen3.6-27b",
                "openai/gpt-oss-20b",
                "openai/gpt-oss-120b",
                "llama-3.3-70b-versatile",
            ]
            default_idx = _gq_models.index(saved_model) if saved_model in _gq_models else 0
            llm_model = st.selectbox("选择模型", _gq_models, index=default_idx)
            st.caption("~30 RPM · 默认 8B 最稳；大模型易限流")

        elif llm_backend == "siliconcloud":
            siliconflow_key = st.text_input(
                "SiliconFlow API Key", value=saved_env.get("SILICONFLOW_API_KEY", ""),
                type="password", placeholder="https://cloud.siliconflow.cn 注册（已配 Secrets 可留空）"
            )
            _key_status_caption("SILICONFLOW_API_KEY", siliconflow_key)
            _sf_free_models = [
                "THUDM/GLM-Z1-9B-0414",
                "THUDM/GLM-4-9B-0414",
                "Qwen/Qwen2.5-7B-Instruct",
                "Qwen/Qwen3-8B",
            ]
            _sf_paid_models = [
                "deepseek-ai/DeepSeek-V4-Flash",
                "deepseek-ai/DeepSeek-V3.2",
                "Qwen/Qwen3.5-35B-A3B",
            ]
            _sf_all_models = _sf_free_models + _sf_paid_models
            default_idx = _sf_all_models.index(saved_model) if saved_model in _sf_all_models else 0
            llm_model = st.selectbox(
                "选择模型", _sf_all_models, index=default_idx,
                format_func=lambda x: f"{x} {'(免费)' if x in _sf_free_models else '(付费)'}"
            )
            st.caption("有额度模型 | 质量尚可但延迟常 3–15s")

        elif llm_backend == "zhipu":
            zhipu_key = st.text_input(
                "智谱 API Key", value=saved_env.get("ZHIPU_API_KEY", ""),
                type="password", placeholder="https://open.bigmodel.cn 注册（已配 Secrets 可留空）"
            )
            _key_status_caption("ZHIPU_API_KEY", zhipu_key)
            _zp_models = ["glm-4.7-flash"]
            default_idx = _zp_models.index(saved_model) if saved_model in _zp_models else 0
            llm_model = st.selectbox("选择模型", _zp_models, index=default_idx)
            st.caption("Flash 档 · 中文稳 · 偏慢")
        elif llm_backend == "anthropic":
            anthropic_key = st.text_input("Anthropic API Key", value=saved_env.get("ANTHROPIC_API_KEY", ""), type="password")
            _key_status_caption("ANTHROPIC_API_KEY", anthropic_key)
            llm_model = st.text_input("模型名称", value=saved_model or "claude-sonnet-4-20250514")
        elif llm_backend == "openai":
            openai_key = st.text_input("OpenAI API Key", value=saved_env.get("OPENAI_API_KEY", ""), type="password")
            _key_status_caption("OPENAI_API_KEY", openai_key)
            llm_model = st.text_input("模型名称", value=saved_model or "gpt-4o-mini")
        elif llm_backend == "ollama":
            ollama_url = st.text_input("Ollama URL", value=saved_env.get("OLLAMA_URL", "http://localhost:11434"))
            try:
                import urllib.request as _urllib
                _r = _urllib.urlopen("http://localhost:11434/api/tags", timeout=1)
                _data = json.loads(_r.read())
                _model_names = [m["name"] for m in _data.get("models", [])]
                if _model_names:
                    _model_names.sort(key=lambda n: next(
                        (m.get("size", 0) for m in _data.get("models", []) if m.get("name") == n), 0
                    ))
                    default_idx = 0
                    if saved_model in _model_names:
                        default_idx = _model_names.index(saved_model)
                    elif f"{saved_model}:latest" in _model_names:
                        default_idx = _model_names.index(f"{saved_model}:latest")
                    llm_model = st.selectbox("选择模型", _model_names, index=default_idx)
                else:
                    llm_model = st.text_input("模型名称", value=saved_model or "qwen2.5:7b")
                    st.warning("Ollama 中没有已安装的模型，请先 `ollama pull <model>`")
            except Exception:
                llm_model = st.text_input("模型名称", value=saved_model or "qwen2.5:7b")
                st.warning("无法连接 Ollama (http://localhost:11434)，请确认 Ollama 正在运行。")

            if "qwen3" in (llm_model or "").lower():
                _think_enabled = st.checkbox(
                    "思考模式（复杂问题开启，简单问题关闭以加速）",
                    value=saved_env.get("OLLAMA_THINK", "false").lower() == "true",
                    help="开启后 Qwen3 会先推理再回答，质量更高但速度慢5-10倍。关闭后直接回答，速度快。"
                )
                from src.llm.ollama_helper import set_think_mode
                set_think_mode(_think_enabled)
                os.environ["OLLAMA_THINK"] = "true" if _think_enabled else "false"
        elif llm_backend == "lmstudio":
            st.info("LM Studio API: http://localhost:11434/v1（需要在 LM Studio 中加载模型）")
            try:
                import urllib.request as _urllib
                _r = _urllib.urlopen("http://localhost:11434/v1/models", timeout=1)
                _data = json.loads(_r.read())
                _model_ids = [m["id"] for m in _data.get("data", [])]
                if _model_ids:
                    default_idx = _model_ids.index(saved_model) if saved_model in _model_ids else 0
                    llm_model = st.selectbox("选择已加载模型", _model_ids, index=default_idx)
                else:
                    llm_model = st.text_input("模型名称", value=saved_model or "google/gemma-3-4b")
                    st.warning("LM Studio 中没有已加载的模型，请先在 LM Studio 中加载一个模型。")
            except Exception:
                llm_model = st.text_input("模型名称", value=saved_model or "google/gemma-3-4b")
                st.warning("无法连接 LM Studio (http://localhost:11434)，请确认 LM Studio 正在运行。")
        else:
            llm_model = ""
            st.info("纯规则模式：不调用LLM，使用正则匹配路由")

        temperature = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1)

        if st.button("保存配置到.env"):
            env_updates = {"LLM_BACKEND": llm_backend, "LLM_MODEL": llm_model, "TEMPERATURE": str(temperature)}
            if llm_backend == "ollama":
                env_updates["OLLAMA_THINK"] = os.environ.get("OLLAMA_THINK", "false")
            env_updates["ENABLE_RERANKER"] = os.environ.get("ENABLE_RERANKER", "false")
            if zhipu_key:
                env_updates["ZHIPU_API_KEY"] = zhipu_key
            if siliconflow_key or os.environ.get("SILICONFLOW_API_KEY"):
                env_updates["SILICONFLOW_API_KEY"] = os.environ.get("SILICONFLOW_API_KEY", siliconflow_key)
            if cerebras_key or os.environ.get("CEREBRAS_API_KEY"):
                env_updates["CEREBRAS_API_KEY"] = cerebras_key or os.environ.get("CEREBRAS_API_KEY", "")
            if groq_key or os.environ.get("GROQ_API_KEY"):
                env_updates["GROQ_API_KEY"] = groq_key or os.environ.get("GROQ_API_KEY", "")
            if anthropic_key:
                env_updates["ANTHROPIC_API_KEY"] = anthropic_key
            if openai_key:
                env_updates["OPENAI_API_KEY"] = openai_key
            save_to_env(env_updates)
            st.success("配置已保存，重启后自动加载")

        os.environ["LLM_BACKEND"] = llm_backend
        os.environ["LLM_MODEL"] = llm_model
        if siliconflow_key:
            os.environ["SILICONFLOW_API_KEY"] = siliconflow_key
        if zhipu_key:
            os.environ["ZHIPU_API_KEY"] = zhipu_key
        if cerebras_key:
            os.environ["CEREBRAS_API_KEY"] = cerebras_key
        if groq_key:
            os.environ["GROQ_API_KEY"] = groq_key
        if anthropic_key:
            os.environ["ANTHROPIC_API_KEY"] = anthropic_key
        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key

        if st.button("测试 LLM 连接"):
            if llm_backend == "none":
                st.warning("当前为纯规则模式，无LLM连接")
            else:
                with st.spinner("测试中..."):
                    try:
                        import importlib
                        import src.config
                        importlib.reload(src.config)
                        from src.config import get_llm
                        llm = get_llm(temperature)
                        if llm is not None:
                            from langchain_core.messages import HumanMessage
                            resp = llm.invoke([HumanMessage(content="说'连接成功'四个字")])
                            text = resp.content if hasattr(resp, "content") else str(resp)
                            st.success(f"连接成功！模型回复: {text[:50]}")
                        else:
                            st.error("LLM返回None，请检查API Key")
                    except Exception as e:
                        st.error(f"连接失败: {str(e)[:200]}")

        st.markdown("---")
        st.markdown("**Embedding 模型**")
        saved_emb_mode = saved_env.get("EMBEDDING_MODE", "precise")
        emb_options = ["precise", "fast"]
        emb_idx = emb_options.index(saved_emb_mode) if saved_emb_mode in emb_options else 0
        embedding_mode = st.radio(
            "Embedding 维度",
            emb_options,
            index=emb_idx,
            format_func=lambda x: {
                "precise": "精确模式 (bge-base-zh, 768维)",
                "fast": "快速模式 (bge-small-zh, 512维)",
            }.get(x, x),
        )
        if st.button("切换Embedding"):
            save_to_env({"EMBEDDING_MODE": embedding_mode})
            from src.ui.model_cache import clear_all_caches
            clear_all_caches()
            st.success(f"已切换到{embedding_mode}模式，缓存已清除")
            st.rerun()

    with st.expander("检索与重排参数", expanded=False):
        mode = st.radio(
            "检索模式",
            ["enhanced", "agentic_react", "precision"],
            index=0,
            format_func=lambda x: {
                "enhanced": "Enhanced RAG（推荐·固定Pipeline·较快）",
                "agentic_react": "Agentic ReAct（慢·多轮LLM·40s+）",
                "precision": "精准模式（双Agent·更慢）",
            }.get(x, x),
        )
        max_retries = st.slider("最大检索轮次", 1, 5, 1)
        top_k = st.slider("Top-K 检索数量", 1, 20, 5)

        if mode == "agentic_react":
            st.warning("ReAct 会多轮调用 LLM，免费云模型常见 30–60s；要 <10s 请用 Enhanced")
        if mode == "agentic_react" and llm_backend == "none":
            st.warning("ReAct模式需要LLM，纯规则模式会自动降级")
        if mode == "precision" and llm_backend == "none":
            st.warning("精准模式需要LLM做双Agent对比，纯规则模式无法使用")

        if mode == "precision":
            st.markdown("**双Agent配置:**")
            precision_config = st.selectbox(
                "配置方案",
                ["cross_fast", "flash_dual", "cross", "z1_dual"],
                format_func=lambda x: {
                    "cross_fast": "Z1+Flash 极速（推荐~6s, 准确率8.9）",
                    "flash_dual": "Flash × 2（最快~5s）",
                    "cross": "Z1 + Flash 标准（~9s）",
                    "z1_dual": "Z1 × 2（质量最优~15s）",
                }.get(x, x),
            )
            st.session_state["precision_config"] = precision_config

            strategy_choice = st.selectbox(
                "提示词策略",
                ["socratic_concise", "direct_analytical", "cot_concise", "socratic_analytical"],
                format_func=lambda x: {
                    "socratic_concise": "苏格拉底+精简（推荐, 准确率最高）",
                    "direct_analytical": "直接+分析（均衡）",
                    "cot_concise": "思维链+精简（推理强）",
                    "socratic_analytical": "苏格拉底+分析（深度好）",
                }.get(x, x),
            )
            st.session_state["precision_strategy"] = strategy_choice

            fast_mode = st.checkbox("极速模式（跳过LLM对比，本地检测矛盾）", value=True)
            st.session_state["precision_fast"] = fast_mode

        st.markdown("---")
        enable_reranker = st.checkbox(
            "启用 Reranker 精排",
            value=saved_env.get("ENABLE_RERANKER", "false").lower() == "true",
            help="开启后对检索结果做Cross-Encoder精排，提升准确率"
        )
        os.environ["ENABLE_RERANKER"] = "true" if enable_reranker else "false"
        if enable_reranker:
            reranker_api_key = st.text_input(
                "SiliconFlow API Key（可选，启用API毫秒级rerank）",
                value=saved_env.get("SILICONFLOW_API_KEY", ""),
                type="password",
                placeholder="在 https://cloud.siliconflow.cn 注册获取",
            )
            if reranker_api_key:
                os.environ["SILICONFLOW_API_KEY"] = reranker_api_key
                st.caption("API 模式（~200ms，不占 VRAM）")
            else:
                st.caption("CPU 模式（~500ms-1s，不占 VRAM）")

    with st.expander("知识库与索引", expanded=False):
        def get_available_collections():
            """获取 collection 列表 + 点数（有数据优先）"""
            try:
                from src.retrieval.qdrant_retriever import list_collection_stats
                stats = list_collection_stats()
                stats = sorted(stats, key=lambda s: -s.get("points", 0))
                return stats if stats else [{"name": "proj_psychology", "points": 0}]
            except Exception:
                try:
                    from src.config import get_chroma_client
                    client = get_chroma_client()
                    cols = client.list_collections()
                    return [{"name": c.name, "points": c.count()} for c in cols] or [
                        {"name": "general_kb", "points": 0}
                    ]
                except Exception:
                    return [{"name": "proj_psychology", "points": 0}]

        _col_stats = get_available_collections()
        _col_names = [s["name"] for s in _col_stats]
        _pref_col = (saved_env.get("QDRANT_COLLECTION") or os.environ.get("QDRANT_COLLECTION") or "").strip()
        _default_idx = 0
        for i, n in enumerate(_col_names):
            if _pref_col and n == _pref_col:
                _default_idx = i
                break
            if not _pref_col and n == "proj_psychology":
                _default_idx = i
                break
        collection = st.selectbox(
            "知识库",
            _col_names,
            index=_default_idx if _col_names else 0,
            format_func=lambda n: f"{n} ({next((s['points'] for s in _col_stats if s['name']==n), 0)} 条)",
        )
        if collection == "proj_thesis":
            st.warning("当前是**论文库**，问 INTJ/MBTI 会检索到算法/实验文档 → 答非所问。人格问题请选 **proj_psychology**。")
        elif collection and "thesis" in collection:
            st.warning("该库偏论文技术内容，人格/MBTI 问题请换心理/工作区知识库。")
        doc_dir = st.text_input("文档目录", value="", placeholder="输入文档目录路径，如 data/docs")

        index_mode = st.radio(
            "索引模式",
            ["skip", "incremental", "force"],
            index=0,
            horizontal=True,
            key="index_mode",
            help=(
                "skip：集合已有数据则整体跳过（默认，保持原行为）；"
                "incremental：按文件指纹增量，只处理新增/变更文件；"
                "force：全量重新嵌入并覆盖写入"
            ),
        )
        if index_mode == "force":
            st.warning("force 模式会对目录内**全部文件**重新嵌入并覆盖写入，耗时较长且会改写已有向量。")

        _write_protected = collection_write_protected(collection)
        if _write_protected:
            st.info(f"`{collection}` 为生产库写保护中，需在 .env 设 ALLOW_WRITE_PROJ=true 才能写入。")

        if st.button("索引文档", disabled=_write_protected):
            if not doc_dir:
                st.warning("请先输入文档目录路径")
            elif not os.path.isdir(doc_dir):
                st.error(f"目录不存在: {doc_dir}")
            else:
                indexer = get_indexer_cached(collection)
                try:
                    if index_mode == "skip":
                        with st.spinner("索引中..."):
                            count = indexer.index_directory(doc_dir)
                        st.success(f"已索引 {count} 个文档块")
                    else:
                        with st.spinner(f"{index_mode} 索引中..."):
                            stats = index_stats_dict(
                                indexer.index_directory_ex(doc_dir, mode=index_mode)
                            )
                        d1, d2, d3, d4 = st.columns(4)
                        d1.metric("新增", stats.get("added", 0))
                        d2.metric("更新", stats.get("updated", 0))
                        d3.metric("跳过", stats.get("skipped", 0))
                        d4.metric("删除", stats.get("deleted", 0))
                        st.caption(f"文件 {stats.get('files', 0)} 个 / 失败 {stats.get('errors', 0)} 个")
                    st.session_state["indexed"] = True
                except PermissionError as e:
                    st.error(f"写保护拦截：{e}")
                except AttributeError:
                    st.error("当前索引器不支持该模式（非 Qdrant 后端），请改用 skip 模式。")
                except Exception as e:
                    st.error(f"索引失败: {e}")

        st.markdown("** 上传文档入库**")
        _types = uploadable_types()
        uploaded_files = st.file_uploader(
            "选择文件（可多选）",
            type=_types,
            accept_multiple_files=True,
            key="kb_uploader",
            help=f"当前可解析格式：{', '.join(_types)}",
        )

        if uploaded_files:
            st.caption(f"已选择 {len(uploaded_files)} 个文件，点击下方按钮入库")

        _done_batches = st.session_state.setdefault("_indexed_upload_batches", [])

        if st.button(
            "上传并增量索引",
            disabled=_write_protected or not uploaded_files,
            key="btn_upload_index",
        ):
            _sig = upload_batch_signature(uploaded_files)
            if _sig in _done_batches:
                st.info("该批文件刚刚已索引过，已跳过重复处理。")
            else:
                _tmpdir = tempfile.mkdtemp(prefix="deeprag_upload_")
                try:
                    saved = 0
                    for uf in uploaded_files:
                        safe_name = Path(getattr(uf, "name", "")).name
                        if not safe_name:
                            continue
                        with open(Path(_tmpdir) / safe_name, "wb") as fh:
                            fh.write(uf.getbuffer())
                        saved += 1

                    if saved == 0:
                        st.warning("没有有效文件可索引")
                    else:
                        indexer = get_indexer_cached(collection)
                        with st.spinner(f"解析并增量入库 {saved} 个文件..."):
                            stats = index_stats_dict(
                                indexer.index_directory_ex(_tmpdir, mode="incremental")
                            )
                        u1, u2, u3, u4 = st.columns(4)
                        u1.metric("新增", stats.get("added", 0))
                        u2.metric("更新", stats.get("updated", 0))
                        u3.metric("跳过", stats.get("skipped", 0))
                        u4.metric("删除", stats.get("deleted", 0))
                        st.caption(f"文件 {stats.get('files', 0)} 个 / 失败 {stats.get('errors', 0)} 个")
                        st.success(f"已入库 {collection}")
                        _done_batches.append(_sig)
                        st.session_state["_indexed_upload_batches"] = _done_batches[-20:]
                        st.session_state["indexed"] = True
                except PermissionError as e:
                    st.error(f"写保护拦截：{e}")
                except AttributeError:
                    st.error("当前索引器不支持增量入库（非 Qdrant 后端）。")
                except Exception as e:
                    st.error(f"上传索引失败: {e}")
                finally:
                    shutil.rmtree(_tmpdir, ignore_errors=True)

    with st.expander("架构说明", expanded=False):
        arch_mode = st.radio("查看架构", ["Enhanced Pipeline", "Agentic ReAct"], key="arch_radio")
        if arch_mode == "Enhanced Pipeline":
            st.markdown("""
            ```
            用户提问 → [1.查询分析] → [2.混合检索] → [3.文档评分(CRAG)]
                → 有relevant → [5.生成] → [6.事实校验(Self-RAG)] → [7.冲突检测] → 输出
                → 无relevant → [4.查询改写] → 回到[2]（纠错循环）
                → 重试耗尽 → [4b.Web兜底] → [5.生成]
            ```
            """)
        else:
            st.markdown("""
            ```
            用户提问 → ┌→ [Agent决策] → 选择工具(vector/exact/graph/web/generate)
                       │    ↓
                       │  [执行检索] → 结果加入文档列表
                       └← 返回Agent决策（ReAct循环，最多N轮）
                            ↓
                        [生成答案] → [事实校验] → 输出
            ```
            """)


# === 延迟导入（缓存重型模块，避免每次交互重新加载）===
# 三个 getter 都套了 @st.cache_resource。原因：Streamlit 的模型是**每次交互
# 都从头重跑整个脚本**，不缓存的话每点一次按钮就要重新 import 一遍 src.graph，
# 连带触发 LLM 客户端与向量库连接的初始化，页面会有肉眼可见的卡顿。
#
# 之所以用 getter 把 import 包起来、而不是在模块层直接 import：让"重"的副作用
# 推迟到真正要用的时候，首屏可以先渲染出来（否则一打开页面就先卡十几秒）。
@st.cache_resource
def get_rag_query():
    """取同步查询入口（src.graph.query），带 Streamlit 资源缓存。"""
    from src.graph import query as rag_query
    return rag_query

@st.cache_resource
def get_rag_stream_query():
    """取流式查询入口（src.graph.stream_query），带 Streamlit 资源缓存。"""
    from src.graph import stream_query
    return stream_query

@st.cache_resource
def get_precision_query():
    """取精准双 Agent 查询入口（src.graph.precision_query），带资源缓存。"""
    from src.graph import precision_query
    return precision_query


# ============================================================================
# v2.9.x 查询容错：瞬时 OS 级错误（如 Windows `[Errno 22] Invalid argument`）
# 会让查询偶发失败。这类错误来自 OS / 第三方库的临时文件与套接字操作，
# 不是管线逻辑缺陷，重试通常即可成功。策略分三层：
#   1) 进程内直连（快，约 10s，复用已缓存的 embedding 模型 / Qdrant 连接）
#   2) 进程内自动重试一次（覆盖绝大多数瞬时错误）
#   3) 隔离子进程执行（慢，约 100s，但不受主进程状态污染；且即使子进程
#      硬崩溃也只损失一次查询，不会拖垮 Streamlit 服务器）
# ============================================================================

def _log_query_error(label: str, exc: BaseException) -> None:
    """把查询异常连同 traceback 落盘，便于真机偶发问题事后定位。"""
    try:
        import traceback as _tb
        os.makedirs("logs", exist_ok=True)
        with open("logs/query_errors.log", "a", encoding="utf-8") as _ef:
            _ef.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} [{label}] ===\n")
            _ef.write(f"{type(exc).__name__}: {exc}\n")
            _ef.write(_tb.format_exc() + "\n")
    except Exception:
        pass


def _is_transient_os_error(exc: BaseException) -> bool:
    """判断是否为可重试的 OS 级瞬时错误（而非业务逻辑错误）。"""
    if isinstance(exc, (OSError, IOError)):
        return True
    text = f"{type(exc).__name__}: {exc}"
    return ("Errno 22" in text or "Invalid argument" in text
            or "Errno 5" in text or "Access is denied" in text)


def _stream_via_subprocess(question, collection_name, max_retries, mode,
                           dialog_turns, timeout: int = 300):
    """在隔离子进程里执行查询，逐行 yield 与 stream_query 同构的 chunk。"""
    import subprocess

    req = {
        "question": question,
        "collection_name": collection_name,
        "mode": mode,
        "max_retries": max_retries,
        "dialog_turns": dialog_turns or [],
        "stream": True,
    }
    req_dir = APP_ROOT / "temp"
    req_dir.mkdir(parents=True, exist_ok=True)
    req_path = req_dir / f"query_req_{os.getpid()}_{int(time.time() * 1000)}.json"
    # 必须 UTF-8 无 BOM，子进程用 json.load 直接读
    req_path.write_text(json.dumps(req, ensure_ascii=False), encoding="utf-8")

    proc = None
    # 子进程 stderr 重定向到文件而非 PIPE：父进程只 drain stdout，若子进程向
    # stderr 大量输出（模型加载日志/库告警）会写满 64KB 管道缓冲区导致死锁；
    # 同时落盘便于排查子进程真实异常。
    _err_path = req_dir / f"query_subproc_{os.getpid()}_{int(time.time() * 1000)}.err"
    _err_fh = open(str(_err_path), "w", encoding="utf-8", errors="replace")
    try:
        proc = subprocess.Popen(
            [sys.executable, "-m", "src.pipeline.query_runner", "--req", str(req_path)],
            cwd=str(APP_ROOT),
            stdout=subprocess.PIPE,
            stderr=_err_fh,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        deadline = time.time() + timeout
        for line in proc.stdout:
            if time.time() > deadline:
                raise TimeoutError(f"子进程查询超时（>{timeout}s）")
            line = line.strip()
            if not line or not line.startswith("{"):
                continue  # 忽略库打印的告警/进度条
            try:
                obj = json.loads(line)
            except Exception:
                continue
            yield obj
        rc = proc.wait(timeout=30)
        if rc != 0:
            stderr_tail = ""
            try:
                with open(str(_err_path), "r", encoding="utf-8", errors="replace") as _ef:
                    _ef.seek(0, 2)
                    _sz = _ef.tell()
                    _ef.seek(max(0, _sz - 1500))
                    stderr_tail = _ef.read()
            except Exception:
                pass
            raise RuntimeError(f"子进程异常退出 rc={rc} {stderr_tail[-800:]}")
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
        try:
            _err_fh.close()
        except Exception:
            pass
        # 注意：不删除 req_path / _err_path。删除会触发部分环境的文件守卫 / 杀软实时
        # 扫描钩子（实测可卡住 10s 以上甚至拖崩进程，见沙箱 safe-delete-bulk-guard 守卫）。
        # 文件仅几字节且按 pid+毫秒 命名不会冲突，留作孤儿文件无害，下次覆盖式写入即可。


def stream_query_with_recovery(question, collection_name, max_retries, mode,
                               dialog_turns, placeholder, stage_placeholder=None):
    """执行流式查询，遇 OS 级瞬时错误自动重试 / 降级到隔离子进程。

    Returns:
        (collected_answer, final_state, label) — label 标明最终走通的路径。
    Raises:
        原始异常（业务错误直接抛出；瞬时错误在三层都失败后抛出）。
    """
    stream_fn = get_rag_stream_query()

    def _inproc():
        """第一/二层：进程内直连流式查询。

        快（约 10 秒），因为复用了已经缓存的 embedding 模型和 Qdrant 连接。
        被调用两次构成"原地重试"——瞬时错误大多第二次就好了。
        """
        return stream_fn(question, collection_name=collection_name,
                         max_retries=max_retries, mode=mode,
                         dialog_turns=dialog_turns)

    def _subproc():
        """第三层：隔离到子进程执行流式查询。

        慢（约 100 秒，要重付一次模型加载与连接建立的成本），但换来两个好处：
            1. 不受主进程已污染的状态影响（瞬时错误的根因常常还在主进程里）
            2. 子进程即使崩掉（segfault 等），主进程 Streamlit 依然活着，
               用户看到的是"这次查询失败"而不是"整个页面挂掉"
        作为代价最高的兜底放在最后。
        """
        return _stream_via_subprocess(question, collection_name, max_retries,
                                      mode, dialog_turns)

    attempts = (("inproc", _inproc), ("inproc-retry", _inproc), ("subprocess", _subproc))

    last_exc = None
    for idx, (label, factory) in enumerate(attempts):
        collected_answer = ""
        final_state = None
        stages = []
        try:
            for chunk in factory():
                ctype = chunk.get("type")
                if ctype == "stage":
                    stages.append(chunk)
                    if stage_placeholder is not None:
                        stage_placeholder.markdown(_render_stage_pills(stages), unsafe_allow_html=True)
                elif ctype == "token":
                    collected_answer += chunk.get("content", "")
                    placeholder.markdown(collected_answer + "▌")
                elif ctype == "metadata":
                    final_state = chunk.get("state")
                elif ctype == "error":
                    raise RuntimeError(chunk.get("message", "子进程执行失败"))
            if isinstance(final_state, dict) and stages:
                final_state["_stages"] = stages
            return collected_answer, final_state, label
        except Exception as exc:
            last_exc = exc
            _log_query_error(label, exc)
            # 业务错误无需重试，直接上抛给调用方展示
            if not _is_transient_os_error(exc):
                raise
            if idx < len(attempts) - 1:
                nxt = attempts[idx + 1][0]
                hint = "隔离子进程（较慢，请稍候）" if nxt == "subprocess" else "重试"
                placeholder.info(f"遇到系统级瞬时错误（{type(exc).__name__}），正在自动{hint}…")

    raise last_exc


# === 顶部状态栏（对齐新版前端单行状态药丸）===
def check_vector_db_health():
    """检查向量数据库状态（汇总全部 collection）"""
    try:
        from src.retrieval.qdrant_retriever import list_collection_stats
        stats = list_collection_stats()
        total_docs = sum(int(s.get("points") or 0) for s in stats)
        return True, "Qdrant", len(stats), total_docs
    except Exception:
        try:
            from src.config import get_chroma_client
            client = get_chroma_client()
            client.heartbeat()
            cols = client.list_collections()
            total_docs = sum(c.count() for c in cols)
            return True, "ChromaDB", len(cols), total_docs
        except Exception:
            return False, "None", 0, 0


db_ok, db_type, db_cols, db_docs = check_vector_db_health()

_ENV_KEY_BY_BACKEND = {
    "cerebras": "CEREBRAS_API_KEY",
    "groq": "GROQ_API_KEY",
    "siliconcloud": "SILICONFLOW_API_KEY",
    "zhipu": "ZHIPU_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
}
_env_key_name = _ENV_KEY_BY_BACKEND.get(llm_backend, "")
_has_key = bool(
    cerebras_key or groq_key or zhipu_key or anthropic_key or openai_key or siliconflow_key
    or (_env_key_name and os.environ.get(_env_key_name))
    or llm_backend in ("ollama", "lmstudio", "none")
)

import html as _html_top
from src.security.api_auth import is_auth_enabled as _api_auth_enabled
_side_card_slot.markdown(
    f'<div class="dr-side-card">'
    f'  <div class="dr-side-row"><span>后端</span><b>{_html_top.escape(str(db_type))}</b></div>'
    f'  <div class="dr-side-row"><span>集合</span><b>{_html_top.escape(str(collection))}</b></div>'
    f'  <div class="dr-side-row"><span>向量数</span><b>{db_docs:,}</b></div>'
    f'  <div class="dr-side-row"><span>鉴权</span><b>{"API Key" if _api_auth_enabled() else "开发模式"}</b></div>'
    f'</div>',
    unsafe_allow_html=True,
)
_db_pill = (
    f'<span class="dr-pill"><span class="dr-dot-ok">●</span> 向量库 <b>{db_type} {db_cols}集合/{db_docs}篇</b></span>'
    if db_ok else
    '<span class="dr-pill"><span class="dr-dot-warn">●</span> 向量库 <b>未连接</b></span>'
)
_key_pill = (
    '<span class="dr-pill"><span class="dr-dot-ok">●</span> 密钥 <b>已就绪</b></span>'
    if _has_key else
    '<span class="dr-pill"><span class="dr-dot-warn">●</span> 密钥 <b>未配置（可用规则检索）</b></span>'
)
st.markdown(
    f'<div class="dr-topbar">'
    f'  <div class="dr-brand"><span class="mark">◈</span><span class="name">DeepRAG</span><span class="ver">v2.9.x</span></div>'
    f'  <div class="dr-pills">'
    f'    {_db_pill}'
    f'    <span class="dr-pill">模型 <b>{_html_top.escape(str(llm_backend))}/{_html_top.escape(str(llm_model or "rule"))}</b></span>'
    f'    {_key_pill}'
    f'    <span class="dr-pill">集合 <b>{_html_top.escape(str(collection))}</b></span>'
    f'    <span class="dr-pill">模式 <b>{_html_top.escape(str(mode))}</b></span>'
    f'  </div>'
    f'</div>',
    unsafe_allow_html=True,
)
if not db_ok:
    st.error("向量数据库未连接！请确保 Qdrant 服务或云端配置可访问。")

# ========================================
# 视图 1: ⌘ 问答台（对话式主界面）
# ========================================
if nav_view == "⌘ 问答台":
    if "dialog_turns" not in st.session_state:
        st.session_state["dialog_turns"] = []
    if "qa_messages" not in st.session_state:
        st.session_state["qa_messages"] = []

    st.markdown("### 问答台")
    hc_sub, hc_s1, hc_s2, hc_s3, hc_btn = st.columns([4.6, 0.9, 1.2, 1.2, 1.0], vertical_alignment="center")
    with hc_sub:
        st.caption("检索 → 判分 → 生成 → 事实校验。引用可展开原文，执行轨迹可折叠查看。")
    with hc_s1:
        use_stream = st.checkbox("流式", value=True, key="opt_stream_qa")
    with hc_s2:
        use_memory = st.checkbox("多轮记忆", value=True, key="opt_mem_qa")
    with hc_s3:
        queue_mode = st.checkbox("队列模式", value=False, key="opt_queue_qa")
    with hc_btn:
        if st.button("新会话", key="btn_new_chat_qa"):
            st.session_state["qa_messages"] = []
            st.session_state["dialog_turns"] = []
            st.rerun()

    input_mode = "队列模式" if queue_mode else "单次查询"

    # === 队列模式（v2.9.2：完整增删改查 + 勾选处理）===
    # 队列是"问题池 + 结果池"两个列表，都放在 session_state 里跨 rerun 存活。
    # 三个状态键的职责：
    #     q_queue      —— 待处理的问题列表
    #     q_results    —— 已完成的问答结果
    #     q_processing —— 是否正在跑批（用于禁用按钮，防止并发提交）
    if input_mode == "队列模式":
        # 初始化队列状态
        if "q_queue" not in st.session_state:
            st.session_state["q_queue"] = []
        if "q_results" not in st.session_state:
            st.session_state["q_results"] = []
        if "q_processing" not in st.session_state:
            st.session_state["q_processing"] = False

        # 添加问题（带去重 + 相似度检测 + 快速多次点击确认）
        def _text_similarity(a: str, b: str) -> tuple:
            """文本相似度（综合：Jaccard + 子串包含）

            用来在往队列里加问题时提示"这条和已有的很像"，避免用户
            无意中重复提问、白跑一轮 LLM。

            两级判据，命中即返回：
                1. 归一化后完全相同 → 1.0
                2. 互为子串且长度比例够大 → 0.95（"包含关系"）
                   阈值随短串长度变化：短串 ≥3 字要求占比 >30%，
                   ≥2 字则要求 >50%——因为短串占一个长句的比例天然就小，
                   用同一个阈值会把"你好"和"你好世界"这种误判成重复。
                3. 都不命中 → 退到字符级 Jaccard 相似度

            注意这是**中文场景的近似算法**：按单字拆集合而非分词，
            所以语序不同但意思相同的句子会被判为不相似。用作提示足够，
            不该拿它做去重判定。

            Returns:
                (similarity: float, reason: str)
            """
            if not a or not b:
                return 0.0, ""

            a_lower = a.lower().strip()
            b_lower = b.lower().strip()

            # 完全相同
            if a_lower == b_lower:
                return 1.0, "完全相同"

            # 子串包含检测（只要一方包含另一方就触发）
            if a_lower in b_lower or b_lower in a_lower:
                shorter = min(len(a_lower), len(b_lower))
                longer = max(len(a_lower), len(b_lower))
                ratio = shorter / longer if longer > 0 else 0
                # 短串>=3字符且占比>30%，或短串>=2字符且占比>50%
                if (shorter >= 3 and ratio >= 0.3) or (shorter >= 2 and ratio >= 0.5):
                    return 0.95, "包含关系"

            # Jaccard 字符级相似度
            set_a = set(a_lower)
            set_b = set(b_lower)
            intersection = len(set_a & set_b)
            union = len(set_a | set_b)
            jaccard = intersection / union if union > 0 else 0.0

            return jaccard, "字符相似"

        def _find_most_similar(query: str, queue: list) -> tuple:
            """找出队列中与 query 最相似的问题"""
            best_sim = 0.0
            best_text = ""
            best_reason = ""
            for q in queue:
                q_text = q["text"] if isinstance(q, dict) else q
                sim, reason = _text_similarity(query, q_text)
                if sim > best_sim:
                    best_sim = sim
                    best_text = q_text
                    best_reason = reason
            return best_sim, best_text, best_reason

        # 初始化点击状态
        if "q_click_state" not in st.session_state:
            st.session_state["q_click_state"] = {"count": 0, "query": "", "timestamp": 0}

        col_input, col_add = st.columns([4, 1])
        with col_input:
            new_q = st.text_input("输入问题", key="queue_input", placeholder="输入问题后点击添加")
        with col_add:
            st.write("")  # 对齐
            if st.button("添加", type="primary") and new_q.strip():
                existing_texts = [q["text"] if isinstance(q, dict) else q for q in st.session_state["q_queue"]]

                # 完全重复
                if new_q.strip() in existing_texts:
                    st.warning("该问题已在队列中")
                else:
                    # 相似度检测
                    sim, sim_text, reason = _find_most_similar(new_q.strip(), st.session_state["q_queue"])

                    # 根据相似度决定需要点击次数
                    if sim >= 0.75:
                        required_clicks = 3 if sim >= 0.9 else 2
                        cs = st.session_state["q_click_state"]
                        now = time.time()

                        if cs["query"] == new_q.strip() and now - cs["timestamp"] < 1.0:
                            # 同一问题，1秒内连续点击
                            cs["count"] += 1
                            cs["timestamp"] = now

                            if cs["count"] >= required_clicks:
                                # 点击完成，添加
                                st.session_state["q_queue"].append({"text": new_q.strip(), "selected": True})
                                cs["count"] = 0
                                cs["query"] = ""
                                st.rerun()
                            else:
                                remaining = required_clicks - cs["count"]
                                st.warning(f"相似度 {sim:.0%}（{reason}，与「{sim_text[:20]}」），快速点击 {remaining} 次确认（1秒内）")
                        else:
                            # 新问题或超时（>1秒），重置计数
                            cs["count"] = 1
                            cs["query"] = new_q.strip()
                            cs["timestamp"] = now
                            remaining = required_clicks - 1
                            st.warning(f"相似度 {sim:.0%}（{reason}，与「{sim_text[:20]}」），快速点击 {remaining} 次确认（1秒内）")
                    else:
                        # 正常添加
                        st.session_state["q_queue"].append({"text": new_q.strip(), "selected": True})
                        st.session_state["q_click_state"] = {"count": 0, "query": "", "timestamp": 0}
                        st.rerun()

        n_pending = len(st.session_state["q_queue"])
        n_selected = sum(1 for q in st.session_state["q_queue"] if q.get("selected", True))

        # 操作按钮行
        col_sel_all, col_sel_none, col_del_sel, col_clear_done = st.columns(4)
        with col_sel_all:
            if st.button("全选", disabled=(n_pending == 0)):
                for q in st.session_state["q_queue"]:
                    q["selected"] = True
                st.rerun()
        with col_sel_none:
            if st.button("全不选", disabled=(n_pending == 0)):
                for q in st.session_state["q_queue"]:
                    q["selected"] = False
                st.rerun()
        with col_del_sel:
            if st.button("删除选中", disabled=(n_selected == 0)):
                st.session_state["q_queue"] = [q for q in st.session_state["q_queue"] if not q.get("selected", True)]
                st.rerun()
        with col_clear_done:
            if st.button("清空已完成"):
                st.session_state["q_results"] = []
                st.rerun()

        # 处理按钮行
        col_process_sel, col_process_all = st.columns(2)
        with col_process_sel:
            if st.button(f"▶️ 处理选中 ({n_selected}个)", disabled=(n_selected == 0), type="primary"):
                st.session_state["q_process_mode"] = "selected"
                st.session_state["q_processing"] = True
                st.rerun()
        with col_process_all:
            if st.button(f"全部处理 ({n_pending}个)", disabled=(n_pending == 0)):
                st.session_state["q_process_mode"] = "all"
                st.session_state["q_processing"] = True
                st.rerun()

        # 执行处理
        if st.session_state.get("q_processing"):
            import importlib
            import src.config
            importlib.reload(src.config)

            mode_sel = st.session_state.get("q_process_mode", "all")
            if mode_sel == "selected":
                to_process = [q for q in st.session_state["q_queue"] if q.get("selected", True)]
            else:
                to_process = list(st.session_state["q_queue"])

            if not to_process:
                st.warning("没有需要处理的问题")
                st.session_state["q_processing"] = False
                st.rerun()

            if mode == "precision":
                rag_fn = get_precision_query()
            else:
                rag_fn = get_rag_query()

            total = len(to_process)
            progress = st.progress(0, f"处理中... 0/{total}")

            for i, q_item in enumerate(to_process):
                q = q_item["text"] if isinstance(q_item, dict) else q_item
                t0 = time.time()
                with st.spinner(f"[{i+1}/{total}] {q[:50]}..."):
                    try:
                        if mode == "precision":
                            _pc = st.session_state.get("precision_config", "cross_fast")
                            _pmodels = {"cross_fast": ("THUDM/GLM-Z1-9B-0414","glm-4-flash","glm-4-flash"),
                                        "flash_dual": ("glm-4-flash","glm-4-flash","glm-4-flash"),
                                        "cross": ("THUDM/GLM-Z1-9B-0414","glm-4-flash","glm-4-flash"),
                                        "z1_dual": ("THUDM/GLM-Z1-9B-0414","THUDM/GLM-Z1-9B-0414","glm-4-flash")}
                            _ma,_mb,_mc = _pmodels.get(_pc, _pmodels["cross_fast"])
                            _sc = st.session_state.get("precision_strategy", "socratic_concise")
                            _smap = {"socratic_concise": ("socratic","concise"),
                                     "direct_analytical": ("direct","analytical"),
                                     "cot_concise": ("chain_of_thought","concise"),
                                     "socratic_analytical": ("socratic","analytical")}
                            _sa,_sb = _smap.get(_sc, _smap["socratic_concise"])
                            _fast = st.session_state.get("precision_fast", True)
                            result = rag_fn(q, collection_name=collection, max_retries=max_retries,
                                           model_a=_ma, model_b=_mb, compare_model=_mc,
                                           strategy_a=_sa, strategy_b=_sb, fast_mode=_fast)
                        else:
                            result = rag_fn(
                                q,
                                collection_name=collection,
                                max_retries=max_retries,
                                mode=mode,
                                dialog_turns=st.session_state.get("dialog_turns") or [],
                            )
                    except Exception as e:
                        result = {"question": q, "answer": f"查询失败：{e}", "error": str(e)}
                result["_elapsed"] = time.time() - t0
                st.session_state["q_results"].append((q, result))
                # 写入会话记忆，供后续队列问题借鉴
                _ans = (result or {}).get("answer") or ""
                if _ans and "查询失败" not in _ans:
                    turns = list(st.session_state.get("dialog_turns") or [])
                    turns.append({"q": q, "a": _ans})
                    st.session_state["dialog_turns"] = turns[-5:]

                # 从队列移除已处理的
                st.session_state["q_queue"] = [x for x in st.session_state["q_queue"]
                                                if (x["text"] if isinstance(x, dict) else x) != q]

                # 保存到历史
                try:
                    from src.ui.history_manager import save_qa
                    save_qa(q, result.get("answer", ""), mode,
                            metrics=result, citations=result.get("citations", []))
                except Exception:
                    pass

                progress.progress((i + 1) / total, f"处理中... {i+1}/{total}")

            st.session_state["q_processing"] = False
            st.rerun()

        # 显示待处理队列（带勾选框和删除按钮）
        if st.session_state["q_queue"]:
            st.markdown(f"### 待处理队列 ({n_pending}个，已选{n_selected}个)")
            for i, q_item in enumerate(st.session_state["q_queue"]):
                q_text = q_item["text"] if isinstance(q_item, dict) else q_item
                col_check, col_text, col_edit, col_del = st.columns([0.5, 3, 0.5, 0.5])
                with col_check:
                    new_sel = st.checkbox("", value=q_item.get("selected", True), key=f"sel_{i}", label_visibility="collapsed")
                    if new_sel != q_item.get("selected", True):
                        q_item["selected"] = new_sel
                        st.rerun()
                with col_text:
                    st.text(f"{i+1}. {q_text}")
                with col_edit:
                    if st.button("编辑", key=f"edit_{i}"):
                        st.session_state[f"editing_{i}"] = True
                        st.rerun()
                with col_del:
                    if st.button("删除", key=f"del_{i}"):
                        st.session_state["q_queue"].pop(i)
                        st.rerun()

                # 编辑模式
                if st.session_state.get(f"editing_{i}"):
                    new_text = st.text_input("编辑问题", value=q_text, key=f"edit_input_{i}")
                    col_save, col_cancel = st.columns(2)
                    with col_save:
                        if st.button("保存", key=f"save_{i}"):
                            st.session_state["q_queue"][i]["text"] = new_text
                            st.session_state[f"editing_{i}"] = False
                            st.rerun()
                    with col_cancel:
                        if st.button("↩️ 取消", key=f"cancel_{i}"):
                            st.session_state[f"editing_{i}"] = False
                            st.rerun()

        # 显示已完成结果
        if st.session_state["q_results"]:
            st.markdown(f"### 已完成 ({len(st.session_state['q_results'])}个)")
            for i, (q, result) in enumerate(st.session_state["q_results"]):
                answer = result.get("answer", "") if result else "（无结果）"
                r_elapsed = result.get("_elapsed", 0) if result else 0
                with st.expander(f"Q{i+1}: {q[:60]} ({r_elapsed:.1f}s)", expanded=(i == len(st.session_state["q_results"]) - 1)):
                    render_answer(answer)

                    if result:
                        m1, m2, m3, m4 = st.columns(4)
                        r_answer = result.get("answer", "")
                        r_relevant = result.get("relevant_count", 0)
                        r_halluc = result.get("hallucination_score", 0)
                        if r_relevant == 0 and (len(r_answer) < 20 or "未找到" in r_answer):
                            r_cred = 0.0
                        else:
                            r_cred = 1 - r_halluc
                        m1.metric("可信度", f"{r_cred:.0%}")
                        m2.metric("引用数", len(result.get("citations", [])))
                        m3.metric("相关文档", r_relevant)
                        m4.metric("耗时", f"{r_elapsed:.1f}s")

                        # v2.9.1: 用户反馈按钮
                        fb_col1, fb_col2, fb_col3 = st.columns([1, 1, 3])
                        if fb_col1.button("有帮助", key=f"fb_up_{i}"):
                            from src.evaluation.llm_judge import record_feedback
                            record_feedback(q, answer, "up", result.get("mode", "enhanced"))
                            st.success("感谢反馈！")
                        if fb_col2.button("需改进", key=f"fb_down_{i}"):
                            from src.evaluation.llm_judge import record_feedback
                            record_feedback(q, answer, "down", result.get("mode", "enhanced"))
                            st.info("感谢反馈，我们会持续改进")

                        # 思考过程：执行历史
                        history = result.get("history", [])
                        if history:
                            with st.expander(f"思考过程（{len(history)}步）"):
                                for h in history:
                                    st.text(f"  → {map_step_name(h)}")

                        # 引用详情
                        citations = result.get("citations", [])

        st.stop()

    # === 单次对话模式（对齐前端对话气泡 + 阶段耗时药丸 + 校验卡）===
    import html as _html_msg

    qa_msgs = st.session_state.get("qa_messages") or []
    if not qa_msgs:
        st.markdown(
            '<div class="dr-empty">'
            '<div style="font-size:16px;font-weight:600;color:#e9e7e1;margin-bottom:6px">还没有对话</div>'
            '<div style="font-size:13px;color:#8a867e">先问一句或点下方示例问题，系统将展示实时检索阶段耗时、证据引用与事实校验状态。</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    for m in qa_msgs:
        if m.get("role") == "user":
            st.markdown(
                f'<div class="dr-user-row"><div class="dr-user-bubble">{_html_msg.escape(str(m.get("content", "")))}</div></div>',
                unsafe_allow_html=True,
            )
        else:
            _render_chat_assistant_turn(m)

    # 一键对比演示预设（覆盖同域精确命中 / 跨概念多路融合 / 域外触发拒答）
    _samples = [
        ("精确命中 · INTJ 堆栈", "INTJ 的功能堆栈与认知特点是什么？"),
        ("跨概念融合 · MBTI与九型", "请结合知识库说明 MBTI 与九型人格如何互补，各自判型阈值是多少？"),
        ("域外拒答 · 幻觉防线", "本知识库里有没有介绍量子纠缠实验设备型号？"),
    ]
    st.caption("一键演示 · 90 秒看懂同域命中、多文档融合与域外拒答边界（点击直接运行）")
    scols = st.columns(len(_samples))
    clicked_sample = None
    for s_idx, (s_lbl, s_txt) in enumerate(_samples):
        if scols[s_idx].button(s_lbl, key=f"sample_q_{s_idx}", use_container_width=True):
            clicked_sample = s_txt

    chat_prompt = st.chat_input("问点什么…（按回车发送）")
    pending_question = chat_prompt or clicked_sample

    if pending_question:
        question = pending_question.strip()
        st.session_state["qa_messages"].append({"role": "user", "content": question})
        st.markdown(
            f'<div class="dr-user-row"><div class="dr-user-bubble">{_html_msg.escape(question)}</div></div>',
            unsafe_allow_html=True,
        )

        # 确保索引（跳过已有数据的集合）
        indexer = get_indexer_cached(collection)
        if not indexer.is_already_indexed():
            if doc_dir and os.path.isdir(doc_dir):
                with st.spinner("首次索引中..."):
                    count = indexer.index_directory(doc_dir)
                if count > 0:
                    st.info(f"索引了 {count} 个文档块")
            else:
                st.warning(
                    f"知识库 `{collection}` 当前为空（0 篇文档），本次回答将不会有知识库依据。"
                )

        import importlib
        import src.config
        importlib.reload(src.config)

        start_time = time.time()
        final_state = None
        collected_answer = ""
        _dialog_turns = list(st.session_state.get("dialog_turns") or []) if use_memory else []

        try:
            if use_stream and mode not in ("agentic_react", "precision"):
                stage_placeholder = st.empty()
                answer_placeholder = st.empty()

                with st.spinner("检索与生成中..."):
                    collected_answer, final_state, _path = stream_query_with_recovery(
                        question,
                        collection_name=collection,
                        max_retries=max_retries,
                        mode=mode,
                        dialog_turns=_dialog_turns,
                        placeholder=answer_placeholder,
                        stage_placeholder=stage_placeholder,
                    )
                answer_placeholder.empty()
                if _path != "inproc":
                    st.info(f"首次执行遇到系统级瞬时错误，已通过 `{_path}` 自动恢复。")
            elif mode == "precision":
                _pc = st.session_state.get("precision_config", "cross_fast")
                _precision_models = {
                    "cross_fast": ("THUDM/GLM-Z1-9B-0414", "glm-4-flash", "glm-4-flash"),
                    "flash_dual": ("glm-4-flash", "glm-4-flash", "glm-4-flash"),
                    "cross": ("THUDM/GLM-Z1-9B-0414", "glm-4-flash", "glm-4-flash"),
                    "z1_dual": ("THUDM/GLM-Z1-9B-0414", "THUDM/GLM-Z1-9B-0414", "glm-4-flash"),
                }
                _ma, _mb, _mc = _precision_models.get(_pc, _precision_models["cross_fast"])
                _sc = st.session_state.get("precision_strategy", "socratic_concise")
                _strategy_map = {
                    "socratic_concise": ("socratic", "concise"),
                    "direct_analytical": ("direct", "analytical"),
                    "cot_concise": ("chain_of_thought", "concise"),
                    "socratic_analytical": ("socratic", "analytical"),
                }
                _sa, _sb = _strategy_map.get(_sc, _strategy_map["socratic_concise"])
                _fast = st.session_state.get("precision_fast", True)
                with st.spinner("双Agent并行生成中..."):
                    precision_fn = get_precision_query()
                    final_state = precision_fn(
                        question,
                        collection_name=collection,
                        max_retries=max_retries,
                        model_a=_ma,
                        model_b=_mb,
                        compare_model=_mc,
                        strategy_a=_sa,
                        strategy_b=_sb,
                        fast_mode=_fast,
                    )
                collected_answer = final_state.get("answer", "")
            else:
                try:
                    from src.retrieval.collection_router import collection_conflicts_with_query
                    _c, _msg, _sug = collection_conflicts_with_query(question, collection)
                    if _c and _sug and _sug != collection:
                        st.warning(f"已自动换库：**{collection}** → **{_sug}**（{_msg}）")
                        collection = _sug
                except Exception:
                    pass
                with st.spinner(f"{'ReAct Agent' if mode == 'agentic_react' else 'Pipeline'} 运行中..."):
                    rag_query_fn = get_rag_query()
                    final_state = rag_query_fn(
                        question,
                        collection_name=collection,
                        max_retries=max_retries,
                        mode=mode,
                        dialog_turns=_dialog_turns,
                    )
                collected_answer = final_state.get("answer", "")
        except Exception as e:
            import traceback as _tb
            _err_msg = f"查询失败: {str(e)[:300]}"
            try:
                os.makedirs("logs", exist_ok=True)
                with open("logs/query_errors.log", "a", encoding="utf-8") as _ef:
                    _ef.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n{_err_msg}\n{_tb.format_exc()}\n")
            except Exception:
                pass
            st.error(_err_msg)
            with st.expander("详细错误"):
                st.code(_tb.format_exc())
            st.stop()

        elapsed = time.time() - start_time
        final_state = final_state or {}
        ans_final = (collected_answer or final_state.get("answer") or "").strip()

        if ans_final:
            try:
                from src.ui.history_manager import save_qa
                save_qa(question, ans_final, mode, metrics=final_state, citations=final_state.get("citations", []))
            except Exception as e:
                st.warning(f"历史保存失败: {e}")
            if use_memory:
                turns = list(st.session_state.get("dialog_turns") or [])
                turns.append({"q": question, "a": ans_final})
                st.session_state["dialog_turns"] = turns[-5:]

        assistant_msg = {
            "role": "assistant",
            "answer": ans_final,
            "elapsed": elapsed,
            "model": llm_model or llm_backend,
            "stages": final_state.get("_stages") or [],
            "citations": final_state.get("citations") or [],
            "relevant_count": int(final_state.get("relevant_count") or 0),
            "hallucination_score": float(final_state.get("hallucination_score") or 0.0),
            "fact_check_passed": final_state.get("fact_check_passed", True),
            "fact_check_skipped": bool(final_state.get("fact_check_skipped")),
            "fact_check_confidence": final_state.get("fact_check_confidence", None),
            "no_knowledge": bool(final_state.get("no_knowledge")),
            "history": final_state.get("history") or [],
            "unsupported_claims": final_state.get("unsupported_claims") or [],
            "conflicts": final_state.get("conflicts") or [],
        }
        st.session_state["qa_messages"].append(assistant_msg)
        st.rerun()


# ========================================
# 视图 2: ↺ 历史记录
# ========================================
elif nav_view == "↺ 历史记录":
    st.header("问答历史")

    from src.ui.history_manager import load_history, search_history, clear_history, get_history_stats

    # 统计信息
    stats = get_history_stats()
    col1, col2, col3 = st.columns(3)
    col1.metric("总记录数", stats.get("total", 0))
    col2.metric("检索模式", ", ".join(stats.get("modes", {}).keys()) or "N/A")
    avg_hallu = stats.get("avg_metrics", {}).get("hallucination_score", 0)
    # v2.6修复：平均可信度也考虑无答案记录
    if isinstance(avg_hallu, (int, float)):
        avg_cred = max(0, 1 - avg_hallu)
    else:
        avg_cred = None
    col3.metric("平均可信度", f"{avg_cred:.0%}" if avg_cred is not None else "N/A")

    st.markdown("---")

    # 搜索栏
    search_col, clear_col = st.columns([4, 1])
    with search_col:
        keyword = st.text_input("搜索历史记录", placeholder="输入关键词...")
    with clear_col:
        st.write("")  # 占位对齐
        confirm_clear = st.checkbox("确认操作", key="confirm_clear_hist")
        if st.button("清空历史", disabled=not confirm_clear):
            clear_history()
            st.success("历史记录已清空")
            st.rerun()

    # 历史列表
    if keyword:
        records = search_history(keyword)
        st.caption(f"找到 {len(records)} 条匹配记录")
    else:
        records = load_history(limit=50)

    if not records:
        st.info("暂无历史记录，在「问答」Tab中提问后会自动保存")
    else:
        for record in reversed(records):
            ts = record.get("timestamp", "")[:19]
            q = record.get("question", "")[:60]
            with st.expander(f"[{ts}] {q}..."):
                st.markdown(f"**问题**: {record.get('question', '')}")
                st.markdown(f"**回答**: {record.get('answer', '')}")
                st.caption(f"模式: {record.get('mode', 'unknown')}")

                metrics = record.get("metrics", {})
                if metrics:
                    mc1, mc2, mc3, mc4 = st.columns(4)
                    # v2.6修复：历史记录可信度计算
                    hist_relevant = metrics.get("relevant_count", 0)
                    hist_halluc = metrics.get("hallucination_score", 0)
                    hist_answer = record.get("answer", "")
                    if hist_relevant == 0 and (len(hist_answer) < 20 or "未找到" in hist_answer):
                        hist_cred = 0.0
                    else:
                        hist_cred = 1 - hist_halluc
                    mc1.metric("可信度", f"{hist_cred:.0%}")
                    mc2.metric("引用数", len(metrics.get("citations", [])))
                    mc3.metric("相关文档", metrics.get("relevant_count", 0))
                    mc4.metric("事实校验", _fc_label(metrics))


# ========================================
# Tab 3: 🗄️ 向量DB管理
# ========================================
# 这是全应用**唯一会写向量库的地方**，因此也是风险最集中的一处：
#     · 上传索引   —— 走 uploadable_types 白名单 + upload_batch_signature 去重
#     · 写保护     —— proj_* 库默认只读，需 ALLOW_WRITE_PROJ=true 才放行
#     · 删除集合   —— 破坏性操作，必须确认
# 改这个 Tab 时请优先考虑"误操作会造成什么"，而不是"功能全不全"。
elif nav_view == "▤ 向量库":
    st.header("向量数据库管理")

    from src.ui.vector_db_manager import (
        get_db_info, list_collections, get_collection_docs,
        delete_collection, delete_document, collection_stats
    )

    # 数据库概要
    db_info = get_db_info()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("数据库路径", db_info.get("db_path", "unknown").split("/")[-1] if db_info.get("db_path") else "N/A")
    col2.metric("Collection数", db_info.get("total_collections", 0))
    col3.metric("文档总数", db_info.get("total_docs", 0))
    col4.metric("DB大小", f"{db_info.get('db_size_mb', 0)} MB")

    st.markdown("---")

    # Collection 列表
    st.subheader("Collections")
    collections = list_collections()

    if not collections:
        st.info("暂无Collection，请在侧边栏索引文档")
    else:
        for col_info in collections:
            name = col_info.get("name", "unknown")
            count = col_info.get("count", 0)
            with st.expander(f"{name} ({count} 文档)"):
                if col_info.get("sample_doc"):
                    st.text(f"样本文档: {col_info['sample_doc'][:100]}...")

                # 采样统计：schema 版本分布 / 写保护 / 样本来源
                try:
                    cstats = collection_stats(name)
                except Exception as e:
                    cstats = {"error": str(e)}
                if cstats.get("error"):
                    st.caption(f"统计不可用: {cstats['error'][:120]}")
                else:
                    s1, s2, s3, s4 = st.columns(4)
                    s1.metric("向量数", cstats.get("points", 0))
                    s2.metric(f"schema v{cstats.get('schema_version', 2)}+", cstats.get("schema_current", 0))
                    s3.metric("老数据", cstats.get("schema_legacy", 0))
                    s4.metric("写保护", "开启" if cstats.get("write_protected") else "关闭")
                    st.caption(f"采样 {cstats.get('sampled', 0)} 条 · 后端 {cstats.get('backend', '?')}")
                    if cstats.get("write_protected"):
                        st.info("生产库写保护中，需在 .env 设 ALLOW_WRITE_PROJ=true")
                    if cstats.get("sources"):
                        st.markdown("**样本来源（最多 20 个）:**")
                        for src in cstats["sources"]:
                            st.text(f"  • {src}")

                # 文档预览
                docs = get_collection_docs(name, limit=10)
                if docs:
                    st.markdown("**文档预览:**")
                    for doc in docs:
                        doc_text = doc.get("document", "")[:100]
                        st.text(f"  ID: {doc.get('id', '?')} | {doc_text}...")

                # 删除操作
                confirm_del = st.checkbox("确认删除", key=f"confirm_del_{name}")
                if st.button(f"删除Collection", key=f"del_{name}", disabled=not confirm_del):
                    if delete_collection(name):
                        st.success(f"已删除 {name}")
                        st.rerun()
                    else:
                        st.error("删除失败")


# ========================================
# Tab 4: 📊 评估报告
# ========================================
# 展示 evaluation/ 产出的历史评测报告（多学科 / 意图 / E2E 等）。
# 注意**口径**：这些都是自建题集 + 离线启发式评分，不是官方 RAGAS 云分数、
# 也不是生产 SLA。展示时必须带上题集规模与口径说明，否则数字会被误读成
# "通用准确率"——这是项目明确禁止的说法（见 docs/审计真相表_P0.md）。
elif nav_view == "▦ 评估报告":
    st.header("评估报告")

    from src.ui.evaluation_engine import EvaluationEngine, METRIC_WEIGHTS, METRIC_GROUPS

    engine = EvaluationEngine()

    # 指标权重展示（纯 HTML 表渲染，避免 Canvas DataFrame 在云端变空框）
    st.subheader("22指标权重体系")
    _render_kv_table(list(METRIC_WEIGHTS.items()), "指标", "权重(%)")

    st.markdown("---")

    # 单次评估
    st.subheader("单次查询评估")
    eval_question = st.text_input("输入评估问题", value="DeepRAG 中 BM25 与向量检索如何通过 RRF 融合，各自有什么互补优势？", key="eval_q")

    if st.button("运行评估"):
        # 确保索引（跳过已有数据的集合）
        indexer = get_indexer_cached(collection)
        if not indexer.is_already_indexed():
            if doc_dir and os.path.isdir(doc_dir):
                with st.spinner("首次索引中..."):
                    indexer.index_directory(doc_dir)

        with st.spinner("执行查询并评估..."):
            import importlib
            import src.config
            importlib.reload(src.config)

            start = time.time()
            try:
                rag_query_fn = get_rag_query()
                state = rag_query_fn(eval_question, collection_name=collection, mode=mode)
                elapsed = time.time() - start

                contexts = [d.get("content", d.get("text", "")) for d in state.get("graded_docs", [])]
                eval_result = engine.evaluate(
                    state=state,
                    response_time=elapsed,
                    question=eval_question,
                    answer=state.get("answer", ""),
                    contexts=contexts,
                )
            except Exception as e:
                st.error(f"评估失败: {str(e)[:300]}")
                st.stop()

        # 总分
        st.metric("综合评分", f"{eval_result['overall_score']}/100",
                   delta=f"{eval_result['metric_count']}/{eval_result['total_metrics']} 指标可用")

        # 分组得分雷达图
        group_scores = eval_result.get("group_scores", {})
        if group_scores:
            import plotly.graph_objects as go

            labels = list(group_scores.keys())
            values = list(group_scores.values())

            fig_radar = go.Figure(data=go.Scatterpolar(
                r=values + [values[0]] if values else [0],
                theta=labels + [labels[0]] if labels else ["N/A"],
                fill='toself',
                fillcolor='rgba(140, 190, 194, 0.22)',
                line=dict(color='#8cbec2'),
                name='DeepRAG'
            ))
            fig_radar.update_layout(
                polar=dict(
                    bgcolor='rgba(0,0,0,0)',
                    radialaxis=dict(visible=True, range=[0, 100], gridcolor='rgba(255,255,255,0.12)'),
                    angularaxis=dict(gridcolor='rgba(255,255,255,0.12)'),
                ),
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e9e7e1'),
                title="分组评分雷达图",
                height=400,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        # 详细指标
        st.markdown("**详细指标:**")
        metrics_dict = eval_result.get("metrics", {})
        if metrics_dict:
            _render_kv_table(
                [(k, round(v * 100, 1)) for k, v in metrics_dict.items() if isinstance(v, (int, float))],
                "指标",
                "得分(0-100)",
            )

    # 历史趋势线（可信度趋势）
    st.markdown("---")
    st.subheader("历史评估趋势")
    from src.ui.history_manager import load_history
    history = load_history(limit=100)
    if history:
        scores = [r.get("metrics", {}).get("hallucination_score", 0) for r in history if r.get("metrics")]
        if scores:
            import plotly.graph_objects as go
            fig_line = go.Figure(data=go.Scatter(
                y=[1 - s for s in scores],
                mode='lines+markers',
                name='可信度',
                line=dict(color='#8cbec2'),
            ))
            fig_line.update_layout(
                title="可信度趋势",
                xaxis_title="查询序号",
                yaxis_title="可信度",
                paper_bgcolor='rgba(0,0,0,0)',
                plot_bgcolor='rgba(0,0,0,0)',
                font=dict(color='#e9e7e1'),
                height=300,
            )
            st.plotly_chart(fig_line, use_container_width=True)
        else:
            st.info("暂无评估数据")
    else:
        st.info("暂无历史记录")

    # v2.9.1: LLM-as-Judge 评测
    st.markdown("---")
    st.subheader("LLM-as-Judge 5维度评测")

    judge_col1, judge_col2 = st.columns([2, 1])

    with judge_col1:
        judge_question = st.text_input(
            "输入评测问题",
            value="DeepRAG 中 BM25 与向量检索如何通过 RRF 融合，各自有什么互补优势？",
            key="judge_q",
            help="LLM裁判将从5个维度评估答案质量",
        )

    with judge_col2:
        use_golden = st.checkbox("使用Golden Test Set", value=False, key="use_golden_judge")

    if st.button("运行LLM-as-Judge", key="run_judge"):
        if use_golden:
            # 批量评估Golden Test Set
            with st.spinner("正在批量评估Golden Test Set（可能需要几分钟）..."):
                try:
                    import json
                    from pathlib import Path
                    golden_path = Path("evaluation/golden_test_set.json")
                    if not golden_path.exists():
                        st.error("Golden Test Set 不存在，请先创建")
                        st.stop()

                    with open(golden_path, "r", encoding="utf-8") as f:
                        test_cases = json.load(f)

                    # 运行RAG获取答案
                    from src.evaluation.llm_judge import LLMJudge
                    judge = LLMJudge()

                    # 对前10条做评估（避免耗时过长）
                    sample_cases = test_cases[:10]
                    rag_query_fn = get_rag_query()

                    for case in sample_cases:
                        state = rag_query_fn(case["query"], collection_name=collection, mode=mode)
                        case["actual_answer"] = state.get("answer", "")
                        case["context"] = " ".join(
                            d.get("content", "")[:200] for d in state.get("graded_docs", [])[:2]
                        )

                    results = judge.batch_evaluate(sample_cases)

                    # 展示结果
                    st.metric("平均总分", f"{results['avg_overall']}/10")

                    # 5维度评分
                    dim_scores = results.get("avg_by_dimension", {})
                    if dim_scores:
                        _render_kv_table(list(dim_scores.items()), "维度", "平均分(0-10)")

                    # 按类别统计
                    cat_scores = results.get("avg_by_category", {})
                    if cat_scores:
                        st.markdown("**按类别统计:**")
                        _render_kv_table(list(cat_scores.items()), "类别", "平均分")

                except Exception as e:
                    st.error(f"批量评估失败: {str(e)[:300]}")

        else:
            # 单问题评估
            with st.spinner("LLM裁判评估中..."):
                try:
                    rag_query_fn = get_rag_query()
                    state = rag_query_fn(judge_question, collection_name=collection, mode=mode)
                    answer = state.get("answer", "")
                    context = " ".join(
                        d.get("content", "")[:200] for d in state.get("graded_docs", [])[:2]
                    )

                    from src.evaluation.llm_judge import LLMJudge
                    judge = LLMJudge()
                    result = judge.evaluate(
                        question=judge_question,
                        answer=answer,
                        reference="",
                        context=context,
                    )

                    # 展示答案
                    render_answer(answer)

                    # 展示5维度评分
                    st.metric("总分", f"{result['overall']}/10")

                    scores = result["scores"]
                    score_cols = st.columns(5)
                    dim_names = {
                        "relevancy": "切题度",
                        "faithfulness": "忠实度",
                        "completeness": "完整度",
                        "conciseness": "简洁度",
                        "citation_accuracy": "引用准确度",
                    }
                    for i, (dim, score) in enumerate(scores.items()):
                        score_cols[i].metric(dim_names.get(dim, dim), f"{score}/10")

                except Exception as e:
                    st.error(f"评估失败: {str(e)[:300]}")

    # v2.9.1: 用户反馈统计
    st.markdown("---")
    st.subheader("用户反馈统计")

    try:
        from src.evaluation.llm_judge import get_feedback_stats
        stats = get_feedback_stats()

        fb_col1, fb_col2, fb_col3, fb_col4 = st.columns(4)
        fb_col1.metric("总反馈数", stats["total"])
        fb_col2.metric("好评", stats["up"])
        fb_col3.metric("差评", stats["down"])
        fb_col4.metric("满意度", f"{stats['satisfaction_rate']}%")

    except Exception:
        st.info("反馈统计功能初始化中...")

    # 成本与预算摘要（对齐前端视图）
    st.markdown("---")
    st.subheader("成本与预算")
    try:
        from src.observability import cost_tracker
        _bs = cost_tracker.get_summary()
        _bcfg = _bs.get("budget") or {}
        bc1, bc2, bc3, bc4 = st.columns(4)
        bc1.metric("累计成本", f"${float(_bs.get('total_cost') or 0.0):.4f}")
        bc2.metric("调用次数", int(_bs.get("total_calls") or 0))
        bc3.metric("Token 总量", int(_bs.get("total_tokens") or 0))
        bc4.metric(
            "预算上限",
            f"${float(_bcfg['budget_usd']):.2f}" if _bcfg.get("budget_usd") is not None else "未设置",
        )
    except Exception:
        st.caption("成本追踪模块暂不可用。")


# ========================================
# Tab 5: ◫ 测试集 · 错题（对齐前端视图结构）
# ========================================
elif nav_view == "◫ 测试集 · 错题":
    st.header("◫ 测试集 · 错题")
    _tab_ds, _tab_err = st.tabs(["测试集与准确率", "错题集"])
    with _tab_ds:
        st.subheader("构建测试集")
        st.markdown("从 xlsx 文件构建测试集，80/20划分训练/验证集")

        xlsx_path = st.text_input("xlsx文件路径", value="rag_evaluation_template.xlsx")
        sample_size = st.number_input("采样数量", value=100, min_value=1, max_value=4000)

        if st.button("构建测试集"):
            from scripts.build_test_set import build_test_set
            try:
                with st.spinner("构建中..."):
                    result = build_test_set(xlsx_path, sample_size=int(sample_size))
                st.success(f"构建完成: 训练集{result['train_count']}条, 验证集{result['val_count']}条, 总计{result['total']}条")
            except Exception as e:
                st.error(f"构建失败: {str(e)[:300]}")

        st.markdown("---")
        st.subheader("运行准确率测试")
        test_mode = st.selectbox("测试模式", ["enhanced", "agentic_react"])
        test_subset = st.selectbox("数据集", ["validation", "train"])
        test_limit = st.number_input("测试数量", value=20, min_value=1, max_value=1000, key="test_limit")

        if st.button("开始测试"):
            from tests.test_accuracy import AccuracyTester
            tester = AccuracyTester()
            indexer = get_indexer_cached(collection)
            if not indexer.is_already_indexed():
                if doc_dir and os.path.isdir(doc_dir):
                    with st.spinner("首次索引中..."):
                        indexer.index_directory(doc_dir)
            with st.spinner(f"运行{test_limit}条测试..."):
                try:
                    result = tester.run_test_set(
                        mode=test_mode,
                        subset=test_subset,
                        limit=int(test_limit),
                    )
                except Exception as e:
                    st.error(f"测试失败: {str(e)[:300]}")
                    st.stop()
            if "error" in result:
                st.error(result["error"])
            else:
                col1, col2, col3, col4 = st.columns(4)
                col1.metric("总数", result["total"])
                col2.metric("通过", result["passed"])
                col3.metric("准确率", f"{result['accuracy']}%")
                col4.metric("平均耗时", f"{result['avg_time']}s")
                failures = result.get("failures", [])
                if failures:
                    st.markdown("---")
                    st.subheader(f"失败案例 ({len(failures)} 个)")
                    for f in failures[:10]:
                        q = f.get("question", "")[:60]
                        sim = f.get("similarity", "N/A")
                        with st.expander(f"Q: {q}... (相似度: {sim})"):
                            st.markdown(f"**期望答案**: {f.get('expected', 'N/A')[:200]}")
                            st.markdown(f"**实际答案**: {f.get('actual', 'N/A')[:200]}")
                else:
                    st.success("全部通过！")

    with _tab_err:
        st.caption("记录低质量回答，按错误类型分类，支持标记修正")
        from src.agents.error_book import ErrorBook

        error_book = ErrorBook()
        records = error_book.records

        type_counts = {
            "knowledge_gap": 0,
            "grading_error": 0,
            "hallucination": 0,
            "fact_check_fail": 0,
        }
        for r in records:
            etype = r.get("error_type", "unknown")
            if etype in type_counts:
                type_counts[etype] += 1

        ec1, ec2, ec3, ec4 = st.columns(4)
        ec1.metric("知识库无匹配", type_counts["knowledge_gap"])
        ec2.metric("文档评分失败", type_counts["grading_error"])
        ec3.metric("幻觉", type_counts["hallucination"])
        ec4.metric("事实校验失败", type_counts["fact_check_fail"])
        st.markdown("---")
        st.subheader(f"错题记录（共 {len(records)} 条）")

        if not records:
            st.info("暂无错题记录。当系统产生低质量回答时会自动记录到此。")
        else:
            for rec in reversed(records):
                rid = rec.get("id", "?")
                ts = rec.get("timestamp", "")[:19]
                q = rec.get("question", "")[:60]
                etype = rec.get("error_type", "unknown")
                corrected = rec.get("corrected", False)
                status_icon = "[已修正]" if corrected else "[待处理]"
                type_label = {
                    "knowledge_gap": "知识库无匹配",
                    "grading_error": "文档评分失败",
                    "hallucination": "幻觉",
                    "fact_check_fail": "事实校验失败",
                    "unknown": "未知",
                }.get(etype, etype)
                with st.expander(f"{status_icon} [{ts}] {q}... （{type_label}）"):
                    st.markdown(f"**问题**: {rec.get('question', '')}")
                    st.markdown(f"**回答**: {rec.get('answer', '')[:500]}")
                    st.caption(f"错误类型: {type_label} | ID: {rid}")
                    metrics = rec.get("metrics", {})
                    if metrics:
                        em1, em2, em3, em4 = st.columns(4)
                        em1.metric("检索文档数", metrics.get("retrieved_count", 0))
                        em2.metric("相关文档数", metrics.get("relevant_count", 0))
                        err_relevant = metrics.get("relevant_count", 0)
                        err_halluc = metrics.get("hallucination_score", 0)
                        err_cred = 0.0 if err_relevant == 0 else 1 - err_halluc
                        em3.metric("可信度", f"{err_cred:.0%}")
                        em4.metric("事实校验", _fc_label(metrics))
                    if corrected:
                        st.success(f"**已修正**: {rec.get('correction', '')}")
                    else:
                        with st.form(f"correct_form_{rid}"):
                            correction_text = st.text_area(
                                "输入修正内容（正确回答或建议）",
                                key=f"correction_input_{rid}",
                                height=100,
                            )
                            if st.form_submit_button("标记为已修正"):
                                if correction_text.strip():
                                    error_book.mark_corrected(rid, correction_text.strip())
                                    st.success("已标记为修正")
                                    st.rerun()
                                else:
                                    st.warning("请输入修正内容")
        st.caption("错题集文件: data/error_book.json | 修正提示会在后续查询中自动应用")


# ========================================
# Tab 6: ◎ 成本与预算（对齐前端视图）
# ========================================
elif nav_view == "◎ 成本与预算":
    st.header("◎ 成本与预算")
    st.caption("读取 cost_tracker 汇总；开启硬拦截后可在调用模型前按预算限制拦截请求。")
    try:
        from src.observability import cost_tracker
        _bs = cost_tracker.get_summary()
        _bcfg = _bs.get("budget") or {}
        bc1, bc2, bc3, bc4, bc5 = st.columns(5)
        bc1.metric("累计成本", f"${float(_bs.get('total_cost') or 0.0):.4f}")
        bc2.metric("调用次数", int(_bs.get("total_calls") or 0))
        bc3.metric("Token 总量", int(_bs.get("total_tokens") or 0))
        bc4.metric(
            "预算上限",
            f"${float(_bcfg['budget_usd']):.2f}" if _bcfg.get("budget_usd") is not None else "未设置",
        )
        bc5.metric("硬拦截", "开启" if _bcfg.get("enforce") else "关闭")

        st.markdown("---")
        with st.form("st_budget_form"):
            _b_usd = st.number_input("上限（USD）", min_value=0.01, step=0.1, value=float(_bcfg.get("budget_usd") or 1.0))
            _b_thr = st.slider("告警阈值（0–1）", min_value=0.05, max_value=1.0, step=0.05, value=float(_bcfg.get("warning_threshold") or 0.8))
            _b_enf = st.checkbox("超限时硬拦截", value=bool(_bcfg.get("enforce")))
            if st.form_submit_button("保存预算配置"):
                cost_tracker.set_budget(budget_usd=float(_b_usd), warning_threshold=float(_b_thr), enforce=bool(_b_enf))
                st.success("预算配置已更新")
                st.rerun()
    except Exception as _be:
        st.info(f"成本追踪模块暂不可用: {_be}")
