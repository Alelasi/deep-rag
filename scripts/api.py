"""DeepRAG FastAPI — 生产向 HTTP 服务

端点：
- POST /query        — 单次 RAG 查询
- POST /query/stream — 流式 SSE 查询
- POST /index        — 索引文档目录（路径沙箱）
- POST /index/incremental — 三态索引（skip/incremental/force）
- POST /documents/upload  — 上传文档并增量入库
- GET  /collections  — 已加载集合
- GET  /collections/{name}/stats — 集合采样统计
- GET  /parsers      — 当前可解析的扩展名
- GET  /health       — 存活
- GET  /ready        — 就绪
- GET  /metrics      — Prometheus 文本指标
- GET  /version      — 版本与能力开关

启动：
  uvicorn api:app --host 0.0.0.0 --port 8000
  # 或 python scripts/api.py

────────────────────────────────────────────────────────────────────
请求要穿过五道处理层，出问题时按这个顺序逐层排查
────────────────────────────────────────────────────────────────────
    1. CORS 中间件        跨域放行；浏览器侧报错先看这里
    2. 鉴权中间件         校验 API Key / JWT。**未配置 API_KEY 时开发模式放行
                          并打 warning**——所以"本地能跑、线上 401"通常是
                          .env 里没配 key，而不是代码问题
    3. 限流               按客户端 IP + 时间窗
    4. 预算熔断           单次请求的成本/额度检查，超限直接 429
    5. 业务端点           真正的检索与生成

    健康检查三兄弟的差别（K8s 探针别配错）：
        /health  存活——进程还在吗。**不检查依赖**，依赖挂了它照样 200
        /ready   就绪——能不能接流量。会检查向量库等依赖
        /metrics Prometheus 文本格式，供采集器抓取

────────────────────────────────────────────────────────────────────
安全约束（改动本文件时必须维持）
────────────────────────────────────────────────────────────────────
    · /index 的目录参数走 validate_index_path 沙箱校验——**不允许**用户指定
      任意路径去索引。删掉或绕过这个校验等同开放文件系统读取
    · 上传文件名必须做路径清洗（与 app.py 同样的规则）
    · 错误响应不得回显内部路径与堆栈；详细堆栈只进日志

    /query 与 /query/stream 的返回结构**必须与 src.pipeline.run 的返回契约
    保持一致**（见该模块顶部说明）：新增字段时三处一起改，否则客户端解析
    会因端点不同而行为不一致。
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# 保证项目根在 path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    FileResponse,
    JSONResponse,
    PlainTextResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import (
    CAPABILITY_VERSION,
    ENABLE_AGENTIC_RAG,
    ENABLE_SELF_RAG_LOOP,
    PACKAGE_VERSION,
    VECTOR_DB,
    get_retrieval_mode,
)
from src.graph import _indexers, get_indexer
from src.graph import query as rag_query
from src.reliability import latency_guard
from src.security import (
    audit_log,
    get_rate_limiter,
    is_auth_enabled,
    is_jwt_enabled,
    sanitize_question,
    validate_index_path,
    verify_api_key,
    verify_jwt,
)

try:
    from src.logging_config import configure_logging

    _lvl = getattr(logging, os.getenv("LOG_LEVEL", "INFO").upper(), logging.INFO)
    configure_logging(level=_lvl)  # 幂等：重复调用不会叠加 handler
except Exception:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# --- 企业化能力（可观测 / 成本 / 合规 / 多租户）---------------------------
# 全部走软导入：这些是增强能力，任何一个模块出问题都不该让 API 起不来。
# 导入失败时相关端点降级为 "unavailable"，主链路不受影响。
try:
    from src.observability import (
        BudgetExceededError,
        cost_tracker,
        install_pii_log_filter,
        is_pii_redaction_enabled,
        performance_monitor,
    )

    OBSERVABILITY_AVAILABLE = True
except Exception as _obs_err:  # pragma: no cover - 取决于部署环境
    logger.warning("可观测模块不可用，/metrics 将退化为基础指标: %s", _obs_err)
    cost_tracker = None
    performance_monitor = None
    BudgetExceededError = RuntimeError
    install_pii_log_filter = None
    is_pii_redaction_enabled = None
    OBSERVABILITY_AVAILABLE = False

try:
    from src.multitenant import (
        DEFAULT_TENANT_ID,
        TENANT_HEADER,
        InvalidTenantError,
        is_multitenant_enabled,
        reset_current_tenant,
        set_current_tenant,
        tenant_from_header,
    )

    MULTITENANT_AVAILABLE = True
except Exception as _mt_err:  # pragma: no cover - 取决于部署环境
    logger.warning("多租户模块不可用，按单租户运行: %s", _mt_err)
    DEFAULT_TENANT_ID = "default"
    TENANT_HEADER = "X-Tenant-Id"
    InvalidTenantError = ValueError
    is_multitenant_enabled = lambda: False  # noqa: E731
    set_current_tenant = None
    reset_current_tenant = None
    tenant_from_header = None
    MULTITENANT_AVAILABLE = False

# 文件上传依赖 python-multipart：缺失时 /documents/upload 降级为 501，
# 其余端点不受影响（FastAPI 在定义 File/Form 路由时会直接抛 RuntimeError，
# 所以必须在装饰器执行前判定）。
try:  # pragma: no cover - 依赖探测
    import python_multipart  # noqa: F401

    MULTIPART_AVAILABLE = True
except Exception:  # pragma: no cover
    try:
        import multipart  # noqa: F401

        MULTIPART_AVAILABLE = True
    except Exception:
        MULTIPART_AVAILABLE = False

# 三态索引模式（与 qdrant_indexer.INDEX_MODES 对齐）
INDEX_MODES = ("skip", "incremental", "force")

# 写保护统一提示语
WRITE_PROTECTED_HINT = "该 collection 受写保护，需设 ALLOW_WRITE_PROJ=true"


def _active_index_exts() -> List[str]:
    """当前实际可索引的扩展名（含解析器格式），排序后返回。"""
    try:
        from src.retrieval.qdrant_indexer import _active_exts

        return sorted(_active_exts())
    except Exception:
        return sorted({".md", ".txt", ".py", ".json", ".yaml", ".yml", ".html"})


def _index_directory_ex(
    collection_name: str, directory: str, *, mode: str, prune: bool
) -> Dict[str, int]:
    """调用索引器的三态索引，统一返回 IndexStats.as_dict()。

    Raises:
        PermissionError: 集合写保护。
        HTTPException: 索引器不支持 index_directory_ex（ChromaDB 回退路径）。
    """
    indexer = get_indexer(collection_name)
    if not hasattr(indexer, "index_directory_ex"):
        raise HTTPException(
            status_code=501,
            detail="当前索引器（非 Qdrant）不支持增量索引，请改用 POST /index",
        )
    stats = indexer.index_directory_ex(directory, mode=mode, prune=prune)
    as_dict = getattr(stats, "as_dict", None)
    return as_dict() if callable(as_dict) else dict(stats or {})


START_TIME = time.time()
REQUEST_COUNT = {
    "query": 0,
    "query_stream": 0,
    "index": 0,
    "health": 0,
    "errors": 0,
}

# CORS：禁止默认 '*'。从 CORS_ALLOW_ORIGINS（兼容旧 CORS_ORIGINS）读取逗号分隔白名单；
# 缺省仅本地开发来源（不含 '*'）。
_cors_raw = os.getenv("CORS_ALLOW_ORIGINS", os.getenv("CORS_ORIGINS", "")).strip()
if _cors_raw:
    CORS_ORIGINS = [o.strip() for o in _cors_raw.split(",") if o.strip()]
else:
    # 安全默认：仅本地来源，避免任意站点跨域访问
    CORS_ORIGINS = ["http://localhost:8501", "http://127.0.0.1:8501"]

# 仅在显式配置 '*' 时放开为通配符（并关闭凭据，否则 CORSMiddleware 会拒绝）
_allow_origins = ["*"] if "*" in CORS_ORIGINS else CORS_ORIGINS
_allow_credentials = "*" not in CORS_ORIGINS

app = FastAPI(
    title="DeepRAG API",
    description="生产向 RAG API：Corrective RAG + 可选 Self-RAG + 鉴权/限流/审计",
    version=PACKAGE_VERSION,
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allow_origins,
    allow_credentials=_allow_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def _security_startup_check() -> None:
    """启动时明确提示安全默认值状态。"""
    if not is_auth_enabled():
        logger.warning(
            "安全告警：未配置 API Key（DEEP_RAG_API_KEY），API 以开发模式运行，"
            "不做任何鉴权。生产环境请设置该变量以启用强制鉴权。"
        )
    else:
        logger.info("API 鉴权已启用（DEEP_RAG_API_KEY 已配置）。")
    if is_jwt_enabled():
        logger.info("可选 JWT 鉴权已启用。")
    if "*" in CORS_ORIGINS:
        logger.warning(
            "安全告警：CORS 允许通配符 '*'，存在跨站请求风险；生产请改用显式来源白名单。"
        )

    # PII 日志脱敏（默认关闭，由 PII_REDACTION_ENABLED 开启）
    if OBSERVABILITY_AVAILABLE and install_pii_log_filter is not None:
        try:
            if install_pii_log_filter() is not None:
                logger.info("PII 日志脱敏已启用（PII_REDACTION_ENABLED）。")
            else:
                logger.info(
                    "PII 日志脱敏未启用；如需合规脱敏请设置 PII_REDACTION_ENABLED=1。"
                )
        except Exception:
            logger.warning("PII 日志过滤器安装失败，日志按原样输出", exc_info=True)

    # 多租户状态提示
    if MULTITENANT_AVAILABLE and is_multitenant_enabled():
        logger.info("多租户已启用：将按 %s 头做集合隔离。", TENANT_HEADER)

    # 后台预热 jieba 分词词典，避免首问 grade 阶段多卡 5–6s（0.1 CPU 容器尤甚）
    try:
        import threading as _threading

        def _prewarm_jieba() -> None:
            try:
                import jieba

                jieba.initialize()
                logger.info("jieba 词典后台预热完成。")
            except Exception as _je:
                logger.debug("jieba 预热跳过: %s", _je)

        _threading.Thread(
            target=_prewarm_jieba, name="jieba-prewarm", daemon=True
        ).start()
    except Exception:
        pass

    # 预算状态提示
    if OBSERVABILITY_AVAILABLE:
        try:
            budget = cost_tracker.get_summary().get("budget")
            if budget:
                logger.info(
                    "LLM 预算：限额 $%.2f，强制拦截=%s",
                    budget["limit_usd"],
                    budget.get("enforce"),
                )
            else:
                logger.info("LLM 预算未配置；可通过 POST /budget 设置上限。")
        except Exception:
            logger.debug("读取预算状态失败", exc_info=True)

    # 后台预热：默认开启（避免首问承担 2–5s 冷加载）；
    # 低内存场景（512MB 容器或本机内存吃紧）可设 DEEP_RAG_LAZY_EMBED=1 改为首次查询时按需加载。
    lazy_embed = (
        os.getenv("DEEP_RAG_LAZY_EMBED", "").strip().lower()
        in (
            "1",
            "true",
            "yes",
            "on",
        )
        or os.getenv("EMBEDDING_BACKEND", "local").strip().lower() == "http"
    )

    def _warm():
        if lazy_embed:
            logger.info(
                "已启用 DEEP_RAG_LAZY_EMBED=1，跳过启动期 embedding 预热以节省内存。"
            )
        else:
            try:
                from src.config import DEVICE, EMBEDDING_MODEL
                from src.ui.model_cache import get_embedding_model

                get_embedding_model(EMBEDDING_MODEL, DEVICE)
                logger.info("embedding 模型预热完成：%s", EMBEDDING_MODEL)
            except Exception:
                logger.debug("embedding 预热失败", exc_info=True)
        # 本地 Ollama 首次调用要把模型读进显存/内存，实测首问 26s、
        # 第二问 1s。启动时先跑一个空请求把这笔开销提前付掉。
        try:
            from src.config import LLM_BACKEND, get_llm

            if LLM_BACKEND == "ollama":
                llm = get_llm(temperature=0.0)
                if llm is not None:
                    llm.invoke("hi")
                    logger.info("Ollama 模型预热完成")
        except Exception:
            logger.debug("Ollama 预热失败", exc_info=True)

    try:
        import threading

        threading.Thread(target=_warm, daemon=True, name="warm-embed").start()
    except Exception:
        pass


# ============================================================
# 请求/响应模型（Pydantic）
# ============================================================
# 这些模型承担两件事，缺一不可：
#   1. 校验输入 —— 字段约束（min_length / ge / le）由 FastAPI 自动执行，
#      非法请求在进业务代码之前就被拦成 422
#   2. 生成 OpenAPI 文档 —— /docs 上的请求示例和字段说明直接来自这里，
#      所以 Field(description=...) 不是装饰，是给别人看的接口文档
#
# QueryResponse 的字段是**对外契约**，必须与 src.pipeline.run 的返回 dict
# 对得上。注意本模型只挑了一部分字段——内部状态（retrieved_docs、
# graded_docs 等）刻意不暴露给 HTTP 客户端，避免泄漏内部结构。


class QueryRequest(BaseModel):
    question: str = Field(..., description="用户问题", min_length=1)
    collection_name: str = Field("default", description="知识库集合名")
    # max_retries 上限设 5：每轮重试都是一次完整检索+生成，再高会显著拉长
    # 请求时间且收益递减（实测 2 次之后再重试基本无改善）
    max_retries: int = Field(2, ge=0, le=5, description="Corrective 最大重试")
    # 速度档：fast 少召回 + 跳过事实校验；balanced 默认；precise 多召回 + 全检查
    profile: str = Field("balanced", description="fast | balanced | precise")
    top_k: Optional[int] = Field(None, ge=1, le=20, description="覆盖速度档的召回数")


class Citation(BaseModel):
    source: Optional[str] = None
    page: Optional[int] = None
    text: Optional[str] = None
    score: Optional[float] = None
    match_score: Optional[float] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    method: Optional[str] = None
    vector_score: Optional[float] = None
    bm25_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None
    heading_path: Optional[str] = None
    file_page: Optional[int] = None
    source_collapsed_count: Optional[int] = None
    bib_penalized: Optional[bool] = None
    matched_paths: Optional[list[str]] = None


class QueryResponse(BaseModel):
    question: str
    answer: str
    citations: list[Citation]
    hallucination_score: float
    fact_check_passed: bool
    relevant_count: int
    conflicts: list[dict]
    history: list[str]
    mode: str
    # no_knowledge / used_mock_web 一起构成**可信度信号**，客户端应据此决定
    # 是否给答案加显著提示：
    #   no_knowledge   —— 没有知识库依据（可能来自 Web 或纯 LLM 常识）
    #   used_mock_web  —— 联网兜底返回的是占位数据（即"没真联上网"）
    # 两者为真时答案仍会返回，但**绝不能当有据可查的结论展示**。
    no_knowledge: bool = False
    used_mock_web: bool = False
    diagnostics: Dict[str, Any] = Field(default_factory=dict)
    request_id: str = ""
    warnings: list[str] = []


class IndexRequest(BaseModel):
    collection_name: str = Field(..., min_length=1)
    docs_dir: str = Field(..., description="文档目录（须在 INDEX_ALLOWED_ROOTS 内）")


class IndexResponse(BaseModel):
    collection_name: str
    indexed_chunks: int
    request_id: str = ""


class IncrementalIndexRequest(BaseModel):
    directory: str = Field(
        ..., min_length=1, description="文档目录（须在 INDEX_ALLOWED_ROOTS 内）"
    )
    collection: str = Field("default", min_length=1, description="目标集合名")
    mode: str = Field("incremental", description="skip | incremental | force")
    prune: bool = Field(False, description="清理磁盘上已删文件的残留向量")


class IncrementalIndexResponse(BaseModel):
    collection_name: str
    directory: str
    mode: str
    prune: bool
    stats: Dict[str, int]
    request_id: str = ""


class RejectedFile(BaseModel):
    filename: str
    reason: str


class UploadResponse(BaseModel):
    collection_name: str
    mode: str
    accepted: List[str] = []
    rejected: List[RejectedFile] = []
    stats: Dict[str, int]
    supported_exts: List[str] = []
    request_id: str = ""


class CollectionStatsResponse(BaseModel):
    name: str
    exists: bool
    backend: str
    points: int
    sampled: int
    schema_version: int
    schema_current: int
    schema_legacy: int
    write_protected: bool
    sources: List[str] = []
    error: Optional[str] = None
    request_id: str = ""


class ParsersResponse(BaseModel):
    active_exts: List[str]
    parser_exts: List[str]
    base_exts: List[str]
    upload_enabled: bool
    request_id: str = ""


def _client_ip(request: Request) -> str:
    """取客户端 IP，用于限流分桶与审计记录。

    安全策略：默认仅信任 TCP 对端 `request.client.host`，防止伪造 `X-Forwarded-For`
    绕过限流；仅在部署于可信反向代理后且显式开启 `DEEP_RAG_TRUST_PROXY=1` 时，
    才读取 `X-Forwarded-For` 右侧可信链或首段（Render/Nginx 单跳代理取最右非空项，
    可避免客户端在头部左侧伪造假 IP）。
    """
    trust_proxy = os.getenv("DEEP_RAG_TRUST_PROXY", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if trust_proxy:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            parts = [p.strip() for p in forwarded.split(",") if p.strip()]
            if parts:
                return parts[-1]
    if request.client:
        return request.client.host
    return "unknown"


async def require_auth(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None),
) -> str:
    """鉴权 + 限流。返回 request_id。作为 FastAPI 依赖挂到需要保护的端点上。

    三件事按顺序做完：
        1. 生成/沿用 request_id —— 优先用上游传的 X-Request-Id（便于跨服务
           串链路追踪），没有就自造 16 位 hex。写进 request.state 供后续
           中间件和日志使用
        2. 鉴权 —— **仅在 is_auth_enabled() 为真时才校验**。未配置 API_KEY 时
           直接放行（开发模式），这是刻意的：本地起服务不该被迫配 key。
           代价是"忘配 key 就上线"会变成无鉴权服务，所以启动时打了 warning
        3. 限流 —— 按客户端 IP 分桶。超限返回 429，并写审计日志

    两种凭证都接受：X-API-Key 头，或 Authorization 头里的 Bearer JWT。
    JWT 是否启用由 is_jwt_enabled() 决定，与 API Key 相互独立。

    所有拒绝路径都写 audit_log（带 request_id 与 path）——鉴权失败和限流
    是安全事件，必须留痕，且级别为 warning 便于筛选。
    """
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    client = _client_ip(request)

    token = x_api_key or authorization
    if is_auth_enabled():
        from src.security.api_auth import get_configured_api_key

        # 双保险：仅配置了 API Key 才走 verify_api_key；仅启用 JWT 时必须验 JWT
        key_ok = bool(get_configured_api_key()) and verify_api_key(token)
        jwt_ok = is_jwt_enabled() and verify_jwt(token)
        if not (key_ok or jwt_ok):
            audit_log(
                "auth_denied",
                request_id=request_id,
                client=client,
                detail={"path": str(request.url.path)},
                level="warning",
            )
            raise HTTPException(status_code=401, detail="Invalid or missing API key")

    allowed, remaining = get_rate_limiter().allow(client)
    request.state.rate_remaining = remaining
    if not allowed:
        audit_log(
            "rate_limited",
            request_id=request_id,
            client=client,
            detail={"path": str(request.url.path)},
            level="warning",
        )
        raise HTTPException(status_code=429, detail="Rate limit exceeded")

    return request_id


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    """给所有响应统一补安全头 + 回显请求元信息。

    三个安全头及其防护目标：
        X-Content-Type-Options: nosniff —— 禁止浏览器按内容猜类型
            （否则伪装成图片的脚本可能被执行）
        X-Frame-Options: DENY        —— 禁止被 iframe 嵌入，防点击劫持
        Referrer-Policy: no-referrer —— 跳转到外部时不带来源地址，防信息泄漏

    另外三个是**回显**（不是安全头）：
        X-Request-Id           便于用户报错时直接提供该 id 定位日志
        X-RateLimit-Remaining  让客户端知道自己还剩多少额度
        TENANT_HEADER          多租户场景下回显当前租户

    用 getattr(..., None) 而非直接取属性：这些值由更内层（鉴权依赖、
    租户中间件）设置，未经过那些流程的请求（如 /health）不会有它们，
    直接访问会 AttributeError。
    """
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    rid = getattr(request.state, "request_id", None)
    if rid:
        response.headers["X-Request-Id"] = rid
    remaining = getattr(request.state, "rate_remaining", None)
    if remaining is not None:
        response.headers["X-RateLimit-Remaining"] = str(remaining)
    tenant = getattr(request.state, "tenant_id", None)
    if tenant:
        response.headers[TENANT_HEADER] = tenant
    return response


# 注意：Starlette 的 add_middleware 是 insert(0)，**后注册的更外层**。
# 因此本中间件注册在 add_security_headers 之后，才能保证租户上下文在
# 进入下游（含鉴权与业务端点）之前就已就绪。
@app.middleware("http")
async def bind_tenant_context(request: Request, call_next):
    """从 X-Tenant-Id 头解析租户，绑定到 contextvar 与 request.state。

    - 多租户未启用时：直接放行，租户恒为 default（零行为变更）。
    - 头缺失/为空：按 default 处理，不报错（兼容不带头的老客户端）。
    - 头非法：返回 400，绝不把未经校验的字符串带进 collection 名。

    contextvars 说明：BaseHTTPMiddleware 通过 task_group 派生下游任务时会
    **拷贝当前 context**，因此这里在 call_next 之前 set 的值对端点可见；
    但下游的修改不会回传，所以 finally 里的 reset 只是清理本层。
    """
    request.state.tenant_id = DEFAULT_TENANT_ID

    if not (MULTITENANT_AVAILABLE and is_multitenant_enabled()):
        return await call_next(request)

    raw = request.headers.get(TENANT_HEADER)
    try:
        tenant = tenant_from_header(raw)
    except InvalidTenantError as e:
        return JSONResponse(
            status_code=400,
            content={"detail": f"非法的 {TENANT_HEADER}: {e}"},
        )

    request.state.tenant_id = tenant.tenant_id
    token = set_current_tenant(tenant)
    try:
        return await call_next(request)
    finally:
        reset_current_tenant(token)


def _is_https_request(request: Request) -> bool:
    """识别直接 HTTPS 与反向代理（如 Render/Nginx）终止 TLS 后的 X-Forwarded-Proto。"""
    xf_proto = (
        (request.headers.get("x-forwarded-proto") or "").split(",")[0].strip().lower()
    )
    if xf_proto:
        return xf_proto == "https"
    return request.url.scheme == "https"


def _set_session_cookie(response: Response, request: Request, token: str) -> None:
    from src.security.web_auth import COOKIE_NAME, SESSION_TTL

    response.set_cookie(
        COOKIE_NAME,
        token,
        max_age=SESSION_TTL,
        httponly=True,
        samesite="lax",
        secure=_is_https_request(request),
        path="/",
    )


def _current_web_user(request: Request) -> Optional[str]:
    """从签名 cookie 解析当前用户；未启用 Web 账号时返回 local（若附带有效签名 cookie 则优先沿用其用户名）。"""
    from src.security.web_auth import COOKIE_NAME, is_web_auth_enabled, verify_token

    token = request.cookies.get(COOKIE_NAME)
    user = verify_token(token)
    if user:
        return user
    if not is_web_auth_enabled():
        return "local"
    return None


def _ensure_request_id(request: Request) -> str:
    rid = getattr(request.state, "request_id", None)
    if not rid:
        rid = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
        request.state.request_id = rid
    return rid


async def require_access(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None),
) -> str:
    """数据端点的统一入口：初始化 request_id + 限流，再校验会话用户或 API Key/JWT。

    安全修复：
    - 即使处于 WEB_AUTH=off 本地模式，也必须经过 IP 限流与 request_id 绑定；
    - 当显式启用 API Key 或 JWT（is_auth_enabled()）且未启用 Web 登录时，
      不再允许 `"local"` 绕过 API Key/JWT 校验；
    - 仍返回用户名（"local" / "api" / 真实用户名）供历史记录归属使用，
      真正的 request_id 保存在 `request.state.request_id`。
    """
    request_id = _ensure_request_id(request)
    client = _client_ip(request)

    from src.security.web_auth import COOKIE_NAME, is_web_auth_enabled, verify_token

    token_cookie = request.cookies.get(COOKIE_NAME)
    cookie_user = verify_token(token_cookie)
    if cookie_user:
        allowed, remaining = get_rate_limiter().allow(client)
        request.state.rate_remaining = remaining
        if not allowed:
            audit_log(
                "rate_limited",
                request_id=request_id,
                client=client,
                detail={"path": str(request.url.path)},
                level="warning",
            )
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        return cookie_user

    if x_api_key or authorization or is_auth_enabled():
        await require_auth(request, x_api_key, authorization)
        return "api"

    if not is_web_auth_enabled():
        allowed, remaining = get_rate_limiter().allow(client)
        request.state.rate_remaining = remaining
        if not allowed:
            audit_log(
                "rate_limited",
                request_id=request_id,
                client=client,
                detail={"path": str(request.url.path)},
                level="warning",
            )
            raise HTTPException(status_code=429, detail="Rate limit exceeded")
        return "local"

    raise HTTPException(status_code=401, detail="请先登录")


async def require_admin_access(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None),
) -> str:
    """高危管理/写操作入口：优先校验 API Key/JWT，其次校验管理员或单机 local。

    若显式配置了 `DEEP_RAG_ADMIN_USERS`（逗号分隔），则仅允许名单内用户或 API Key 访问；
    若启用了 `is_auth_enabled()` 且客户端携带有效 API Key/JWT，同样放行；
    在未开启 API Key/JWT 且开启了 Web 多用户登录时，仅当未配置名单才放行已登录用户（兼容旧单人演示），
    生产多租户部署应配置 `DEEP_RAG_ADMIN_USERS` 或 `API_KEY`。
    """
    user = await require_access(request, x_api_key, authorization)
    if user in ("api", "local"):
        return user
    raw_admins = os.getenv("DEEP_RAG_ADMIN_USERS", "").strip()
    if raw_admins:
        allow = {u.strip().lower() for u in raw_admins.split(",") if u.strip()}
        if user.lower() not in allow:
            audit_log(
                "admin_denied",
                request_id=_ensure_request_id(request),
                client=_client_ip(request),
                detail={"user": user, "path": str(request.url.path)},
                level="warning",
            )
            raise HTTPException(status_code=403, detail="需要管理员权限")
    return user


def _check_collection_or_raise(name: str) -> str:
    from src.security.input_guard import validate_collection_name

    try:
        return validate_collection_name(name, allow_system=False)
    except PermissionError as e:
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


class AuthRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=32)
    password: str = Field(..., min_length=8, max_length=128)


_LOGIN_ATTEMPTS: Dict[str, List[float]] = {}
_LOGIN_ATTEMPTS_LOCK = threading.Lock()
_LOGIN_ATTEMPTS_MAX_KEYS = 4096


def _login_throttle(client: str) -> None:
    """同一 IP 每分钟最多 8 次登录尝试；带线程锁与有界淘汰防内存膨胀。"""
    now = time.time()
    with _LOGIN_ATTEMPTS_LOCK:
        # 达到上限前先清过期键；仍超限则淘汰最早记录
        if len(_LOGIN_ATTEMPTS) >= _LOGIN_ATTEMPTS_MAX_KEYS:
            expired = [
                k
                for k, ts_list in _LOGIN_ATTEMPTS.items()
                if not ts_list or now - ts_list[-1] >= 60
            ]
            for k in expired:
                _LOGIN_ATTEMPTS.pop(k, None)
            while len(_LOGIN_ATTEMPTS) >= _LOGIN_ATTEMPTS_MAX_KEYS:
                oldest = next(iter(_LOGIN_ATTEMPTS))
                _LOGIN_ATTEMPTS.pop(oldest, None)
        bucket = [t for t in _LOGIN_ATTEMPTS.get(client, []) if now - t < 60]
        if len(bucket) >= 8:
            raise HTTPException(status_code=429, detail="尝试过于频繁，请一分钟后再试")
        bucket.append(now)
        _LOGIN_ATTEMPTS[client] = bucket


@app.post("/auth/register")
def auth_register(payload: AuthRequest, request: Request, response: Response):
    from src.security.web_auth import create_user, issue_token

    _login_throttle(_client_ip(request))
    ok, err = create_user(payload.username, payload.password)
    if not ok:
        status = 409 if "已存在" in err else 400
        raise HTTPException(status_code=status, detail=err)
    token = issue_token(payload.username)
    _set_session_cookie(response, request, token)
    audit_log(
        "auth_register",
        request_id="",
        client=_client_ip(request),
        detail={"user": payload.username},
    )
    return {"authenticated": True, "username": payload.username}


@app.post("/auth/login")
def auth_login(payload: AuthRequest, request: Request, response: Response):
    from src.security.web_auth import authenticate, issue_token

    _login_throttle(_client_ip(request))
    if not authenticate(payload.username, payload.password):
        audit_log(
            "auth_login_failed",
            request_id="",
            client=_client_ip(request),
            detail={"user": payload.username},
            level="warning",
        )
        raise HTTPException(status_code=401, detail="用户名或密码错误")
    token = issue_token(payload.username)
    _set_session_cookie(response, request, token)
    return {"authenticated": True, "username": payload.username}


@app.post("/auth/logout")
def auth_logout(response: Response):
    from src.security.web_auth import COOKIE_NAME

    response.delete_cookie(COOKIE_NAME, path="/")
    return {"authenticated": False}


@app.get("/auth/me")
def auth_me(request: Request, response: Response):
    from src.security.web_auth import is_web_auth_enabled, issue_token

    user = _current_web_user(request)
    # 7 天滑动续期：只要携带合法登录 cookie 回到页面，自动刷新 7 天有效期
    if user and user not in ("api", "local"):
        _set_session_cookie(response, request, issue_token(user))
    return {
        "authenticated": bool(user) and user != "api",
        "username": user if user and user != "api" else "",
        "web_auth_enabled": is_web_auth_enabled(),
    }


class LLMSettings(BaseModel):
    backend: str = Field(..., min_length=2, max_length=32)
    model: str = Field("", max_length=120)


@app.get("/settings/models")
def get_backend_models(
    backend: str = "",
    include_small: bool = False,
    request_id: str = Depends(require_access),
):
    """某后端的可用模型列表。默认隐藏 <30B 的小模型（用户口径）。"""
    from src.config import LLM_BACKEND
    from src.llm.model_catalog import list_models

    name = (backend or LLM_BACKEND or "ollama").strip().lower()
    return list_models(name, include_small=include_small)


@app.get("/settings/llm")
def get_llm_settings(request_id: str = Depends(require_access)):
    from src.config import LLM_REGISTRY, get_runtime_llm_info, llm_fallback_chain
    from src.llm.auto_selector import get_last_choice, get_latency_snapshot
    from src.llm.key_pool import get_env_key_pool, get_pool_status
    from src.security.api_auth import get_configured_api_key  # noqa: F401

    info = get_runtime_llm_info()
    # 先快照最近一次实际路由决策与活跃模型标签，再算 chain，防止 GET /settings/llm 自己把 last_choice 刷回默认档
    saved_last = get_last_choice()
    active_label = _active_model_label(prefer_last_used=True)
    chain_list = llm_fallback_chain()
    pool_providers = {e.provider for e in get_env_key_pool()}
    keys = {
        "zhipu": bool(os.getenv("ZHIPU_API_KEY")) or ("zhipu" in pool_providers),
        "siliconcloud": bool(os.getenv("SILICONFLOW_API_KEY"))
        or ("siliconcloud" in pool_providers),
        "groq": bool(os.getenv("GROQ_API_KEY")) or ("groq" in pool_providers),
        "cerebras": bool(os.getenv("CEREBRAS_API_KEY"))
        or ("cerebras" in pool_providers),
        "openrouter": bool(os.getenv("OPENROUTER_API_KEY"))
        or ("openrouter" in pool_providers),
        "amd": bool(os.getenv("AMD_API_KEY")) or ("amd" in pool_providers),
        "modelscope": bool(os.getenv("MODELSCOPE_API_KEY"))
        or ("modelscope" in pool_providers),
        "pool": bool(pool_providers),
        "auto_smart": bool(pool_providers)
        or bool(os.getenv("ZHIPU_API_KEY"))
        or bool(os.getenv("OPENROUTER_API_KEY")),
        "openai": bool(os.getenv("OPENAI_API_KEY")) or ("openai" in pool_providers),
        "anthropic": bool(os.getenv("ANTHROPIC_API_KEY"))
        or ("anthropic" in pool_providers),
        "ollama": True,
        "lmstudio": True,
        "auto": True,
        "none": True,
    }

    return {
        "current": info,
        "backends": [
            {"name": b, "key_configured": keys.get(b, False)}
            for b in sorted(LLM_REGISTRY) + ["auto"]
        ],
        "chain": chain_list,
        "active": active_label,
        "key_pool": get_pool_status(),
        "auto_smart_last": saved_last,
        "latency_ttft_avg": get_latency_snapshot(),
    }


@app.post("/settings/llm")
def set_llm_settings(
    payload: LLMSettings,
    request: Request,
    user: str = Depends(require_admin_access),
):
    from src.config import set_runtime_llm

    request_id = _ensure_request_id(request)
    ok, err = set_runtime_llm(payload.backend, payload.model)
    if not ok:
        raise HTTPException(status_code=400, detail=err)
    try:
        import json as _json

        fp = _ROOT / "data" / "runtime_llm.json"
        fp.parent.mkdir(parents=True, exist_ok=True)
        tmp = fp.with_suffix(".tmp")
        tmp.write_text(
            _json.dumps(
                {"backend": payload.backend, "model": payload.model}, ensure_ascii=False
            ),
            encoding="utf-8",
        )
        os.replace(tmp, fp)
    except Exception:
        logger.warning("模型选择未能持久化（本次已生效）", exc_info=True)
    audit_log(
        "llm_switched",
        request_id=request_id,
        detail={"backend": payload.backend, "model": payload.model, "user": user},
    )
    return {"status": "ok", "backend": payload.backend, "model": payload.model}


@app.get("/health")
async def health():
    """存活探针：只报告进程状态，**不检查任何外部依赖**。

    这是刻意的：/health 用来回答"这个进程还活着吗"，答案只取决于进程本身。
    如果把向量库检查塞进来，向量库一抖，编排系统就会误判容器已死并重启它——
    重启并不能修好向量库，反而制造额外的启动风暴。要检查依赖请用 /ready。

    返回 auth_enabled 是为了让运维一眼看出"当前是无鉴权模式还是配了 key"。
    """
    REQUEST_COUNT["health"] += 1
    return {
        "status": "healthy",
        "version": PACKAGE_VERSION,
        "capability_version": CAPABILITY_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "uptime_seconds": int(time.time() - START_TIME),
        "auth_enabled": is_auth_enabled(),
        "degraded": latency_guard.snapshot(),
    }


@app.post("/admin/cache/unload")
async def unload_caches(
    request: Request, user: str = Depends(require_admin_access)
):
    """把常驻内存的 BM25、FTS5 与文档缓存放掉（需管理权限）。"""
    import gc

    from src.retrieval import cache as _cache

    removed = []
    with _cache._cache_lock:
        for k in list(_cache._bm25_cache):
            _cache._bm25_cache.pop(k, None)
            removed.append(f"bm25:{k}")
        for k in list(_cache._doc_cache):
            _cache._doc_cache.pop(k, None)
            removed.append(f"docs:{k}")
        for k in list(getattr(_cache, "_fts5_cache", {})):
            _cache._fts5_cache.pop(k, None)
            removed.append(f"fts5:{k}")
    gc.collect()
    audit_log(
        "cache_unloaded",
        request_id=_ensure_request_id(request),
        client=_client_ip(request),
        detail={"user": user, "removed": len(removed)},
    )
    return {"ok": True, "removed": removed, "hint": "下次查询会重新从磁盘加载"}


@app.get("/version")
async def version():
    return {
        "package_version": PACKAGE_VERSION,
        "capability_version": CAPABILITY_VERSION,
        "vector_db": VECTOR_DB,
        "enable_agentic_rag": ENABLE_AGENTIC_RAG,
        "enable_self_rag_loop": ENABLE_SELF_RAG_LOOP,
        "auth_enabled": is_auth_enabled(),
    }


@app.get("/ready")
async def readiness():
    """就绪探针：检查依赖是否可用，决定"能不能接流量"。

    与 /health 的分工见 /health 的说明。这里真的去取一次 indexer，
    取不到就返回 **503**（而不是 200 + 一个表示失败的状态字段）——
    因为 K8s/负载均衡是按 HTTP 状态码判断的，返回 200 会让它们把请求
    继续打到这个还没准备好的实例上。

    agentic_rag / self_rag_loop 两项是**能力开关**而非健康检查：
    它们标记的是当前部署启用了哪些能力，值为 enabled/disabled 而非 up/down。
    混在 checks 里是为了让调用方一次拿到全部环境信息。
    """
    checks: Dict[str, Any] = {
        "status": "ready",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "checks": {},
    }
    try:
        get_indexer("default")
        checks["checks"]["vector_db"] = {"status": "up", "type": VECTOR_DB}
    except Exception as e:
        checks["status"] = "not_ready"
        checks["checks"]["vector_db"] = {"status": "down", "error": str(e)[:200]}

    checks["checks"]["agentic_rag"] = {
        "status": "enabled" if ENABLE_AGENTIC_RAG else "disabled"
    }
    checks["checks"]["self_rag_loop"] = {
        "status": "enabled" if ENABLE_SELF_RAG_LOOP else "disabled"
    }
    if checks["status"] != "ready":
        raise HTTPException(status_code=503, detail=checks)
    return checks


@app.get("/metrics", response_class=PlainTextResponse)
async def metrics(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None),
):
    metrics_token = os.getenv("DEEP_RAG_METRICS_TOKEN", "").strip()
    if metrics_token:
        import hmac as _hmac

        provided = x_api_key or ""
        if not provided and authorization and authorization.lower().startswith("bearer "):
            provided = authorization[7:].strip()
        if not provided or not _hmac.compare_digest(provided, metrics_token):
            raise HTTPException(status_code=401, detail="Invalid metrics token")
    elif is_auth_enabled():
        await require_auth(request, x_api_key, authorization)

    uptime = int(time.time() - START_TIME)
    try:
        import psutil

        cpu_percent = psutil.cpu_percent(interval=0.05)
        memory = psutil.virtual_memory()
        mem_used = memory.used
        mem_pct = memory.percent
    except Exception:
        cpu_percent = 0.0
        mem_used = 0
        mem_pct = 0.0

    include_tenant = bool(metrics_token or is_auth_enabled())
    return (
        f"""# HELP deeprag_uptime_seconds Application uptime in seconds
# TYPE deeprag_uptime_seconds gauge
deeprag_uptime_seconds {uptime}

# HELP deeprag_requests_total Total requests by endpoint
# TYPE deeprag_requests_total counter
deeprag_requests_total{{endpoint="query"}} {REQUEST_COUNT["query"]}
deeprag_requests_total{{endpoint="query_stream"}} {REQUEST_COUNT["query_stream"]}
deeprag_requests_total{{endpoint="index"}} {REQUEST_COUNT["index"]}
deeprag_requests_total{{endpoint="health"}} {REQUEST_COUNT["health"]}
deeprag_requests_total{{endpoint="errors"}} {REQUEST_COUNT["errors"]}

# HELP deeprag_cpu_usage_percent CPU usage percentage
# TYPE deeprag_cpu_usage_percent gauge
deeprag_cpu_usage_percent {cpu_percent}

# HELP deeprag_memory_usage_bytes Memory usage in bytes
# TYPE deeprag_memory_usage_bytes gauge
deeprag_memory_usage_bytes {mem_used}

# HELP deeprag_memory_usage_percent Memory usage percentage
# TYPE deeprag_memory_usage_percent gauge
deeprag_memory_usage_percent {mem_pct}

# HELP deeprag_info Application information
# TYPE deeprag_info gauge
deeprag_info{{version="{PACKAGE_VERSION}",capability="{CAPABILITY_VERSION}",vector_db="{VECTOR_DB}",agentic_rag="{ENABLE_AGENTIC_RAG}"}} 1
"""
        + _render_extended_metrics(include_tenant=include_tenant)
    )


def _prom_label(value: Any) -> str:
    """转义 Prometheus label 值：反斜杠、双引号、换行。

    模型名/租户名来自外部输入，不转义会直接产出非法的 exposition 格式，
    导致 Prometheus 整个抓取失败（不是只丢一条指标）。
    """
    return str(value).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def _render_extended_metrics(*, include_tenant: bool = False) -> str:
    """渲染成本 / 预算 / 节点耗时指标。

    任何异常都吞掉并返回注释行 —— /metrics 是监控通道，
    它自己挂掉会导致「监控系统以为服务死了」，比少几条指标严重得多。
    """
    if not OBSERVABILITY_AVAILABLE:
        return "\n# observability module unavailable\n"

    lines: List[str] = []
    try:
        summary = cost_tracker.get_summary()

        lines.append("\n# HELP deeprag_llm_cost_usd_total Cumulative LLM cost in USD")
        lines.append("# TYPE deeprag_llm_cost_usd_total counter")
        lines.append(f"deeprag_llm_cost_usd_total {summary['total_cost']:.8f}")

        lines.append("\n# HELP deeprag_llm_tokens_total Cumulative LLM tokens")
        lines.append("# TYPE deeprag_llm_tokens_total counter")
        lines.append(f"deeprag_llm_tokens_total {summary['total_tokens']}")

        lines.append("\n# HELP deeprag_llm_calls_total Cumulative LLM calls")
        lines.append("# TYPE deeprag_llm_calls_total counter")
        lines.append(f"deeprag_llm_calls_total {summary['total_calls']}")

        if summary.get("by_model"):
            lines.append("\n# HELP deeprag_llm_cost_by_model_usd Cost per model")
            lines.append("# TYPE deeprag_llm_cost_by_model_usd counter")
            for model, stats in summary["by_model"].items():
                lines.append(
                    f'deeprag_llm_cost_by_model_usd{{model="{_prom_label(model)}"}} '
                    f'{stats["cost_usd"]:.8f}'
                )

        if include_tenant and summary.get("by_tenant"):
            lines.append("\n# HELP deeprag_llm_cost_by_tenant_usd Cost per tenant")
            lines.append("# TYPE deeprag_llm_cost_by_tenant_usd counter")
            for tenant, stats in summary["by_tenant"].items():
                lines.append(
                    f'deeprag_llm_cost_by_tenant_usd{{tenant="{_prom_label(tenant)}"}} '
                    f'{stats["cost_usd"]:.8f}'
                )

        budget = summary.get("budget")
        lines.append(
            "\n# HELP deeprag_budget_limit_usd Configured budget limit (0=unset)"
        )
        lines.append("# TYPE deeprag_budget_limit_usd gauge")
        lines.append(f"deeprag_budget_limit_usd {budget['limit_usd'] if budget else 0}")
        lines.append("\n# HELP deeprag_budget_usage_ratio Budget usage ratio (0-1+)")
        lines.append("# TYPE deeprag_budget_usage_ratio gauge")
        lines.append(
            f"deeprag_budget_usage_ratio {budget['usage_rate'] if budget else 0}"
        )
        lines.append("\n# HELP deeprag_budget_tripped Budget circuit breaker state")
        lines.append("# TYPE deeprag_budget_tripped gauge")
        lines.append(
            f"deeprag_budget_tripped {1 if (budget and budget.get('tripped')) else 0}"
        )
    except Exception as e:  # pragma: no cover - 防御性
        lines.append(f"\n# cost metrics error: {_prom_label(str(e)[:120])}")

    try:
        snap = performance_monitor.snapshot()
        if snap:
            lines.append("\n# HELP deeprag_node_latency_ms Node latency percentiles")
            lines.append("# TYPE deeprag_node_latency_ms gauge")
            for name, stats in snap.items():
                label = _prom_label(name)
                for q in ("p50", "p90", "p99"):
                    lines.append(
                        f'deeprag_node_latency_ms{{node="{label}",quantile="{q}"}} '
                        f"{stats.get(q, 0):.3f}"
                    )
            lines.append("\n# HELP deeprag_node_calls_total Node invocation count")
            lines.append("# TYPE deeprag_node_calls_total counter")
            for name, stats in snap.items():
                lines.append(
                    f'deeprag_node_calls_total{{node="{_prom_label(name)}"}} '
                    f'{stats.get("count", 0)}'
                )
    except Exception as e:  # pragma: no cover - 防御性
        lines.append(f"\n# perf metrics error: {_prom_label(str(e)[:120])}")

    lines.append("")
    return "\n".join(lines)


class BudgetRequest(BaseModel):
    """预算设置请求体"""

    budget_usd: float = Field(..., gt=0, description="预算上限（美元）")
    warning_threshold: float = Field(
        0.8, gt=0, le=1, description="告警阈值（0-1），达到即打 WARNING 日志"
    )
    enforce: bool = Field(False, description="是否硬拦截：超限时 /query 直接返回 429")


@app.get("/budget")
async def get_budget(request_id: str = Depends(require_access)):
    """查询当前成本与预算状态。"""
    if not OBSERVABILITY_AVAILABLE:
        raise HTTPException(status_code=503, detail="可观测模块不可用")
    summary = cost_tracker.get_summary()
    return {
        "total_cost_usd": summary["total_cost"],
        "total_tokens": summary["total_tokens"],
        "total_calls": summary["total_calls"],
        "by_model": summary["by_model"],
        "by_tenant": summary.get("by_tenant", {}),
        "budget": summary["budget"],
        "multitenant_enabled": bool(MULTITENANT_AVAILABLE and is_multitenant_enabled()),
    }


@app.post("/budget")
async def set_budget(
    payload: BudgetRequest,
    request: Request,
    user: str = Depends(require_admin_access),
):
    """设置预算上限与拦截策略（需管理权限）。

    enforce=True 后，/query 会在真正调用 LLM 之前做准入检查，
    超限直接返回 429，而不是把钱烧完再报错。
    """
    request_id = _ensure_request_id(request)
    if not OBSERVABILITY_AVAILABLE:
        raise HTTPException(status_code=503, detail="可观测模块不可用")
    try:
        cost_tracker.set_budget(
            payload.budget_usd,
            warning_threshold=payload.warning_threshold,
            enforce=payload.enforce,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    # audit_log 磁盘 IO 失败会抛 OSError，不能让它把一次成功的配置变更打成 500
    try:
        audit_log(
            "budget_updated",
            request_id=request_id,
            detail={
                "budget_usd": payload.budget_usd,
                "warning_threshold": payload.warning_threshold,
                "enforce": payload.enforce,
                "user": user,
            },
        )
    except Exception:
        logger.warning("预算变更审计写入失败（配置已生效）", exc_info=True)

    return {"status": "ok", "budget": cost_tracker.get_summary()["budget"]}


@app.get("/collections")
async def list_collections(request_id: str = Depends(require_access)):
    """列出本进程**已实例化**的索引器对应的集合名。

    读的是进程内的 _indexers 缓存，不是"数据库里有哪些集合"的全量清单——
    没被本进程访问过的集合不会出现在这里。要看某集合的实际规模请用
    /collections/{name}/stats。
    """
    return {"collections": list(_indexers.keys()), "request_id": request_id}


@app.post("/index", response_model=IndexResponse)
async def index_docs(
    req: IndexRequest, request: Request, user: str = Depends(require_admin_access)
):
    request_id = _ensure_request_id(request)
    col_name = _check_collection_or_raise(req.collection_name)
    REQUEST_COUNT["index"] += 1
    client = _client_ip(request)
    try:
        docs_path = validate_index_path(req.docs_dir)
    except PermissionError as e:
        REQUEST_COUNT["errors"] += 1
        audit_log(
            "index_denied",
            request_id=request_id,
            client=client,
            detail={"err": str(e), "user": user},
            level="warning",
        )
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))

    try:
        indexer = get_indexer(col_name)
        count = indexer.index_directory(str(docs_path))
    except Exception as e:
        REQUEST_COUNT["errors"] += 1
        logger.exception("Index failed")
        audit_log(
            "index_error",
            request_id=request_id,
            client=client,
            detail={"err": str(e), "user": user},
            level="error",
        )
        raise HTTPException(status_code=500, detail="Index failed")

    audit_log(
        "index_ok",
        request_id=request_id,
        client=client,
        detail={
            "collection": col_name,
            "chunks": count,
            "path": str(docs_path),
            "user": user,
        },
    )
    return IndexResponse(
        collection_name=col_name,
        indexed_chunks=count,
        request_id=request_id,
    )


@app.post("/index/incremental", response_model=IncrementalIndexResponse)
async def index_incremental(
    req: IncrementalIndexRequest,
    request: Request,
    user: str = Depends(require_admin_access),
):
    """三态索引：skip（等价旧行为）/ incremental（指纹增量）/ force（全量覆盖）。"""
    request_id = _ensure_request_id(request)
    col_name = _check_collection_or_raise(req.collection)
    REQUEST_COUNT["index"] += 1
    client = _client_ip(request)

    mode = (req.mode or "incremental").strip().lower()
    if mode not in INDEX_MODES:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(
            status_code=400, detail=f"未知 mode={req.mode!r}，可选 {list(INDEX_MODES)}"
        )

    try:
        docs_path = validate_index_path(req.directory)
    except PermissionError as e:
        REQUEST_COUNT["errors"] += 1
        audit_log(
            "index_denied",
            request_id=request_id,
            client=client,
            detail={"err": str(e), "user": user},
            level="warning",
        )
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))

    try:
        stats = _index_directory_ex(
            col_name, str(docs_path), mode=mode, prune=req.prune
        )
    except PermissionError as e:
        REQUEST_COUNT["errors"] += 1
        audit_log(
            "index_write_protected",
            request_id=request_id,
            client=client,
            detail={"collection": col_name, "err": str(e)[:300], "user": user},
            level="warning",
        )
        raise HTTPException(status_code=403, detail=f"{WRITE_PROTECTED_HINT}。{e}")
    except HTTPException:
        raise
    except FileNotFoundError as e:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        REQUEST_COUNT["errors"] += 1
        logger.exception("Incremental index failed")
        audit_log(
            "index_error",
            request_id=request_id,
            client=client,
            detail={"err": str(e)[:300], "user": user},
            level="error",
        )
        raise HTTPException(status_code=500, detail="Index failed")

    audit_log(
        "index_incremental_ok",
        request_id=request_id,
        client=client,
        detail={
            "collection": col_name,
            "mode": mode,
            "prune": req.prune,
            "stats": stats,
            "user": user,
        },
    )
    return IncrementalIndexResponse(
        collection_name=col_name,
        directory=str(docs_path),
        mode=mode,
        prune=req.prune,
        stats=stats,
        request_id=request_id,
    )


if MULTIPART_AVAILABLE:
    from fastapi import File, Form, UploadFile

    _MAX_UPLOAD_FILES = 10
    _MAX_UPLOAD_FILE_BYTES = 5 * 1024 * 1024
    _MAX_UPLOAD_TOTAL_BYTES = 15 * 1024 * 1024

    @app.post("/documents/upload", response_model=UploadResponse)
    async def upload_documents(
        request: Request,
        files: List[UploadFile] = File(..., description="待入库文档（可多选）"),
        collection: str = Form("default", description="目标集合名"),
        user: str = Depends(require_admin_access),
    ):
        """接收上传文档 → 校验配额与集合名 → 落临时目录 → incremental 入库 → 删除临时目录。"""
        request_id = _ensure_request_id(request)
        col_name = _check_collection_or_raise(collection)
        if len(files or []) > _MAX_UPLOAD_FILES:
            raise HTTPException(
                status_code=413,
                detail=f"单次最多上传 {_MAX_UPLOAD_FILES} 个文件",
            )
        REQUEST_COUNT["index"] += 1
        client = _client_ip(request)

        active_exts = _active_index_exts()
        accepted: List[str] = []
        rejected: List[RejectedFile] = []
        tmpdir = tempfile.mkdtemp(prefix="deeprag_upload_")
        total_bytes = 0

        try:
            for upload in files or []:
                raw_name = upload.filename or ""
                safe_name = Path(raw_name).name  # 防目录穿越
                if not safe_name:
                    rejected.append(
                        RejectedFile(filename=raw_name, reason="文件名为空")
                    )
                    continue
                ext = Path(safe_name).suffix.lower()
                if ext not in active_exts:
                    rejected.append(
                        RejectedFile(
                            filename=safe_name,
                            reason=f"扩展名 {ext or '<none>'} 当前不可解析，支持：{', '.join(active_exts)}",
                        )
                    )
                    try:
                        await upload.close()
                    except Exception:
                        pass
                    continue
                target = Path(tmpdir) / safe_name
                file_bytes = 0
                try:
                    with open(target, "wb") as fh:
                        while True:
                            chunk = await upload.read(65536)
                            if not chunk:
                                break
                            file_bytes += len(chunk)
                            total_bytes += len(chunk)
                            if file_bytes > _MAX_UPLOAD_FILE_BYTES:
                                raise HTTPException(
                                    status_code=413,
                                    detail=f"文件 {safe_name} 超过单文件上限（5MB）",
                                )
                            if total_bytes > _MAX_UPLOAD_TOTAL_BYTES:
                                raise HTTPException(
                                    status_code=413,
                                    detail="本次上传总大小超过上限（15MB）",
                                )
                            fh.write(chunk)
                except HTTPException:
                    try:
                        if target.exists():
                            target.unlink()
                    except OSError:
                        pass
                    raise
                except Exception as e:  # noqa: BLE001 - 单文件落盘失败不应中断整批
                    rejected.append(
                        RejectedFile(
                            filename=safe_name,
                            reason=f"写入临时目录失败: {str(e)[:120]}",
                        )
                    )
                    continue
                finally:
                    try:
                        await upload.close()
                    except Exception:
                        pass
                accepted.append(safe_name)

            if not accepted:
                return UploadResponse(
                    collection_name=col_name,
                    mode="incremental",
                    accepted=[],
                    rejected=rejected,
                    stats={
                        "added": 0,
                        "updated": 0,
                        "skipped": 0,
                        "deleted": 0,
                        "files": 0,
                        "errors": 0,
                    },
                    supported_exts=active_exts,
                    request_id=request_id,
                )

            try:
                stats = _index_directory_ex(
                    col_name, tmpdir, mode="incremental", prune=False
                )
            except PermissionError as e:
                REQUEST_COUNT["errors"] += 1
                audit_log(
                    "upload_write_protected",
                    request_id=request_id,
                    client=client,
                    detail={"collection": col_name, "err": str(e)[:300], "user": user},
                    level="warning",
                )
                raise HTTPException(
                    status_code=403, detail=f"{WRITE_PROTECTED_HINT}。{e}"
                )
            except HTTPException:
                raise
            except Exception as e:
                REQUEST_COUNT["errors"] += 1
                logger.exception("Upload index failed")
                audit_log(
                    "upload_error",
                    request_id=request_id,
                    client=client,
                    detail={"err": str(e)[:300], "user": user},
                    level="error",
                )
                raise HTTPException(status_code=500, detail="Upload index failed")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        audit_log(
            "upload_ok",
            request_id=request_id,
            client=client,
            detail={
                "collection": col_name,
                "accepted": len(accepted),
                "rejected": len(rejected),
                "bytes": total_bytes,
                "stats": stats,
                "user": user,
            },
        )
        return UploadResponse(
            collection_name=col_name,
            mode="incremental",
            accepted=accepted,
            rejected=rejected,
            stats=stats,
            supported_exts=active_exts,
            request_id=request_id,
        )

else:  # pragma: no cover - 依赖缺失时的降级分支

    @app.post("/documents/upload")
    async def upload_documents_unavailable(request_id: str = Depends(require_access)):
        """python-multipart 缺失时的降级实现。"""
        raise HTTPException(
            status_code=501,
            detail=(
                "文件上传不可用：缺少依赖 python-multipart。"
                "请安装（pip install python-multipart）后重启 API，"
                "或改用 POST /index/incremental 指定服务器本地目录。"
            ),
        )


@app.get("/collections/{name}/stats", response_model=CollectionStatsResponse)
async def collection_stats_endpoint(
    name: str, request: Request, user: str = Depends(require_access)
):
    """集合采样统计：向量数、schema 版本分布、写保护状态、样本 source。"""
    col_name = _check_collection_or_raise(name)
    request_id = _ensure_request_id(request)
    try:
        from src.ui.vector_db_manager import collection_stats

        data = collection_stats(col_name, sample_limit=200, source_limit=20)
    except Exception as e:
        REQUEST_COUNT["errors"] += 1
        logger.exception("Collection stats failed")
        raise HTTPException(status_code=500, detail="Collection stats failed")

    if not data.get("exists"):
        raise HTTPException(status_code=404, detail=f"Collection not found: {col_name}")

    return CollectionStatsResponse(request_id=request_id, **data)


@app.get("/parsers", response_model=ParsersResponse)
async def list_parsers(request_id: str = Depends(require_access)):
    """当前实际可用的解析扩展名（供前端提示可上传格式）。"""
    try:
        from src.retrieval.qdrant_indexer import BASE_EXTS

        base = sorted(BASE_EXTS)
    except Exception:
        base = []
    try:
        from src.retrieval import parsers

        parser_exts = sorted(parsers.supported_exts())
    except Exception:
        parser_exts = []
    return ParsersResponse(
        active_exts=_active_index_exts(),
        parser_exts=parser_exts,
        base_exts=base,
        upload_enabled=MULTIPART_AVAILABLE,
        request_id=request_id,
    )


def _to_citations(raw: List[Any]) -> List[Citation]:
    out: List[Citation] = []
    for c in raw or []:
        if isinstance(c, dict):
            out.append(
                Citation(
                    source=c.get("source"),
                    page=c.get("page"),
                    text=c.get("text"),
                    score=c.get("score"),
                    match_score=c.get("match_score"),
                    char_start=c.get("char_start"),
                    char_end=c.get("char_end"),
                    method=c.get("method"),
                    vector_score=c.get("vector_score"),
                    bm25_score=c.get("bm25_score"),
                    rrf_score=c.get("rrf_score"),
                    rerank_score=c.get("rerank_score"),
                    heading_path=c.get("heading_path"),
                    file_page=c.get("file_page"),
                    source_collapsed_count=c.get("source_collapsed_count"),
                    bib_penalized=c.get("bib_penalized"),
                    matched_paths=c.get("matched_paths"),
                )
            )
    return out


def _enforce_budget_or_429(request_id: str, client: str) -> None:
    """预算准入：超限时在**发起 LLM 调用之前**拒绝，返回 429。

    仅当已 set_budget(enforce=True) 时才会拦截；未配置预算或仅告警模式
    下本函数是 no-op，保证既有部署行为不变。
    """
    if not OBSERVABILITY_AVAILABLE:
        return
    try:
        cost_tracker.check_budget()
    except BudgetExceededError as e:
        REQUEST_COUNT["errors"] += 1
        try:
            audit_log(
                "budget_rejected",
                request_id=request_id,
                client=client,
                detail={
                    "total_cost_usd": e.total_cost,
                    "budget_limit_usd": e.budget_limit,
                },
                level="warning",
            )
        except Exception:
            logger.warning("预算拒绝审计写入失败", exc_info=True)
        raise HTTPException(
            status_code=429,
            detail=(
                f"LLM 预算已用尽（${e.total_cost:.4f}/${e.budget_limit:.2f}），"
                f"请联系管理员调整 POST /budget"
            ),
        )


# 速度档：参数是真实生效的，不是 UI 装饰。
# fast 跳过事实校验与冲突检测，答案会标注 skipped，不会假装校验通过。
_PROFILE_PRESETS = {
    "fast": {
        "top_k": 4,
        "checks": False,
        "web": False,
        "retries": 0,
        "mode": "simple",
        "label": "快速",
        "note": "简化检索，跳过事实校验与冲突检测",
    },
    "balanced": {
        "top_k": 8,
        "checks": True,
        "web": True,
        "retries": 1,
        "mode": "auto",
        "label": "均衡",
        "note": "默认链路",
    },
    "precise": {
        "top_k": 12,
        "checks": True,
        "web": True,
        "retries": 2,
        "mode": "auto",
        "label": "精准",
        "note": "更多召回 + 两轮纠错",
    },
}


def _format_provider_label(raw: str) -> str:
    """将内部 `provider:model|model` 槽位名格式化为简洁可读标签（如 `zhipu/glm-4-flash-250414`）。"""
    text = (raw or "").strip()
    if not text:
        return ""
    if "|" in text:
        left, right = text.split("|", 1)
        prov = left.split(":", 1)[0].strip() if ":" in left else left.strip()
        model = right.strip()
        if prov and model:
            return f"{prov}/{model}"
        return model or left.strip()
    return text


def _active_model_label(prefer_last_used: bool = False) -> str:
    """当前真正出字的模型名；优先读取实测首字回写标签，避免 /settings/llm 触发重排覆盖。"""
    try:
        from src.config import LLM_BACKEND, LLM_MODEL, get_llm
        from src.llm.auto_selector import get_last_choice

        if LLM_BACKEND == "auto_smart" or prefer_last_used:
            last = get_last_choice()
            raw_slot = str(last.get("slot") or "")
            raw_model = str(last.get("model") or "")
            raw_prov = str(last.get("provider") or "")
            if raw_slot and raw_model:
                return _format_provider_label(f"{raw_slot}|{raw_model}")
            if raw_prov and raw_model:
                return f"{raw_prov}/{raw_model}"
            if raw_model:
                return raw_model

        llm = get_llm(0.3)
        raw_name = str(getattr(llm, "current_provider", None) or LLM_MODEL or "")
        name = _format_provider_label(raw_name)
        if (
            LLM_MODEL
            and raw_name
            and raw_name != LLM_MODEL
            and LLM_MODEL not in raw_name
        ):
            return f"{name} (降级)"
        return name
    except Exception:
        return ""


def _answer_payload(
    state: Dict[str, Any],
    question: str,
    warnings: List[str],
    elapsed: float,
    stages: Optional[List[Dict[str, Any]]] = None,
    *,
    auto_downgraded: bool = False,
    profile: str = "",
    top_k: int = 0,
) -> Dict[str, Any]:
    """把 pipeline 的最终状态转成与 /query 同构的 answer 事件。"""
    cites = [c.model_dump() for c in _to_citations(state.get("citations", []))]
    model_label = _active_model_label(prefer_last_used=True)
    elapsed_ms = int(elapsed * 1000)
    diagnostics: Dict[str, Any] = {}
    try:
        from src.observability.diagnostics import merge_diagnostics

        diagnostics = merge_diagnostics(
            state.get("diagnostics"),
            stage_timings=stages,
            elapsed_ms=elapsed_ms,
            model_label=model_label,
            auto_downgraded=auto_downgraded,
            profile=profile,
            top_k=top_k,
        )
    except Exception:
        diagnostics = {}
    return {
        "type": "answer",
        "content": state.get("answer", ""),
        "answer": state.get("answer", ""),
        "citations": cites,
        "hallucination_score": float(state.get("hallucination_score") or 0.0),
        "fact_check_passed": bool(state.get("fact_check_passed", True)),
        "fact_check_skipped": bool(state.get("fact_check_skipped")),
        "relevant_count": int(state.get("relevant_count") or 0),
        "conflicts": state.get("conflicts") or [],
        "history": state.get("history") or [],
        "stages": stages or [],
        "mode": str(state.get("mode") or get_retrieval_mode()),
        "no_knowledge": bool(state.get("no_knowledge")),
        "used_mock_web": bool(state.get("used_mock_web")),
        "diagnostics": diagnostics,
        "warnings": warnings or [],
        "request_id": uuid.uuid4().hex[:16],
        "elapsed_ms": elapsed_ms,
        "model": model_label,
    }


def _persist_history(
    question: str, result: Dict[str, Any], mode: str, user: str = "local"
) -> None:
    """把成功的问答追加进 data/chat_history.json（与 Streamlit 版共用一份）。

    历史是附加能力：任何失败只记 warning，绝不能让查询本身返回 500
    （部署环境根目录可能只读）。要关闭可用 DEEP_RAG_PERSIST_HISTORY=false。
    """
    flag = os.getenv("DEEP_RAG_PERSIST_HISTORY", "true").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return
    if user == "api":
        return  # 服务账号没有个人历史，避免把机器调用混进任何人的记录
    try:
        metrics = {
            "hallucination_score": result.get("hallucination_score"),
            "fact_check_passed": result.get("fact_check_passed"),
            "relevant_count": result.get("relevant_count"),
            "no_knowledge": result.get("no_knowledge"),
        }
        cites = result.get("citations") or []
        trace = result.get("history") or []
        if user == "local":
            # 单用户本地模式沿用旧的全局历史文件，保持与 Streamlit 版一致
            from src.ui.history_manager import save_qa

            save_qa(
                question,
                result.get("answer", ""),
                mode=mode,
                metrics=metrics,
                citations=cites,
                agent_trace=trace,
            )
        else:
            from src.ui.user_history import add

            add(
                user,
                question,
                result.get("answer", ""),
                mode=mode,
                metrics=metrics,
                citations=cites,
                agent_trace=trace,
            )
    except Exception as e:  # pragma: no cover - 取决于部署环境是否可写
        logger.warning("历史写入失败（不影响本次查询）: %s", e)


@app.post("/query", response_model=QueryResponse)
def query_endpoint(
    req: QueryRequest, request: Request, user: str = Depends(require_access)
):
    """单次 RAG 查询（非流式）。要逐字输出请用 /query/stream。"""
    request_id = _ensure_request_id(request)
    col_name = _check_collection_or_raise(req.collection_name)
    REQUEST_COUNT["query"] += 1
    client = _client_ip(request)
    try:
        question, warnings = sanitize_question(req.question)
    except ValueError as e:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))

    _enforce_budget_or_429(request_id, client)

    t0 = time.time()
    try:
        result = rag_query(
            question,
            collection_name=col_name,
            max_retries=req.max_retries,
        )
    except Exception as e:
        REQUEST_COUNT["errors"] += 1
        latency_guard.record(time.time() - t0)
        logger.exception("Query failed")
        audit_log(
            "query_error",
            request_id=request_id,
            client=client,
            detail={"err": str(e)[:300], "user": user},
            level="error",
        )
        raise HTTPException(status_code=500, detail="Query failed")
    latency_guard.record(time.time() - t0)

    audit_log(
        "query_ok",
        request_id=request_id,
        client=client,
        detail={
            "collection": col_name,
            "user": user,
            "no_knowledge": bool(result.get("no_knowledge")),
            "hallucination_score": result.get("hallucination_score"),
        },
    )

    _persist_history(
        question, result, str(result.get("mode") or get_retrieval_mode()), user
    )

    return QueryResponse(
        question=question,
        answer=result.get("answer", ""),
        citations=_to_citations(result.get("citations", [])),
        hallucination_score=float(result.get("hallucination_score") or 0.0),
        fact_check_passed=bool(result.get("fact_check_passed", True)),
        relevant_count=int(result.get("relevant_count") or 0),
        conflicts=result.get("conflicts") or [],
        history=result.get("history") or [],
        mode=str(result.get("mode") or get_retrieval_mode()),
        no_knowledge=bool(result.get("no_knowledge")),
        used_mock_web=bool(result.get("used_mock_web")),
        diagnostics=(
            result.get("diagnostics")
            if isinstance(result.get("diagnostics"), dict)
            else {}
        ),
        request_id=request_id,
        warnings=warnings,
    )


@app.post("/query/stream")
def query_stream(
    req: QueryRequest, request: Request, user: str = Depends(require_access)
):
    """流式查询：token 逐字下发，metadata 收尾。"""
    request_id = _ensure_request_id(request)
    col_name = _check_collection_or_raise(req.collection_name)
    REQUEST_COUNT["query_stream"] += 1
    client = _client_ip(request)
    try:
        question, warnings = sanitize_question(req.question)
    except ValueError as e:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))

    _enforce_budget_or_429(request_id=request_id, client=client)

    profile = _PROFILE_PRESETS.get(
        (req.profile or "balanced").lower(), _PROFILE_PRESETS["balanced"]
    )
    # 最近连续变慢时自动降到最省的一档；显式选精准的不动，那是用户在拿速度换质量
    auto_downgraded = (
        latency_guard.is_degraded() and (req.profile or "balanced").lower() != "precise"
    )
    if auto_downgraded:
        profile = _PROFILE_PRESETS["fast"]
    top_k = int(req.top_k or profile["top_k"])
    cancel_event = threading.Event()

    def sse(obj: Dict[str, Any]) -> str:
        return f"data: {json.dumps(obj, ensure_ascii=False)}\n\n"

    def event_stream():
        t0 = time.time()
        recorded = False
        yield sse(
            {
                "type": "accepted",
                "profile": "fast" if auto_downgraded else (req.profile or "balanced"),
                "top_k": top_k,
                "collection": col_name,
                "degraded": auto_downgraded,
                "request_id": request_id,
            }
        )
        try:
            if warnings:
                yield sse({"type": "warning", "content": warnings})

            from src.pipeline.run import stream_query as rag_stream_query

            final = None
            collected_stages: List[Dict[str, Any]] = []
            for ev in rag_stream_query(
                question,
                collection_name=col_name,
                max_retries=min(int(req.max_retries), profile["retries"]),
                mode=None if profile["mode"] == "auto" else profile["mode"],
                top_k=top_k,
                run_checks=profile["checks"],
                allow_web=profile["web"],
                profile="fast" if auto_downgraded else (req.profile or "balanced"),
                cancel_event=cancel_event,
            ):
                if cancel_event.is_set():
                    break
                if ev.get("type") == "token":
                    yield sse({"type": "token", "content": ev.get("content", "")})
                elif ev.get("type") == "stage":
                    collected_stages.append(
                        {
                            "name": ev.get("name", ""),
                            "label": ev.get("label") or ev.get("name", ""),
                            "elapsed_ms": int(ev.get("elapsed_ms") or 0),
                        }
                    )
                    yield sse(ev)
                elif ev.get("type") == "metadata":
                    final = ev.get("state") or {}

            if final is None:
                raise RuntimeError("流式链路没有返回 metadata")

            for step in final.get("history") or []:
                yield sse({"type": "step", "content": step})

            payload = _answer_payload(
                final,
                question,
                warnings,
                time.time() - t0,
                stages=collected_stages,
                auto_downgraded=auto_downgraded,
                profile="fast" if auto_downgraded else (req.profile or "balanced"),
                top_k=top_k,
            )
            payload["request_id"] = request_id
            _persist_history(question, final, payload["mode"], user)
            latency_guard.record(time.time() - t0)
            recorded = True
            yield sse(payload)
            yield sse(
                {
                    "type": "done",
                    "request_id": request_id,
                    "mode": payload["mode"],
                }
            )

            audit_log(
                "query_stream_ok",
                request_id=request_id,
                client=client,
                detail={
                    "user": user,
                    "no_knowledge": payload["no_knowledge"],
                    "hallucination_score": payload["hallucination_score"],
                },
            )
        except GeneratorExit:
            cancel_event.set()
            logger.info("Stream client disconnected early (request_id=%s)", request_id)
            return
        except Exception as e:
            cancel_event.set()
            REQUEST_COUNT["errors"] += 1
            if not recorded:
                latency_guard.record(time.time() - t0)
                recorded = True
            logger.exception("Stream query failed")
            yield sse({"type": "error", "message": "Query failed"})
        finally:
            if not recorded:
                latency_guard.record(time.time() - t0)

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


# ═══════════════════════════════════════════════════════════════════════
# 前端托管与只读浏览端点（2026-12-07，方案 B：脱离 Streamlit）
# ─────────────────────────────────────────────────────────────────────
# 设计约束：
#   · 静态资源与 / 不做鉴权（页面本身不含数据），数据端点一律 Depends(require_access)
#   · 向量库只读端点全部走 Qdrant 客户端工厂，**绝不回退 ChromaDB/local 模式**，
#     避免在服务端进程里创建 PersistentClient（历史损坏六次的根因）
#   · 向量库没起时返回 degraded 说明，不抛 500，前端据此显示"离线"
#   · 报告与数据集浏览必须防路径穿越：文件名白名单正则 + resolve 后复核父目录
# ═══════════════════════════════════════════════════════════════════════
FRONTEND_DIR = _ROOT / "frontend"
EVAL_DIR = _ROOT / "evaluation"
REPORTS_DIR = EVAL_DIR / "reports"

if FRONTEND_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def frontend_index():
    """返回前端单页。找不到文件时给可读的 404，而不是神秘空白页。"""
    index = FRONTEND_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(
            status_code=404, detail="前端未安装：frontend/index.html 不存在"
        )
    return FileResponse(
        str(index), media_type="text/html", headers={"Cache-Control": "no-store"}
    )


# 页面用相对路径引用资源（file:// 预览、反代改前缀都不至于 404）。
# 生产环境仍可用 /static/style.css，这两条只是同源兜底。
@app.get("/style.css", include_in_schema=False)
def frontend_css():
    fp = FRONTEND_DIR / "style.css"
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="样式文件不存在")
    # 开发期频繁改前端，禁掉强缓存，免得刷新看不到变化
    return FileResponse(
        str(fp), media_type="text/css", headers={"Cache-Control": "no-store"}
    )


@app.get("/app.js", include_in_schema=False)
def frontend_js():
    fp = FRONTEND_DIR / "app.js"
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="脚本文件不存在")
    return FileResponse(
        str(fp),
        media_type="application/javascript",
        headers={"Cache-Control": "no-store"},
    )


@app.get("/history")
def history_endpoint(
    limit: int = 50,
    q: Optional[str] = None,
    request_id: str = Depends(require_access),
):
    """只读问答历史。q 存在时走关键词检索，否则按时间倒序取最近 limit 条。"""
    limit = max(1, min(int(limit or 50), 200))
    if request_id == "api":
        return {
            "available": True,
            "query": q or "",
            "total": 0,
            "items": [],
            "stats": {"user": "api", "note": "服务账号无个人历史"},
        }

    try:
        if request_id == "local":
            # 单用户本地模式：沿用旧的全局历史文件
            from src.ui.history_manager import (
                get_history_stats,
                load_history,
                search_history,
            )

            items = search_history(q) if q else load_history(limit=limit)
            stats = get_history_stats()
        else:
            from src.ui.user_history import load as uh_load
            from src.ui.user_history import search as uh_search
            from src.ui.user_history import stats as uh_stats

            items = uh_search(request_id, q, limit) if q else uh_load(request_id, limit)
            stats = uh_stats(request_id)
    except Exception as e:
        logger.warning("历史读取失败: %s", e)
        return {
            "available": False,
            "reason": f"历史读取失败：{type(e).__name__}",
            "items": [],
            "stats": {},
        }

    items = list(items or [])[:limit]
    # 登录用户首次进来时，提示"旧版单机历史"可导入：老数据没有归属账号，不能自动塞给谁
    legacy_total = 0
    if request_id not in ("api", "local") and not items:
        try:
            from src.ui.history_manager import get_history_stats

            legacy_total = int(get_history_stats().get("total") or 0)
        except Exception:
            legacy_total = 0
    return {
        "available": True,
        "query": q or "",
        "total": len(items),
        "items": items,
        "stats": stats,
        "owner": request_id,
        "legacy_total": legacy_total,
    }


@app.post("/history/import-legacy")
def import_legacy_history(request_id: str = Depends(require_access)):
    """把旧版单机历史（data/chat_history.json，无 user 字段）导入当前账号。

    不自动做：老记录没有归属人，自动分给第一个登录的账号等于替用户做归属决定。
    只在这名用户明确点"导入"时执行，按 (时间, 问题) 去重，重复调用安全。
    """
    if request_id in ("api", "local"):
        raise HTTPException(status_code=400, detail="当前模式无需导入")
    from src.ui.history_manager import load_history
    from src.ui.user_history import add as uh_add
    from src.ui.user_history import load as uh_load

    existing = {
        (it.get("timestamp"), it.get("question")) for it in uh_load(request_id, 500)
    }
    imported = 0
    for it in reversed(load_history(limit=500)):
        key = (it.get("timestamp"), it.get("question"))
        if key in existing:
            continue
        uh_add(
            request_id,
            str(it.get("question") or ""),
            str(it.get("answer") or ""),
            mode=str(it.get("mode") or ""),
            metrics=it.get("metrics") or {},
            citations=it.get("citations") or [],
            agent_trace=it.get("agent_trace") or [],
            timestamp=str(it.get("timestamp") or ""),
        )
        imported += 1
    return {"imported": imported, "user": request_id}


@app.get("/collections/all")
def collections_all(request_id: str = Depends(require_access)):
    """列出全部集合与点数。只读，只走 Qdrant，失败降级不报 500。

    一并返回 `default_collection` 与 `embedding_dim`，让前端首次打开或旧缓存失效时
    自动选中维度匹配的可用集合（无需新用户手动切换）。
    """
    try:
        from src.config import QDRANT_COLLECTION
        from src.retrieval.qdrant_retriever import (
            _resolve_vector_size,
            list_collection_stats,
        )

        target_dim = int(_resolve_vector_size())
        items = list_collection_stats()
        # 隐藏内部系统集合（如 _deeprag_sys，内含 session secret）
        items = [
            it
            for it in items
            if not str(it.get("name") or "").startswith("_")
        ]
        # 有内容的排前面；维度匹配当前 embedding 的集合优先，避免默认落到错维旧库
        default_col = (QDRANT_COLLECTION or "").strip()
        for it in items:
            it_dim = it.get("dim")
            it["compatible"] = (it_dim is None) or (int(it_dim) == target_dim)

        items.sort(
            key=lambda i: (
                0 if (int(i.get("points") or 0) > 0 and i.get("compatible")) else 1,
                0 if i.get("name") == default_col else 1,
                -int(i.get("points") or 0),
                str(i.get("name") or ""),
            )
        )
        picked = default_col
        compat_nonempty = [
            i["name"]
            for i in items
            if int(i.get("points") or 0) > 0 and i.get("compatible")
        ]
        if compat_nonempty and picked not in compat_nonempty:
            picked = compat_nonempty[0]
        elif not picked and items:
            picked = items[0]["name"]

        total = sum(
            int(i.get("points") or 0) for i in items if int(i.get("points") or 0) > 0
        )
        return {
            "degraded": False,
            "collections": items,
            "total_points": total,
            "default_collection": picked,
            "embedding_dim": target_dim,
        }
    except Exception as e:
        logger.info("集合列表降级（向量库未就绪）: %s", e)
        return {
            "degraded": True,
            "collections": [],
            "total_points": 0,
            "reason": f"向量库不可用：{type(e).__name__}",
        }


@app.get("/collections/{name}/docs")
def collection_docs(
    name: str, limit: int = 10, request_id: str = Depends(require_access)
):
    """抽样查看集合内文档（payload 里的 content 与元数据）。只读。"""
    name = _check_collection_or_raise(name)
    limit = max(1, min(int(limit or 10), 50))
    try:
        from src.retrieval.qdrant_client_factory import get_qdrant_client

        client = get_qdrant_client()
        info = client.get_collection(name)
        points, _ = client.scroll(
            collection_name=name, limit=limit, with_payload=True, with_vectors=False
        )
        docs = []
        for pt in points:
            payload = dict(pt.payload or {})
            content = str(payload.pop("content", "") or "")
            docs.append(
                {
                    "id": str(pt.id),
                    "content": content[:800],
                    "meta": {str(k): str(v)[:120] for k, v in payload.items()},
                }
            )
        return {
            "available": True,
            "collection": name,
            "points": int(info.points_count or 0),
            "items": docs,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.info("集合文档读取降级: %s", e)
        return {
            "available": False,
            "collection": name,
            "points": 0,
            "items": [],
            "reason": f"向量库不可用：{type(e).__name__}",
        }


@app.get("/collections/{name}/search")
def collection_search(
    name: str,
    q: str = "",
    limit: int = 8,
    request_id: str = Depends(require_access),
):
    """在集合内搜片段：BM25 + 向量混合检索，返回正文、来源与分数。只读。"""
    name = _check_collection_or_raise(name)
    query = (q or "").strip()
    if not query:
        raise HTTPException(status_code=400, detail="q 不能为空")
    limit = max(1, min(int(limit or 8), 20))
    try:
        from src.pipeline.caches import _peek_cached_bm25
        from src.retrieval.qdrant_hybrid import QdrantHybridRetriever
        from src.retrieval.qdrant_indexer import QdrantIndexer

        indexer = QdrantIndexer(name)
        bm25 = _peek_cached_bm25(name)
        hybrid = QdrantHybridRetriever(indexer, bm25=bm25)

        # 库内搜索以关键词为主、语义为辅。实测 RRF 对半融合会让语义路里的字幕稿
        # 把精准文档挤掉（搜「ReAct 与函数调用」时前四条全是字幕），而 BM25 单路能
        # 把 function-call.md 排到第一，所以这里先取关键词结果，再用语义结果补位。
        def _is_transcript(src) -> bool:
            """字幕整理稿口语化、词频高，排到结构化文档后面（不排除）。"""
            s = str(src or "")
            return "字幕" in s or "教程精校" in s

        kw_docs = (
            hybrid._bm25_search(query, top_k=limit * 2) if bm25 is not None else []
        )
        # 字幕整理稿词频高，容易把结构化文档挤下去；同类里保持 BM25 原序，只把字幕挪后
        kw_docs.sort(key=lambda d: 1 if _is_transcript(d.get("source")) else 0)
        vec_docs = hybrid._vector_search(query, top_k=limit * 4)
        vec_docs.sort(
            key=lambda d: (
                1 if _is_transcript(d.get("source")) else 0,
                -(d.get("_score") or 0),
            )
        )

        items = []
        per_source: dict = {}
        seen = set()

        try:
            import jieba

            from src.retrieval.bm25_retriever import DEFAULT_STOPWORDS as _STOP
        except Exception:  # noqa: BLE001 - 分词不可用时退化为不做覆盖检查
            jieba, _STOP = None, set()

        def _cover(d: dict) -> int:
            """查询里有多少个实词真的出现在这段正文。BM25 分是批内归一化的，
            1.0 只代表这批里最高，库外话题凑个「什么」也能拿 1.0，靠实词覆盖把假命中挡掉。"""
            if jieba is None:
                return 1
            content = str(d.get("content") or "")
            terms = [
                t for t in jieba.cut(query) if len(t.strip()) > 1 and t not in _STOP
            ]
            return sum(1 for t in terms if t in content)

        def _push(d: dict, match: str) -> bool:
            src = str(d.get("source") or (d.get("metadata") or {}).get("source") or "")
            did = str(d.get("doc_id") or "")
            score = float(d.get("_bm25_score") or d.get("_score") or 0)
            if match == "keyword" and (score <= 0 or _cover(d) == 0):
                return False
            if did in seen:
                return False
            seen.add(did)
            per_source[src] = per_source.get(src, 0) + 1
            if per_source[src] > 2:
                return False
            items.append(
                {
                    "id": did,
                    "content": str(d.get("content") or "")[:800],
                    "source": src,
                    "page": d.get("page") or 0,
                    "match": match,
                    "score": score,
                }
            )
            return True

        for d in kw_docs:
            if len(items) >= limit:
                break
            _push(d, "keyword")
        for d in vec_docs:
            if len(items) >= limit:
                break
            _push(d, "semantic")

        terms = [t for t in re.split(r"[\s,，、;；/]+", query) if len(t) >= 2]
        if terms:
            items.sort(key=lambda it: -sum(1 for t in terms if t in it["source"]))
        items = items[:limit]
        return {
            "available": True,
            "collection": name,
            "query": query,
            "items": items,
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.info("集合检索降级: %s", e)
        return {
            "available": False,
            "collection": name,
            "query": query,
            "items": [],
            "reason": f"向量库不可用：{type(e).__name__}",
        }


_REPORT_NAME_RE = re.compile(
    r"^[A-Za-z0-9\u4e00-\u9fff][A-Za-z0-9._\u4e00-\u9fff-]*\.(md|json|txt)$"
)
_DATASET_FILES = (
    "e2e_20.json",
    "golden_test_set.json",
    "multidim_cases.json",
    "multidim_cases_psych_heavy_backup.json",
    "test_dataset.json",
    "adversarial_cases.json",
    "feedback_log.json",
)


class RuntimeSettings(BaseModel):
    reranker: Optional[bool] = None
    retrieval_mode: Optional[str] = None


@app.get("/settings/runtime")
def get_runtime_settings(request_id: str = Depends(require_access)):
    from src.config import ENABLE_RERANKER, ENABLE_SELF_RAG_LOOP, RETRIEVAL_MODE

    return {
        "profiles": [
            {
                "name": k,
                "label": v["label"],
                "top_k": v["top_k"],
                "checks": v["checks"],
                "note": v["note"],
            }
            for k, v in _PROFILE_PRESETS.items()
        ],
        "reranker": bool(ENABLE_RERANKER),
        "retrieval_mode": RETRIEVAL_MODE,
        "self_rag_loop": bool(ENABLE_SELF_RAG_LOOP),
        "note": "reranker 与检索模式即时生效；Self-RAG 闭环需重启，且只影响同步 /query 链路。",
    }


@app.post("/settings/runtime")
def set_runtime_settings(
    payload: RuntimeSettings,
    request: Request,
    user: str = Depends(require_admin_access),
):
    import src.config as cfg

    request_id = _ensure_request_id(request)
    if payload.reranker is not None:
        cfg.ENABLE_RERANKER = bool(payload.reranker)
    if payload.retrieval_mode:
        mode = payload.retrieval_mode.strip()
        if mode not in {"enhanced", "hybrid", "agentic", "agentic_react"}:
            raise HTTPException(status_code=400, detail="未知检索模式")
        cfg.RETRIEVAL_MODE = mode
    audit_log(
        "runtime_settings",
        request_id=request_id,
        detail={"reranker": payload.reranker, "mode": payload.retrieval_mode, "user": user},
    )
    return {"status": "ok"}


@app.get("/evaluation/reports")
def evaluation_reports(request_id: str = Depends(require_access)):
    """只读列出 evaluation/reports 下的真实报告文件。"""
    if not REPORTS_DIR.is_dir():
        return {"available": False, "reason": "reports 目录不存在", "items": []}
    items = []
    for fp in sorted(
        REPORTS_DIR.iterdir(), key=lambda x: x.stat().st_mtime, reverse=True
    ):
        if not fp.is_file() or fp.suffix.lower() not in {".md", ".json", ".txt"}:
            continue
        st = fp.stat()
        items.append(
            {
                "name": fp.name,
                "size": st.st_size,
                "mtime": datetime.fromtimestamp(
                    st.st_mtime, tz=timezone.utc
                ).isoformat(),
            }
        )
    return {
        "available": True,
        "dir": "evaluation/reports",
        "total": len(items),
        "items": items[:200],
    }


@app.get("/evaluation/reports/{name}")
def evaluation_report_detail(name: str, request_id: str = Depends(require_access)):
    """读取单份报告正文（截断 200KB）。"""
    if not _REPORT_NAME_RE.match(name or "") or name != Path(name).name:
        raise HTTPException(status_code=400, detail="非法的报告名")
    fp = (REPORTS_DIR / name).resolve()
    try:
        fp.relative_to(REPORTS_DIR.resolve())
    except ValueError:
        raise HTTPException(status_code=403, detail="路径越界")
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="报告不存在")
    raw = fp.read_text(encoding="utf-8", errors="replace")
    return {
        "name": name,
        "size": fp.stat().st_size,
        "truncated": len(raw) > 200_000,
        "content": raw[:200_000],
    }


@app.get("/evaluation/datasets")
def evaluation_datasets(request_id: str = Depends(require_access)):
    """只读列出测试集与错题集摘要（条数、字段名），不返回全量内容。"""
    items = []
    for name in _DATASET_FILES:
        fp = EVAL_DIR / name
        if not fp.is_file():
            continue
        item: Dict[str, Any] = {"name": name, "size": fp.stat().st_size}
        try:
            data = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            item.update({"kind": "unparsed", "count": 0})
            items.append(item)
            continue
        if isinstance(data, list):
            item["kind"] = "cases"
            item["count"] = len(data)
            if data and isinstance(data[0], dict):
                item["fields"] = list(data[0])[:12]
        elif isinstance(data, dict):
            item["kind"] = "mapping"
            item["count"] = len(data)
            item["fields"] = list(data)[:12]
        else:
            item["kind"] = "scalar"
            item["count"] = 1
        items.append(item)
    return {"available": True, "dir": "evaluation", "items": items}


@app.get("/evaluation/datasets/{name}")
def evaluation_dataset_detail(
    name: str, limit: int = 200, request_id: str = Depends(require_access)
):
    """读取单个测试集的用例（最多 limit 条），供前端"一键填入问答台"。"""
    if name not in _DATASET_FILES:
        raise HTTPException(status_code=400, detail="不在允许的数据集白名单内")
    fp = EVAL_DIR / name
    if not fp.is_file():
        raise HTTPException(status_code=404, detail="数据集不存在")
    limit = max(1, min(int(limit or 200), 500))
    try:
        data = json.loads(fp.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        raise HTTPException(status_code=422, detail="数据集不是合法 JSON")
    cases = []
    if isinstance(data, list):
        for row in data[:limit]:
            if isinstance(row, dict):
                q = row.get("question") or row.get("query") or row.get("q") or ""
                cases.append(
                    {
                        "question": str(q)[:500],
                        "answer": str(row.get("answer") or row.get("expected") or "")[
                            :300
                        ],
                        "category": str(row.get("category") or row.get("type") or "")[
                            :60
                        ],
                    }
                )
            elif isinstance(row, str):
                cases.append({"question": row[:500], "answer": "", "category": ""})
    return {"name": name, "total": len(cases), "cases": cases}


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    REQUEST_COUNT["errors"] += 1
    rid = getattr(request.state, "request_id", "")
    logger.exception("Unhandled error rid=%s", rid)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error", "request_id": rid},
    )


if __name__ == "__main__":
    import uvicorn

    from src.config import assert_gpu_ready

    assert_gpu_ready("api")
    # 默认仅绑定本机回环；容器部署通过 Dockerfile CMD 显式传 --host 0.0.0.0。
    uvicorn.run(
        app,
        host=os.getenv("API_HOST", "127.0.0.1"),
        port=int(os.getenv("API_PORT", "8000")),
    )
