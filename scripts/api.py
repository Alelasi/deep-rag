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
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import sys
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# 保证项目根在 path
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from src.config import (
    ENABLE_AGENTIC_RAG,
    ENABLE_SELF_RAG_LOOP,
    PACKAGE_VERSION,
    CAPABILITY_VERSION,
    VECTOR_DB,
)
from src.graph import query as rag_query, get_indexer, _indexers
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
    # README 与 CLAUDE.md 都教 `python scripts/api.py` 直接启动，这条路径必须
    # 接入统一日志；否则 basicConfig 会各自重配 root logger，统一日志形同虚设。
    from src.logging_config import configure_logging
    configure_logging()  # 幂等：重复调用不会叠加 handler
except Exception:
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)

# --- 企业化能力（可观测 / 成本 / 合规 / 多租户）---------------------------
# 全部走软导入：这些是增强能力，任何一个模块出问题都不该让 API 起不来。
# 导入失败时相关端点降级为 "unavailable"，主链路不受影响。
try:
    from src.observability import (
        cost_tracker,
        performance_monitor,
        BudgetExceededError,
        install_pii_log_filter,
        is_pii_redaction_enabled,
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
        set_current_tenant,
        reset_current_tenant,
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


def _index_directory_ex(collection_name: str, directory: str, *, mode: str, prune: bool) -> Dict[str, int]:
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

    # 预算状态提示
    if OBSERVABILITY_AVAILABLE:
        try:
            budget = cost_tracker.get_summary().get("budget")
            if budget:
                logger.info(
                    "LLM 预算：限额 $%.2f，强制拦截=%s",
                    budget["limit_usd"], budget.get("enforce"),
                )
            else:
                logger.info("LLM 预算未配置；可通过 POST /budget 设置上限。")
        except Exception:
            logger.debug("读取预算状态失败", exc_info=True)


class QueryRequest(BaseModel):
    question: str = Field(..., description="用户问题", min_length=1)
    collection_name: str = Field("default", description="知识库集合名")
    max_retries: int = Field(2, ge=0, le=5, description="Corrective 最大重试")


class Citation(BaseModel):
    source: Optional[str] = None
    page: Optional[int] = None
    text: Optional[str] = None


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
    no_knowledge: bool = False
    used_mock_web: bool = False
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
    directory: str = Field(..., min_length=1, description="文档目录（须在 INDEX_ALLOWED_ROOTS 内）")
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
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return "unknown"


async def require_auth(
    request: Request,
    x_api_key: Optional[str] = Header(default=None, alias="X-API-Key"),
    authorization: Optional[str] = Header(default=None),
) -> str:
    """鉴权 + 限流。返回 request_id。"""
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:16]
    request.state.request_id = request_id
    client = _client_ip(request)

    token = x_api_key or authorization
    if is_auth_enabled():
        # 优先 API Key；开启 JWT 时允许 Bearer JWT 通过
        authed = verify_api_key(token) or (is_jwt_enabled() and verify_jwt(token))
        if not authed:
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


@app.get("/health")
async def health():
    REQUEST_COUNT["health"] += 1
    return {
        "status": "healthy",
        "version": PACKAGE_VERSION,
        "capability_version": CAPABILITY_VERSION,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "uptime_seconds": int(time.time() - START_TIME),
        "auth_enabled": is_auth_enabled(),
    }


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
async def metrics():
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

    return f"""# HELP deeprag_uptime_seconds Application uptime in seconds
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
""" + _render_extended_metrics()


def _prom_label(value: Any) -> str:
    """转义 Prometheus label 值：反斜杠、双引号、换行。

    模型名/租户名来自外部输入，不转义会直接产出非法的 exposition 格式，
    导致 Prometheus 整个抓取失败（不是只丢一条指标）。
    """
    return (
        str(value)
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
    )


def _render_extended_metrics() -> str:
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

        if summary.get("by_tenant"):
            lines.append("\n# HELP deeprag_llm_cost_by_tenant_usd Cost per tenant")
            lines.append("# TYPE deeprag_llm_cost_by_tenant_usd counter")
            for tenant, stats in summary["by_tenant"].items():
                lines.append(
                    f'deeprag_llm_cost_by_tenant_usd{{tenant="{_prom_label(tenant)}"}} '
                    f'{stats["cost_usd"]:.8f}'
                )

        budget = summary.get("budget")
        lines.append("\n# HELP deeprag_budget_limit_usd Configured budget limit (0=unset)")
        lines.append("# TYPE deeprag_budget_limit_usd gauge")
        lines.append(f"deeprag_budget_limit_usd {budget['limit_usd'] if budget else 0}")
        lines.append("\n# HELP deeprag_budget_usage_ratio Budget usage ratio (0-1+)")
        lines.append("# TYPE deeprag_budget_usage_ratio gauge")
        lines.append(f"deeprag_budget_usage_ratio {budget['usage_rate'] if budget else 0}")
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
                        f'{stats.get(q, 0):.3f}'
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
    enforce: bool = Field(
        False, description="是否硬拦截：超限时 /query 直接返回 429"
    )


@app.get("/budget")
async def get_budget(request_id: str = Depends(require_auth)):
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
    request_id: str = Depends(require_auth),
):
    """设置预算上限与拦截策略（需鉴权）。

    enforce=True 后，/query 会在真正调用 LLM 之前做准入检查，
    超限直接返回 429，而不是把钱烧完再报错。
    """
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
            },
        )
    except Exception:
        logger.warning("预算变更审计写入失败（配置已生效）", exc_info=True)

    return {"status": "ok", "budget": cost_tracker.get_summary()["budget"]}


@app.get("/collections")
async def list_collections(request_id: str = Depends(require_auth)):
    return {"collections": list(_indexers.keys()), "request_id": request_id}


@app.post("/index", response_model=IndexResponse)
async def index_docs(req: IndexRequest, request: Request, request_id: str = Depends(require_auth)):
    REQUEST_COUNT["index"] += 1
    client = _client_ip(request)
    try:
        docs_path = validate_index_path(req.docs_dir)
    except PermissionError as e:
        REQUEST_COUNT["errors"] += 1
        audit_log("index_denied", request_id=request_id, client=client, detail={"err": str(e)}, level="warning")
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))

    try:
        indexer = get_indexer(req.collection_name)
        count = indexer.index_directory(str(docs_path))
    except Exception as e:
        REQUEST_COUNT["errors"] += 1
        logger.exception("Index failed")
        audit_log("index_error", request_id=request_id, client=client, detail={"err": str(e)}, level="error")
        raise HTTPException(status_code=500, detail="Index failed")

    audit_log(
        "index_ok",
        request_id=request_id,
        client=client,
        detail={"collection": req.collection_name, "chunks": count, "path": str(docs_path)},
    )
    return IndexResponse(
        collection_name=req.collection_name,
        indexed_chunks=count,
        request_id=request_id,
    )


@app.post("/index/incremental", response_model=IncrementalIndexResponse)
async def index_incremental(
    req: IncrementalIndexRequest,
    request: Request,
    request_id: str = Depends(require_auth),
):
    """三态索引：skip（等价旧行为）/ incremental（指纹增量）/ force（全量覆盖）。"""
    REQUEST_COUNT["index"] += 1
    client = _client_ip(request)

    mode = (req.mode or "incremental").strip().lower()
    if mode not in INDEX_MODES:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=f"未知 mode={req.mode!r}，可选 {list(INDEX_MODES)}")

    try:
        docs_path = validate_index_path(req.directory)
    except PermissionError as e:
        REQUEST_COUNT["errors"] += 1
        audit_log("index_denied", request_id=request_id, client=client, detail={"err": str(e)}, level="warning")
        raise HTTPException(status_code=403, detail=str(e))
    except ValueError as e:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))

    try:
        stats = _index_directory_ex(req.collection, str(docs_path), mode=mode, prune=req.prune)
    except PermissionError as e:
        REQUEST_COUNT["errors"] += 1
        audit_log(
            "index_write_protected",
            request_id=request_id,
            client=client,
            detail={"collection": req.collection, "err": str(e)[:300]},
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
        audit_log("index_error", request_id=request_id, client=client, detail={"err": str(e)[:300]}, level="error")
        raise HTTPException(status_code=500, detail="Index failed")

    audit_log(
        "index_incremental_ok",
        request_id=request_id,
        client=client,
        detail={"collection": req.collection, "mode": mode, "prune": req.prune, "stats": stats},
    )
    return IncrementalIndexResponse(
        collection_name=req.collection,
        directory=str(docs_path),
        mode=mode,
        prune=req.prune,
        stats=stats,
        request_id=request_id,
    )


if MULTIPART_AVAILABLE:
    from fastapi import File, Form, UploadFile

    @app.post("/documents/upload", response_model=UploadResponse)
    async def upload_documents(
        request: Request,
        files: List[UploadFile] = File(..., description="待入库文档（可多选）"),
        collection: str = Form("default", description="目标集合名"),
        request_id: str = Depends(require_auth),
    ):
        """接收上传文档 → 落临时目录 → incremental 入库 → 删除临时目录。"""
        REQUEST_COUNT["index"] += 1
        client = _client_ip(request)

        active_exts = _active_index_exts()
        accepted: List[str] = []
        rejected: List[RejectedFile] = []
        tmpdir = tempfile.mkdtemp(prefix="deeprag_upload_")

        try:
            for upload in files or []:
                raw_name = upload.filename or ""
                safe_name = Path(raw_name).name  # 防目录穿越
                if not safe_name:
                    rejected.append(RejectedFile(filename=raw_name, reason="文件名为空"))
                    continue
                ext = Path(safe_name).suffix.lower()
                if ext not in active_exts:
                    rejected.append(
                        RejectedFile(
                            filename=safe_name,
                            reason=f"扩展名 {ext or '<none>'} 当前不可解析，支持：{', '.join(active_exts)}",
                        )
                    )
                    continue
                target = Path(tmpdir) / safe_name
                try:
                    with open(target, "wb") as fh:
                        shutil.copyfileobj(upload.file, fh)
                except Exception as e:  # noqa: BLE001 - 单文件落盘失败不应中断整批
                    rejected.append(RejectedFile(filename=safe_name, reason=f"写入临时目录失败: {str(e)[:120]}"))
                    continue
                finally:
                    try:
                        await upload.close()
                    except Exception:
                        pass
                accepted.append(safe_name)

            if not accepted:
                return UploadResponse(
                    collection_name=collection,
                    mode="incremental",
                    accepted=[],
                    rejected=rejected,
                    stats={"added": 0, "updated": 0, "skipped": 0, "deleted": 0, "files": 0, "errors": 0},
                    supported_exts=active_exts,
                    request_id=request_id,
                )

            try:
                stats = _index_directory_ex(collection, tmpdir, mode="incremental", prune=False)
            except PermissionError as e:
                REQUEST_COUNT["errors"] += 1
                audit_log(
                    "upload_write_protected",
                    request_id=request_id,
                    client=client,
                    detail={"collection": collection, "err": str(e)[:300]},
                    level="warning",
                )
                raise HTTPException(status_code=403, detail=f"{WRITE_PROTECTED_HINT}。{e}")
            except HTTPException:
                raise
            except Exception as e:
                REQUEST_COUNT["errors"] += 1
                logger.exception("Upload index failed")
                audit_log("upload_error", request_id=request_id, client=client, detail={"err": str(e)[:300]}, level="error")
                raise HTTPException(status_code=500, detail="Upload index failed")
        finally:
            shutil.rmtree(tmpdir, ignore_errors=True)

        audit_log(
            "upload_ok",
            request_id=request_id,
            client=client,
            detail={"collection": collection, "accepted": len(accepted), "rejected": len(rejected), "stats": stats},
        )
        return UploadResponse(
            collection_name=collection,
            mode="incremental",
            accepted=accepted,
            rejected=rejected,
            stats=stats,
            supported_exts=active_exts,
            request_id=request_id,
        )

else:  # pragma: no cover - 依赖缺失时的降级分支

    @app.post("/documents/upload")
    async def upload_documents_unavailable(request_id: str = Depends(require_auth)):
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
async def collection_stats_endpoint(name: str, request_id: str = Depends(require_auth)):
    """集合采样统计：向量数、schema 版本分布、写保护状态、样本 source。"""
    try:
        from src.ui.vector_db_manager import collection_stats
        data = collection_stats(name, sample_limit=200, source_limit=20)
    except Exception as e:
        REQUEST_COUNT["errors"] += 1
        logger.exception("Collection stats failed")
        raise HTTPException(status_code=500, detail=f"Collection stats failed: {str(e)[:200]}")

    if not data.get("exists"):
        raise HTTPException(status_code=404, detail=f"Collection not found: {name}")

    return CollectionStatsResponse(request_id=request_id, **data)


@app.get("/parsers", response_model=ParsersResponse)
async def list_parsers(request_id: str = Depends(require_auth)):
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


@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest, request: Request, request_id: str = Depends(require_auth)):
    REQUEST_COUNT["query"] += 1
    client = _client_ip(request)
    try:
        question, warnings = sanitize_question(req.question)
    except ValueError as e:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))

    _enforce_budget_or_429(request_id, client)

    try:
        result = rag_query(
            question,
            collection_name=req.collection_name,
            max_retries=req.max_retries,
        )
    except Exception as e:
        REQUEST_COUNT["errors"] += 1
        logger.exception("Query failed")
        audit_log(
            "query_error",
            request_id=request_id,
            client=client,
            detail={"err": str(e)[:300]},
            level="error",
        )
        raise HTTPException(status_code=500, detail="Query failed")

    audit_log(
        "query_ok",
        request_id=request_id,
        client=client,
        detail={
            "collection": req.collection_name,
            "no_knowledge": bool(result.get("no_knowledge")),
            "hallucination_score": result.get("hallucination_score"),
        },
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
        mode="agentic" if ENABLE_AGENTIC_RAG else "hybrid",
        no_knowledge=bool(result.get("no_knowledge")),
        used_mock_web=bool(result.get("used_mock_web")),
        request_id=request_id,
        warnings=warnings,
    )


@app.post("/query/stream")
async def query_stream(req: QueryRequest, request: Request, request_id: str = Depends(require_auth)):
    REQUEST_COUNT["query_stream"] += 1
    client = _client_ip(request)
    try:
        question, warnings = sanitize_question(req.question)
    except ValueError as e:
        REQUEST_COUNT["errors"] += 1
        raise HTTPException(status_code=400, detail=str(e))

    # 在返回 StreamingResponse 之前拦截：SSE 一旦开流就只能吐 error 事件，
    # 拿不到干净的 429 状态码了。
    _enforce_budget_or_429(request_id, client)

    def event_stream():
        try:
            if warnings:
                yield f"data: {json.dumps({'type': 'warning', 'content': warnings, 'request_id': request_id}, ensure_ascii=False)}\n\n"
            result = rag_query(
                question,
                collection_name=req.collection_name,
                max_retries=req.max_retries,
            )
            for step in result.get("history", []):
                yield f"data: {json.dumps({'type': 'step', 'content': step}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'answer', 'content': result.get('answer', ''), 'no_knowledge': bool(result.get('no_knowledge'))}, ensure_ascii=False)}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'request_id': request_id})}\n\n"
            audit_log("query_stream_ok", request_id=request_id, client=client, detail={})
        except Exception as e:
            REQUEST_COUNT["errors"] += 1
            logger.exception("Stream query failed")
            yield f"data: {json.dumps({'type': 'error', 'message': 'Query failed', 'request_id': request_id})}\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")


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

    uvicorn.run(app, host=os.getenv("API_HOST", "0.0.0.0"), port=int(os.getenv("API_PORT", "8000")))
