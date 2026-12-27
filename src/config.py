"""配置"""

import logging as _logging
import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # 修复 OpenMP 冲突
os.environ["no_proxy"] = "localhost,127.0.0.1"  # 绕过代理，防止 ChromaDB 连接被拦截
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from dotenv import load_dotenv

# override=True: 强制以 .env 的 HTTPS_PROXY/LLM 配置为准，
# 避免 shell 已存在的旧/空 HTTPS_PROXY 使代理设置被忽略（曾导致 Cerebras 直连中国 IP 触发 Cloudflare 1009 → failover 全链卡死）。
load_dotenv(override=True)

# 模块级 logger（必须定义在文件顶部）：
# LLM 降级链路的诊断输出曾用 print 直写 stdout，而 MCP server 正是用 stdout
# 传 JSON-RPC —— print 会污染协议流。统一走 logger。
_cfg_log = _logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).parent.parent

# 可配置根目录：默认用项目根，可用环境变量 DEEP_RAG_HOME 覆盖（指向数据/模型中心）
_DEEP_RAG_HOME_ENV = os.getenv("DEEP_RAG_HOME")
DEEP_RAG_HOME: Path = Path(_DEEP_RAG_HOME_ENV) if _DEEP_RAG_HOME_ENV else PROJECT_ROOT

DATA_DIR = PROJECT_ROOT / "data"

# GPU 自动检测（远程嵌入后端下跳过 torch，保证 1GB 服务器不加载 1.2GB 私有内存）
if os.getenv("EMBEDDING_BACKEND", "local").strip().lower() == "http":
    DEVICE = "remote"
else:
    try:
        import torch

        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        DEVICE = "cpu"


def gpu_policy() -> str:
    """GPU 策略：require（没卡就拒启）| prefer（没卡就警告后退回 CPU）。

    .env 里 DEEP_RAG_GPU_POLICY=require 只写在有 4060 的这台机器上；
    .env 不入库，别人 clone 下来没有这行，默认就是 prefer，不会因为没显卡起不来。
    """
    return os.getenv("DEEP_RAG_GPU_POLICY", "prefer").strip().lower()


def assert_gpu_ready(label: str = "service") -> str:
    """启动自检：有卡必走卡；没卡按策略决定拒启还是降级。"""
    import logging

    log = logging.getLogger(__name__)
    # 远程嵌入后端：服务器进程不加载 torch / sentence_transformers，
    # 省下 1.2–2.0GB 私有内存（由嵌入服务承担 GPU 计算）。
    if os.getenv("EMBEDDING_BACKEND", "local").strip().lower() == "http":
        log.info("[startup:%s] EMBEDDING_BACKEND=http，跳过本地 torch 加载", label)
        return "remote"
    try:
        import torch as _torch
    except ImportError:
        ready, why, name = False, "没装 torch", "-"
    else:
        ready = _torch.cuda.is_available()
        why = "torch 是 CPU 版或驱动不可用" if not ready else ""
        name = _torch.cuda.get_device_name(0) if ready else "-"

    if ready:
        log.info("[startup:%s] GPU 自检通过：%s，DEVICE=%s", label, name, DEVICE)
        return "cuda"

    allow_cpu = os.getenv("DEEP_RAG_ALLOW_CPU", "").strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )
    if gpu_policy() == "require" and not allow_cpu:
        raise RuntimeError(
            f"[startup:{label}] GPU 自检失败：{why}。"
            "本机策略 DEEP_RAG_GPU_POLICY=require（.env），如确需 CPU 请设 DEEP_RAG_ALLOW_CPU=1；"
            "没有显卡的机器请删掉该行或改成 prefer。"
        )

    log.warning(
        "[startup:%s] 未检测到 CUDA（%s），按 GPU 策略 prefer 退回 CPU；嵌入会慢约一个数量级",
        label,
        why,
    )
    return "cpu"


# ChromaDB 数据目录（仅 chroma run --path 使用；代码禁止 PersistentClient）
# 默认中心：项目内 data/chroma（可用 CHROMA_DB_PATH 或 DEEP_RAG_HOME 覆盖）
CHROMA_DB_PATH = os.getenv(
    "CHROMA_DB_PATH",
    str(DEEP_RAG_HOME / "data" / "chroma"),
)
DOCS_DIR = DATA_DIR / "sample_docs"

# ChromaDB 服务器模式（host 用 localhost，勿与 127.0.0.1 混用）
CHROMA_SERVER_HOST = os.getenv("CHROMA_SERVER_HOST", "localhost")
CHROMA_SERVER_PORT = int(os.getenv("CHROMA_SERVER_PORT", "8000"))

_chroma_client = None


def get_chroma_client() -> Any:
    """获取 ChromaDB 客户端 — 使用 HttpClient 连接服务器模式

    安全说明：
    - 禁止使用 PersistentClient 直接访问已有数据库（会导致 HNSW 索引损坏，已发生5次）
    - 必须先启动 ChromaDB 服务器：chroma run --path <DB_PATH> --port 8000
    - 所有代码通过本函数获取 HttpClient，由服务器统一管理 compactor
    """
    global _chroma_client
    if _chroma_client is None:
        import chromadb

        _chroma_client = chromadb.HttpClient(
            host=CHROMA_SERVER_HOST,
            port=CHROMA_SERVER_PORT,
        )
    return _chroma_client


# API Keys
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
ZHIPU_API_KEY = os.getenv("ZHIPU_API_KEY", "")  # 智谱AI（永久免费GLM-4-Flash）
SILICONFLOW_API_KEY = os.getenv("SILICONFLOW_API_KEY", "")  # 硅基流动（免费降级）

# 免费低延迟 API（v3.0新增，2026-07-13实测）
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")  # Groq：LPU芯片，延迟300-800ms
CEREBRAS_API_KEY = os.getenv(
    "CEREBRAS_API_KEY", ""
)  # Cerebras：超快推理，延迟500-600ms
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")  # OpenRouter：免费模型聚合

# LLM后端切换：anthropic / zhipu / openai / ollama / none（规则模式）
LLM_BACKEND = os.getenv("LLM_BACKEND", "auto")
LLM_MODEL = os.getenv("LLM_MODEL", "")
LLM_TEMPERATURE = 0.3  # 向后兼容默认值，新代码应使用 get_temperature()

# v2.9: 动态温度策略 — 根据任务类型调节 temperature
# 事实校验/文档评分需要确定性(temp=0)，答案生成适度创造性(temp=0.3)，
# 查询改写需要多样性(temp=0.5)，创意场景高创造性(temp=0.7)
# 来源：v2.9 动态温度策略设计（事实校验需确定性、答案生成需适度创造性、改写需多样性），
# 经 2026-07 多后端实测确定各任务类型的合适 temperature。
TEMPERATURE_STRATEGY: Dict[str, float] = {
    "fact_check": 0.0,  # 事实校验: 确定性
    "doc_grading": 0.0,  # 文档评分: 确定性
    "generation": 0.3,  # 答案生成: 适度创造性
    "query_rewrite": 0.5,  # 查询改写: 多样性
    "creative": 0.7,  # 创意场景: 高创造性
    "comparison": 0.2,  # 答案对比: 低随机性
    "arbitration": 0.2,  # 仲裁: 低随机性
}


def get_temperature(task_type: str) -> float:
    """根据任务类型获取对应的 temperature 值

    Args:
        task_type: 任务类型，见 TEMPERATURE_STRATEGY 的 key

    Returns:
        对应的 temperature 值，未知类型返回默认值 0.3
    """
    return TEMPERATURE_STRATEGY.get(task_type, 0.3)


# 向量数据库：默认 qdrant（避免 Chroma HNSW 损坏）
VECTOR_DB = os.getenv("VECTOR_DB", "qdrant")  # qdrant / chromadb / lancedb / pgvector
# server=Docker/独立服务（可多客户端同时访问，推荐）
# local=单进程独占磁盘（建库时不能开前端，不推荐日常）
QDRANT_MODE = os.getenv("QDRANT_MODE", "server")
QDRANT_PATH = os.getenv("QDRANT_PATH", str(DEEP_RAG_HOME / "data" / "qdrant_data"))
QDRANT_HOST = os.getenv("QDRANT_HOST", "127.0.0.1")  # 勿用 localhost(IPv6 慢)
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "proj_work")

# pgvector配置
PGVECTOR_HOST = os.getenv("PGVECTOR_HOST", "localhost")
PGVECTOR_PORT = int(os.getenv("PGVECTOR_PORT", "5432"))
PGVECTOR_DB = os.getenv("PGVECTOR_DB", "deep_rag")
PGVECTOR_USER = os.getenv("PGVECTOR_USER", "postgres")
PGVECTOR_PASSWORD = os.getenv("PGVECTOR_PASSWORD", "postgres")
PGVECTOR_TABLE = os.getenv("PGVECTOR_TABLE", "documents")

# Embedding 模型配置（双模式切换）
EMBEDDING_MODE = os.getenv("EMBEDDING_MODE", "precise")  # "fast" | "precise"
# Embedding 后端开关：local（本地 sentence-transformers/torch）| api（远程 OpenAI 兼容 /embeddings，免加载本地 torch 省 400-900MB 内存）
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
EMBEDDING_API_BASE = os.getenv("EMBEDDING_API_BASE", "").strip()
EMBEDDING_API_KEY = os.getenv("EMBEDDING_API_KEY", "").strip()
_EMBEDDING_MODELS = {
    "fast": "BAAI/bge-small-zh-v1.5",  # 512维, 33M参数, 速度快
    "precise": "BAAI/bge-base-zh-v1.5",  # 768维, 110M参数, 精度高
}
# 如果 .env 显式设置了 EMBEDDING_MODEL，优先使用；否则按模式切换
_env_model = os.getenv("EMBEDDING_MODEL")
if _env_model:
    EMBEDDING_MODEL = _env_model
else:
    EMBEDDING_MODEL = _EMBEDDING_MODELS.get(
        EMBEDDING_MODE, _EMBEDDING_MODELS["precise"]
    )
# Embedding 维度映射表（添加新模型时在此扩展）
# 来源：sentence-transformers / HuggingFace 官方模型卡片公布的输出维度
# （BAAI/bge 系列、all-MiniLM-L6-v2）。
EMBEDDING_DIM_MAP: Dict[str, int] = {
    "BAAI/bge-small-zh-v1.5": 512,
    "BAAI/bge-base-zh-v1.5": 768,
    "BAAI/bge-large-zh-v1.5": 1024,
    "BAAI/bge-m3": 1024,
    "baai/bge-m3": 1024,
    "@cf/baai/bge-m3": 1024,
    "netease-youdao/bce-embedding-base_v1": 768,
    "all-MiniLM-L6-v2": 384,
}


def get_embedding_dim(model_name: Optional[str] = None) -> int:
    """获取 embedding 模型的维度。支持自动检测或查表。"""
    name = model_name or EMBEDDING_MODEL
    if name in EMBEDDING_DIM_MAP:
        return EMBEDDING_DIM_MAP[name]
    # 自动检测：加载模型获取维度
    try:
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(name)
        return m.get_sentence_embedding_dimension()
    except Exception as err:
        raise ValueError(
            f"未知 embedding 模型 '{name}'，维度无法自动检测。"
            f"请在 config.py 的 EMBEDDING_DIM_MAP 中手动添加。"
        ) from err


# 检索配置
ENABLE_HYBRID_SEARCH = os.getenv("ENABLE_HYBRID_SEARCH", "true").lower() == "true"
ENABLE_RERANKER = os.getenv("ENABLE_RERANKER", "false").lower() == "true"

# 显式 A/B 覆盖开关（2026-09-30 新增）：
# 为什么需要它——本文件顶部 `load_dotenv(override=True)` 是**故意**的（防 shell 里空的
# HTTPS_PROXY 顶掉 .env 的代理配置）。但它有个副作用：**进程环境变量压不过 .env**，
# 于是"用环境变量跑对照实验"（如 ENABLE_RERANKER=off 跑一遍）会静默失效——
# 两轮都读 .env 的值，跑出"没有差异"的假结论。
# 解法：另开一个 .env 里**不存在**的键，override=True 不会碰它。
# 不设这个键时，行为与从前完全一致。
_ab_rerank = os.getenv("DEEP_RAG_FORCE_RERANKER", "").strip().lower()
if _ab_rerank in ("on", "off"):
    ENABLE_RERANKER = _ab_rerank == "on"
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")

# 语义缓存配置（v2.9.1新增）
ENABLE_SEMANTIC_CACHE = os.getenv("ENABLE_SEMANTIC_CACHE", "false").lower() == "true"
SEMANTIC_CACHE_THRESHOLD = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.90"))
SEMANTIC_CACHE_TTL = int(os.getenv("SEMANTIC_CACHE_TTL", "3600"))

# Prompt Caching配置（v2.9.2新增，固定前缀在前、动态内容在后）
# Ollama: 通过KV Cache量化减少显存占用
# API: 通过cache_control断点标记实现跨请求缓存
ENABLE_PROMPT_CACHE = os.getenv("ENABLE_PROMPT_CACHE", "true").lower() == "true"
PROMPT_CACHE_SYSTEM_PROMPT_FIXED = True  # System Prompt保持固定（缓存友好）

# KV Cache量化配置（v2.9.2新增）
# KV Cache是Transformer推理的核心优化，缓存前面token的K/V矩阵
# 量化可以减少显存占用，但可能影响长链路推理质量
# 配置项（需在系统环境变量中设置）：
#   OLLAMA_KV_CACHE_TYPE=q8_0    # KV Cache量化（q8_0/q4_0/f16）
#   OLLAMA_FLASH_ATTENTION=1     # 启用Flash Attention加速
#   OLLAMA_KEEP_ALIVE=5m         # 模型加载后保持5分钟
KV_CACHE_TYPE = os.getenv("OLLAMA_KV_CACHE_TYPE", "未配置")
FLASH_ATTENTION = os.getenv("OLLAMA_FLASH_ATTENTION", "未配置")
KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "未配置")

# Agentic RAG配置（快速路由器）
ENABLE_AGENTIC_RAG = os.getenv("ENABLE_AGENTIC_RAG", "false").lower() == "true"
AGENTIC_ROUTER = os.getenv(
    "AGENTIC_ROUTER", "llm"
)  # rule（零延迟）/ llm（智能，需LLM）
ENABLE_WEB_FALLBACK = os.getenv("ENABLE_WEB_FALLBACK", "true").lower() == "true"
ENABLE_GRAPH_SEARCH = os.getenv("ENABLE_GRAPH_SEARCH", "false").lower() == "true"

# Self-RAG 闭环（默认关闭：省 5–7s 延迟；开启后 fact_check 失败可 regenerate）
ENABLE_SELF_RAG_LOOP = os.getenv("ENABLE_SELF_RAG_LOOP", "false").lower() == "true"
SELF_RAG_MAX_REGENERATE = int(os.getenv("SELF_RAG_MAX_REGENERATE", "1"))
# true=使用 LLM 版 analyze/grade/fact_check（失败仍降级 offline）；false=规则 offline（零 Key 可跑）
USE_LLM_PIPELINE_NODES = os.getenv("USE_LLM_PIPELINE_NODES", "false").lower() == "true"

# 能力版本（产品叙事）vs 包版本（pyproject）
CAPABILITY_VERSION = "2.9.x"
PACKAGE_VERSION = "0.2.9"

# 检索模式配置（v2.2新增，v2.4更新）
# enhanced: 增强检索（问题拒识+多路推理+重排序，推荐）
# agentic: Agent动态路由（v2.1，RuleBasedRouter/LLMRouter选择工具）
# hybrid: 混合检索（BM25+向量，v1.0基线）
# agentic_react: ReAct Agent循环（v2.4，LLM自主决策多轮检索）
RETRIEVAL_MODE = os.getenv(
    "RETRIEVAL_MODE", "enhanced"
)  # enhanced / agentic / hybrid / agentic_react


def get_retrieval_mode() -> str:
    """动态读取当前检索模式（兼容字符串与枚举，支持运行时热切换）。"""
    raw = RETRIEVAL_MODE
    val = getattr(raw, "value", raw)
    mode = str(val or "enhanced").strip().lower()
    if mode not in {"enhanced", "hybrid", "agentic", "agentic_react"}:
        return "enhanced"
    return mode


# GPU 加速配置
ENABLE_GPU_SEARCH = os.getenv("ENABLE_GPU_SEARCH", "false").lower() == "true"


def _build_openai_compatible(
    backend: str,
    temp: float,
    model: str,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Any:
    """构建 OpenAI 兼容后端的 LLM 实例（含实例缓存）。"""
    from .llm.rate_limiter import get_cached_llm

    def _factory() -> Any:
        from langchain_openai import ChatOpenAI

        kwargs: Dict[str, Any] = {"model": model, "temperature": temp}
        if api_key is not None:
            kwargs["api_key"] = api_key
        if base_url is not None:
            kwargs["base_url"] = base_url
        # 显式请求超时：避免后端挂起导致整条 failover 链卡死。默认压至 15s（可配）。
        kwargs["request_timeout"] = float(os.getenv("LLM_REQUEST_TIMEOUT", "15"))
        # 关闭 ChatOpenAI/openai SDK 隐藏的默认 2 次内部重试：
        # 否则单个慢/限流模型在 15s 超时后还会原地重试 2 轮（拖成 35-45s），
        # 阻塞 RuntimeFailoverLLM 及时切换到备用快模型。可通过 LLM_MAX_RETRIES 覆盖。
        kwargs["max_retries"] = int(os.getenv("LLM_MAX_RETRIES", "0"))
        max_out = int(os.getenv("LLM_MAX_TOKENS", "512") or "512")
        if max_out > 0:
            kwargs["max_tokens"] = max_out
        # OpenRouter 上部分 reasoning 模型支持 reasoning.enabled=false（如 nemotron），
        # 但强制思考型号（intellect-4 / flint-v1.1 / glm-5.3）传 enabled=false 会报 400，
        # 此时改用低思考强度 reasoning_effort=low。
        if backend == "openrouter":
            forced_think = any(
                k in (model or "").lower()
                for k in ("intellect-4", "flint-", "glm-5.3", "lfm-3")
            )
            if forced_think:
                kwargs["extra_body"] = {"reasoning": {"effort": "low"}}
            else:
                kwargs["extra_body"] = {"reasoning": {"enabled": False}}
        # 智谱 GLM-4.5 及以上默认开思考：关掉思考避免耗光 max_tokens 或空正文。
        elif backend in ("zhipu", "z_ai") and model.startswith(
            ("glm-4.5", "glm-4.6", "glm-4.7")
        ):
            kwargs["extra_body"] = {"thinking": {"type": "disabled"}}
        # AMD Token Factory / 魔搭部分思考模型支持 reasoning_effort=none
        elif backend in ("amd", "modelscope") and any(
            k in (model or "").lower()
            for k in ("qwen4", "qwen3.5", "qwen3.8", "hy4", "deepseek-v4")
        ):
            kwargs["extra_body"] = {"reasoning_effort": "none"}
        return ChatOpenAI(**kwargs)

    return get_cached_llm(backend, model, temp, _factory)


def _build_anthropic(temp: float) -> Any:
    model = LLM_MODEL or "claude-sonnet-4-20250514"
    from .llm.rate_limiter import get_cached_llm

    def _factory() -> Any:
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(model=model, temperature=temp)

    return get_cached_llm("anthropic", model, temp, _factory)


def _build_zhipu(temp: float) -> Any:
    # 保留用户默认 glm-4.5-flash；撞 429/1305/超时后自动按降级链切至 glm-4-flash-250414 / glm-4-flash。
    model = LLM_MODEL or "glm-4.5-flash"
    return _build_openai_compatible(
        "zhipu", temp, model, ZHIPU_API_KEY, "https://open.bigmodel.cn/api/paas/v4"
    )


def _build_ollama(temp: float) -> Any:
    model = LLM_MODEL or "qwen2.5:1.5b"
    from .llm.rate_limiter import get_cached_llm

    def _factory() -> Any:
        from langchain_ollama import ChatOllama

        kwargs = dict(
            model=model,
            temperature=temp,
            base_url="http://localhost:11434",
            num_predict=300,  # v2.8.1: 禁用思考后300 token足够
        )
        # qwen3.5 这类 thinking 模型默认先想十几秒再出字，首字延迟 17s；
        # 关掉思考后热态首字 0.8–1.4s。慢与快差在这里，不在检索。
        try:
            return ChatOllama(**kwargs, reasoning=False)
        except TypeError:
            # 老版本 langchain-ollama 没有 reasoning 参数，退回原行为
            return ChatOllama(**kwargs)

    return get_cached_llm("ollama", model, temp, _factory)


def _build_lmstudio(temp: float) -> Any:
    model = LLM_MODEL or "google/gemma-3-4b"
    # LM Studio 不需要真实 key
    return _build_openai_compatible(
        "lmstudio", temp, model, "lm-studio", "http://localhost:11434/v1"
    )


def _build_siliconcloud(temp: float) -> Any:
    model = LLM_MODEL or "THUDM/GLM-Z1-9B-0414"
    return _build_openai_compatible(
        "siliconcloud",
        temp,
        model,
        SILICONFLOW_API_KEY,
        "https://api.siliconflow.cn/v1",
    )


def _build_groq(temp: float) -> Any:
    # Groq：LPU，~30RPM；默认 8B 更快更稳（2026-07-18 实测）
    # 备选：qwen/qwen3.6-27b, openai/gpt-oss-20b, openai/gpt-oss-120b
    model = LLM_MODEL or "llama-3.1-8b-instant"
    return _build_openai_compatible(
        "groq", temp, model, GROQ_API_KEY, "https://api.groq.com/openai/v1"
    )


def _build_cerebras(temp: float) -> Any:
    # Cerebras：超高吞吐；默认 gpt-oss-120b（v3 评测第1）
    # 备选：gemma-4-31b, zai-glm-4.7
    model = LLM_MODEL or "gpt-oss-120b"
    return _build_openai_compatible(
        "cerebras", temp, model, CEREBRAS_API_KEY, "https://api.cerebras.ai/v1"
    )


def _build_openrouter(temp: float) -> Any:
    # OpenRouter：免费模型聚合，20RPM/50RPD（购 ≥$10 升至 1,000RPD）。
    # 2026-12-20 实测 nemotron-3.5-lightning:free 3/3 稳通（1.25–2.34s）。
    default = "nvidia/nemotron-3.5-lightning:free"
    model = LLM_MODEL or default
    # 裸名（如 glm-4-flash-250414）在 OpenRouter 不存在，回落到默认免费模型。
    if "/" not in model:
        model = default
    return _build_openai_compatible(
        "openrouter", temp, model, OPENROUTER_API_KEY, "https://openrouter.ai/api/v1"
    )


def _build_amd(temp: float) -> Any:
    from .llm.key_pool import get_env_key_pool

    entries = get_env_key_pool("amd")
    key = os.getenv("AMD_API_KEY", "") or (entries[0].api_key if entries else "")
    model = LLM_MODEL or (entries[0].model if entries else "Qwen4-35B-A3B")
    base_url = (
        entries[0].base_url if entries else "https://developer.amd.com.cn/radeon/api/v1"
    )
    return _build_openai_compatible("amd", temp, model, key, base_url)


def _build_modelscope(temp: float) -> Any:
    from .llm.key_pool import get_env_key_pool

    entries = get_env_key_pool("modelscope")
    key = os.getenv("MODELSCOPE_API_KEY", "") or (entries[0].api_key if entries else "")
    model = LLM_MODEL or (
        entries[0].model if entries else "deepseek-ai/DeepSeek-V4.1-Flash-1017"
    )
    base_url = (
        entries[0].base_url if entries else "https://api-inference.modelscope.cn/v1"
    )
    return _build_openai_compatible("modelscope", temp, model, key, base_url)


def _build_pool_chain(
    temp: float, primary_provider: str = "", primary_model: str = ""
) -> list:
    """从 LLM_KEY_POOL 与现有单环境变量组装有序故障转移链（自动跳过冷却槽位）。"""
    from .llm.key_pool import get_env_key_pool, is_slot_available

    chain: list = []
    entries = get_env_key_pool()
    # 先把匹配 primary_provider 的池条目排前面
    if primary_provider:
        entries = sorted(
            entries, key=lambda e: 0 if e.provider == primary_provider else 1
        )

    for e in entries:
        if not is_slot_available(e.slot_id):
            continue
        model_id = (
            primary_model
            if (primary_model and e.provider == primary_provider)
            else e.model
        )
        chain.append(
            (
                f"{e.slot_id}|{model_id}",
                lambda ev=e, mid=model_id: _build_openai_compatible(
                    ev.provider, temp, mid, ev.api_key, ev.base_url
                ),
            )
        )
    return chain


def _build_openai(temp: float) -> Any:
    model = LLM_MODEL or "gpt-4o-mini"
    return _build_openai_compatible("openai", temp, model)


def _build_none(temp: float) -> Any:
    return None


# LLM 后端注册表：后端名 -> 工厂函数（temp -> LLM 实例）
# 新增后端只需在此注册，get_llm 通过查表循环分发，无需新增 if/elif 分支。
def _build_pool_only(temp: float) -> Any:
    chain = _build_pool_chain(temp)
    if not chain:
        return None
    from .llm.failover import RuntimeFailoverLLM

    return RuntimeFailoverLLM(chain)


def _build_auto_smart(temp: float, question_type: str = "", profile: str = "") -> Any:
    """按题型、速度档与实时延迟动态排序的智能自动选模链（零额外 LLM 成本）。"""
    from .llm.auto_selector import rank_candidates
    from .llm.failover import RuntimeFailoverLLM

    ordered = rank_candidates(question_type=question_type, profile=profile)
    if not ordered:
        return None
    chain = [
        (
            c.label,
            lambda cand=c: _build_openai_compatible(
                cand.provider, temp, cand.model, cand.api_key, cand.base_url
            ),
        )
        for c in ordered
    ]
    return RuntimeFailoverLLM(chain)


LLM_REGISTRY: Dict[str, Callable[[float], Any]] = {
    "anthropic": _build_anthropic,
    "zhipu": _build_zhipu,
    "ollama": _build_ollama,
    "lmstudio": _build_lmstudio,
    "siliconcloud": _build_siliconcloud,
    "groq": _build_groq,
    "cerebras": _build_cerebras,
    "openrouter": _build_openrouter,
    "amd": _build_amd,
    "modelscope": _build_modelscope,
    "pool": _build_pool_only,
    "auto_smart": _build_auto_smart,
    "openai": _build_openai,
    "none": _build_none,
}


def _resolve_backend(backend: str) -> str:
    """解析 auto 模式为具体后端名；非 auto 原样返回。"""
    if backend != "auto":
        return backend

    # auto: 2026-12-10 实测 Cerebras 402、Groq 401、SiliconFlow 402，三档已不可用，
    # 优先级改为 Zhipu → OpenRouter。要用被摘除的档位请显式设 LLM_BACKEND。
    if ANTHROPIC_API_KEY:
        return "anthropic"
    if ZHIPU_API_KEY:
        return "zhipu"
    if OPENROUTER_API_KEY:
        return "openrouter"
    try:
        from .llm.key_pool import get_env_key_pool

        pool_entries = get_env_key_pool()
        if pool_entries:
            p0 = pool_entries[0].provider
            if p0 in LLM_REGISTRY:
                return p0
            return "pool"
    except Exception as exc:
        _cfg_log.debug("[LLM] auto 解析 LLM_KEY_POOL 失败: %s", exc)
    if OPENAI_API_KEY:
        return "openai"
    if LLM_MODEL and (
        LLM_MODEL.startswith("google/")
        or LLM_MODEL.startswith("qwen/")
        or LLM_MODEL.startswith("deepseek/")
    ):
        return "lmstudio"
    # 尝试本地 Ollama
    try:
        import urllib.request

        req = urllib.request.Request("http://localhost:11434/api/tags", method="GET")
        # 固定本机 Ollama 探测地址 http://localhost:11434
        with urllib.request.urlopen(req, timeout=1) as resp:  # nosec B310
            return "ollama" if resp.status == 200 else "none"
    except Exception:
        return "none"


def _build_runtime_failover(temp: float, primary_llm: Any) -> Any:
    """为 cerebras 主后端构建「运行时故障转移」门面。

    链：Cerebras（已构建实例）→ Zhipu → OpenRouter 免费模型。
    2026-12-10 实测 SiliconFlow（402 余额不足）与 Groq（401 key 失效）不可用，
    已从链上摘除。仅在 invoke/stream 抛错时切换，切换后保持新后端。
    详见 src/llm/failover.py。
    """
    from .llm.failover import RuntimeFailoverLLM

    chain: list = [("cerebras", lambda: primary_llm)]
    if ZHIPU_API_KEY:
        chain.append(
            (
                "zhipu",
                lambda: _build_openai_compatible(
                    "zhipu",
                    temp,
                    "glm-4-flash",
                    ZHIPU_API_KEY,
                    "https://open.bigmodel.cn/api/paas/v4",
                ),
            )
        )
    if OPENROUTER_API_KEY:
        chain.append(
            (
                "openrouter",
                lambda: _build_openai_compatible(
                    "openrouter",
                    temp,
                    "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                    OPENROUTER_API_KEY,
                    "https://openrouter.ai/api/v1",
                ),
            )
        )
    return RuntimeFailoverLLM(chain)


# ── 运行时模型切换（2026-12-07，前端模型选择器）──────────────────────
# 说明：这是**全局**设置，切一次影响所有请求；单实例演示足够。
# 为什么直接改模块级常量：各后端 builder 在函数体里读的就是 LLM_MODEL 这个名字，
# 改它立即生效；另存一份覆盖值反而要改九个 builder。
_RUNTIME_LLM: Dict[str, str] = {}


def _load_runtime_llm() -> None:
    """进程启动时恢复上次选择，避免重启后悄悄回到 .env 的默认值。"""
    global LLM_BACKEND, LLM_MODEL
    try:
        import json as _json
        from pathlib import Path as _P

        fp = _P(__file__).resolve().parent.parent / "data" / "runtime_llm.json"
        if fp.is_file():
            data = _json.loads(fp.read_text(encoding="utf-8"))
            backend = str(data.get("backend") or "").strip().lower()
            model = str(data.get("model") or "").strip()
            if backend:
                LLM_BACKEND = backend
                _RUNTIME_LLM["backend"] = backend
            if model:
                LLM_MODEL = model
                _RUNTIME_LLM["model"] = model
    except Exception as exc:
        _cfg_log.warning("[LLM] 读取 runtime_llm.json 失败，使用默认配置: %s", exc)


def get_runtime_llm_info() -> Dict[str, str]:
    return {"backend": LLM_BACKEND, "model": LLM_MODEL}


def llm_fallback_chain() -> list:
    """当前后端会依次尝试的模型名，前端用来显示降级链。"""
    if LLM_BACKEND == "auto_smart":
        from .llm.auto_selector import rank_candidates

        return [f"{c.provider}/{c.model}" for c in rank_candidates(record_choice=False)]
    if LLM_BACKEND == "pool":
        from .llm.key_pool import get_env_key_pool, is_slot_available

        return [
            f"{e.provider}/{e.model}"
            for e in get_env_key_pool()
            if is_slot_available(e.slot_id)
        ]
    if LLM_BACKEND != "zhipu":
        base = [LLM_MODEL or LLM_BACKEND]
    else:
        model = LLM_MODEL or "glm-4.5-flash"
        base = [model] + [
            m
            for m in (
                "glm-4.5-flash",
                "glm-4-flash-250414",
                "glm-4-flash",
                "glm-4.7-flash",
            )
            if m != model
        ]
    try:
        from .llm.key_pool import get_env_key_pool, is_slot_available

        seen = set(base)
        for e in get_env_key_pool():
            if not is_slot_available(e.slot_id):
                continue
            label = f"{e.provider}/{e.model}"
            if label not in seen and e.model not in seen:
                base.append(label)
                seen.add(label)
    except Exception as exc:
        _cfg_log.debug("[LLM] 拼接 LLM_KEY_POOL 降级链失败: %s", exc)
    return base


def set_runtime_llm(backend: str, model: str = "") -> tuple:
    """切换后端与模型。返回 (ok, 错误信息)。

    只做注册表校验，不发网络请求：凭据问题留给第一次真实查询暴露，
    前端能看到 401/402 的具体原因。
    """
    global LLM_BACKEND, LLM_MODEL
    b = (backend or "").strip().lower()
    if b not in LLM_REGISTRY and b != "auto":
        return False, f"未知后端：{backend}"
    LLM_BACKEND = b
    _RUNTIME_LLM["backend"] = b
    if model and model.strip():
        LLM_MODEL = model.strip()
        _RUNTIME_LLM["model"] = LLM_MODEL
    else:
        # 切后端时没给模型：必须清掉上一个后端的模型名，否则会把
        # qwen3.5:2b 这种名字带给 zhipu，直接 404（已实测踩过）。
        LLM_MODEL = ""
        _RUNTIME_LLM.pop("model", None)
    try:
        from .llm.auto_selector import clear_last_choice

        clear_last_choice()
    except Exception as exc:
        _cfg_log.debug("[LLM] 清理上次出字槽位失败: %s", exc)
    return True, ""


_load_runtime_llm()


def get_llm(
    temperature: float | None = None,
    question_type: str = "",
    profile: str = "",
) -> Optional[Any]:
    """
    统一LLM工厂 — 支持多后端切换（注册表分发，v2.7：实例缓存 + 限流重试）

    auto 优先级：anthropic → zhipu → openrouter → openai；随后按模型名前缀
    判断 lmstudio，再探测本地 ollama，最后回落 none（规则）。
    auto_smart：按 question_type + profile + Key 池健康/实测 TTFT 动态排链。

    保留原函数名与调用签名，行为与原 if/elif 工厂一致：
    - LLM 实例缓存：相同参数不重复创建
    - 限流器：控制请求频率避免 429
    - 重试装饰器：429 时自动退避重试
    - 显式选择 cerebras 时，运行时故障转移链为 Cerebras → Zhipu → OpenRouter。
    - zhipu 运行时轮换智谱四款模型，后接 LLM_KEY_POOL 跨平台备用槽位。
    """
    temp = temperature if temperature is not None else LLM_TEMPERATURE

    backend = _resolve_backend(LLM_BACKEND.lower())
    if backend == "auto_smart":
        return _build_auto_smart(temp, question_type=question_type, profile=profile)

    builder = LLM_REGISTRY.get(backend)
    if builder is None:
        raise ValueError(
            f"Unknown LLM_BACKEND: {backend}. "
            f"Use: {', '.join(sorted(LLM_REGISTRY))}"
        )
    llm = builder(temp)

    # Cerebras 主后端：包装为运行时故障转移（Cerebras 优先 + 自动降级）
    if backend == "cerebras" and llm is not None:
        return _build_runtime_failover(temp, llm)
    # 智谱免费档：保留默认 glm-4.5-flash，并保留全部型号；撞 429/1305/超时自动切至快的 4-flash-250414。
    if backend == "zhipu" and llm is not None:
        from .llm.failover import RuntimeFailoverLLM

        model = LLM_MODEL or "glm-4.5-flash"
        preference = [model] + [
            m
            for m in (
                "glm-4.5-flash",
                "glm-4-flash-250414",
                "glm-4-flash",
                "glm-4.7-flash",
            )
            if m != model
        ]
        chain: list = [(f"zhipu:{model}", lambda: llm)]
        for fallback in preference[1:]:
            if not ZHIPU_API_KEY:
                continue
            chain.append(
                (
                    f"zhipu:{fallback}",
                    lambda m=fallback: _build_openai_compatible(
                        "zhipu",
                        temp,
                        m,
                        ZHIPU_API_KEY,
                        "https://open.bigmodel.cn/api/paas/v4",
                    ),
                )
            )
        # 追加 LLM_KEY_POOL 里的健康跨平台备用槽位（429/1305/401/402 自动切走）
        for slot_label, factory in _build_pool_chain(temp, primary_provider=""):
            if not slot_label.startswith("zhipu:"):
                chain.append((slot_label, factory))
        return RuntimeFailoverLLM(chain)
    # 其余显式后端若有 LLM_KEY_POOL，也挂上池内备用槽位作为容错兜底
    if backend not in ("none", "pool") and llm is not None:
        pool_tail = _build_pool_chain(temp, primary_provider=backend)
        if pool_tail:
            from .llm.failover import RuntimeFailoverLLM

            return RuntimeFailoverLLM(
                [(f"{backend}:{LLM_MODEL or backend}", lambda: llm)] + pool_tail
            )
    return llm


def get_llm_with_fallback(temperature: float | None = None):
    """多LLM降级（2026-07-18 免费模型实测，v2.9.x 升级为运行时故障转移）

    链：主后端 → Zhipu glm-4-flash → OpenRouter 免费模型 → Ollama → 规则。
    2026-12-10 摘除 Cerebras / Groq / SiliconFlow：实测 402 / 401 / 402。

    用于 Agent / 评测联网回退，避免单家 429 全挂。
    主后端为 cerebras 时，get_llm() 已返回运行时降级门面，直接复用；
    否则静态构建主后端，失败走固定降级链（构建期，仅处理缺 Key 场景）。
    """
    temp = temperature if temperature is not None else LLM_TEMPERATURE

    try:
        llm = get_llm(temp)
        if llm is not None:
            return llm
    except Exception as e:
        _cfg_log.warning("[LLM] 主后端不可用: %s，转入降级链", e)

    primary = _resolve_backend(LLM_BACKEND.lower())

    try:
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        _cfg_log.warning("[LLM] 缺少 langchain_openai，跳过 OpenAI 兼容降级链: %s", exc)
        ChatOpenAI = None

    # 有序候选：(name, enabled, factory)
    # 2026-12-10 实测 Cerebras 402、SiliconFlow 402、Groq 401，三条路径已失效，摘除。
    chain = []
    if ChatOpenAI is not None and ZHIPU_API_KEY and primary != "zhipu":
        _fb_timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "15"))
        _fb_retries = int(os.getenv("LLM_MAX_RETRIES", "0"))
        chain.append(
            (
                "zhipu",
                lambda: ChatOpenAI(
                    model="glm-4-flash",
                    temperature=temp,
                    api_key=ZHIPU_API_KEY,
                    base_url="https://open.bigmodel.cn/api/paas/v4",
                    request_timeout=_fb_timeout,
                    max_retries=_fb_retries,
                ),
            )
        )
    if ChatOpenAI is not None and OPENROUTER_API_KEY and primary != "openrouter":
        _fb_timeout = float(os.getenv("LLM_REQUEST_TIMEOUT", "15"))
        _fb_retries = int(os.getenv("LLM_MAX_RETRIES", "0"))
        chain.append(
            (
                "openrouter",
                lambda: ChatOpenAI(
                    model="nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
                    temperature=temp,
                    api_key=OPENROUTER_API_KEY,
                    base_url="https://openrouter.ai/api/v1",
                    request_timeout=_fb_timeout,
                    max_retries=_fb_retries,
                ),
            )
        )

    for name, factory in chain:
        try:
            llm = factory()
            _cfg_log.info("[LLM] 已降级到 %s", name)
            return llm
        except Exception as e:
            _cfg_log.warning("[LLM] 降级后端 %s 也失败: %s", name, e)

    try:
        from langchain_ollama import ChatOllama

        return ChatOllama(model="qwen2.5:7b", temperature=temp)
    except Exception as exc:
        _cfg_log.debug("[LLM] 兜底本地 Ollama 不可用: %s", exc)

    _cfg_log.error("[LLM] 全部后端不可用，回落规则模式")
    return None


# ============================================================================
# 检索 / 索引 / 生成 可调参数
# ----------------------------------------------------------------------------
# 所有默认值均支持环境变量覆盖；解析失败时回落默认值并记录告警，
# 确保模块导入阶段不会因配置格式异常而中断。
# ============================================================================
# 注：`_logging` 与 `_cfg_log` 已在本文件顶部定义（LLM 降级链路的日志也用它），
# 此处不再重复定义。


def _env_int(name: str, default: int) -> int:
    """读取整型环境变量；缺失或非法时回落 default 并告警。"""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except (TypeError, ValueError):
        _cfg_log.warning(
            "环境变量 %s=%r 不是合法整数，回落默认值 %s", name, raw, default
        )
        return default


def _env_float(name: str, default: float) -> float:
    """读取浮点型环境变量；缺失或非法时回落 default 并告警。"""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw.strip())
    except (TypeError, ValueError):
        _cfg_log.warning(
            "环境变量 %s=%r 不是合法浮点数，回落默认值 %s", name, raw, default
        )
        return default


def _env_bool(name: str, default: bool = False) -> bool:
    """读取布尔型环境变量；仅 true/1/yes/on（忽略大小写）视为真。"""
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    return raw.strip().lower() in ("true", "1", "yes", "on")


# --- 混合检索 / RRF 融合 ---
# 2026-12-27 本仓 multidisc_kb（474,394 点）离线消融实测：
# k=10 且等权 0.5/0.5 在 multidim(N=193) 与 golden_60(N=60) 上均优于旧默认 k=60 / 0.4:0.6。
RRF_K = _env_int("RRF_K", 10)
HYBRID_BM25_WEIGHT = _env_float("HYBRID_BM25_WEIGHT", 0.5)
HYBRID_VECTOR_WEIGHT = _env_float("HYBRID_VECTOR_WEIGHT", 0.5)

# --- 检索召回数量 ---
# 原硬编码 src/pipeline/build.py:215/224 `hybrid.search(query, top_k=15)`
RETRIEVE_TOP_K = _env_int("RETRIEVE_TOP_K", 15)
# 原硬编码 src/pipeline/build.py:216 `hybrid.search(hyde, top_k=10)`（HyDE 假设答案检索）
HYDE_TOP_K = _env_int("HYDE_TOP_K", 10)
# 送入 reranker 的候选数：API 重排模式默认 32 吃足召回池（实测 Hit@8->50 +16pp），
# 本地 CPU 模式保留 8 防拖慢延迟；显式设置 RERANK_INPUT_K 环境变量始终优先。
RERANK_INPUT_K = _env_int(
    "RERANK_INPUT_K",
    32 if os.getenv("SILICONFLOW_API_KEY", "").strip() else 8,
)
# 原硬编码 src/pipeline/build.py:251 `top_k=5`（精排后保留数）
RERANK_TOP_K = _env_int("RERANK_TOP_K", 5)

# --- 分块与索引构建 ---
# 原硬编码 src/retrieval/qdrant_indexer.py:38 `CHUNK_SIZE = 500`
CHUNK_SIZE = _env_int("CHUNK_SIZE", 500)
# 原硬编码 src/retrieval/qdrant_indexer.py:39 `CHUNK_OVERLAP = 50`
CHUNK_OVERLAP = _env_int("CHUNK_OVERLAP", 50)
# 原硬编码 src/retrieval/qdrant_indexer.py:42 DEFAULT_BATCH_SIZE / qdrant_retriever.py:76 batch_size=100
INDEX_BATCH_SIZE = _env_int("INDEX_BATCH_SIZE", 100)
# 索引构建并发线程数（原索引器默认 4）
INDEX_MAX_WORKERS = _env_int("INDEX_MAX_WORKERS", 4)
# 是否在增量索引时清理源文件已删除的向量（默认关闭，避免误删 7.3GB 老库）
INDEX_PRUNE_DELETED = _env_bool("INDEX_PRUNE_DELETED", False)
# 是否允许写入 proj_* 生产集合（默认关闭，防止误写主库）
ALLOW_WRITE_PROJ = _env_bool("ALLOW_WRITE_PROJ", False)

# --- 答案生成上下文 ---
# 原硬编码 src/agents/generator.py:218 `[:2]`（非会话类文档送入 prompt 的篇数）
GEN_CONTEXT_DOC_K = _env_int("GEN_CONTEXT_DOC_K", 2)
# 原硬编码 src/agents/generator.py:224 `compressor.compress(..., max_tokens=400)`
GEN_CONTEXT_MAX_TOKENS = _env_int("GEN_CONTEXT_MAX_TOKENS", 400)
# 引用识别方式：marker（只认 [n] 标记）| filename（只认文件名匹配）| hybrid（两者结合，默认）
CITATION_MODE = os.getenv("CITATION_MODE", "hybrid")

# --- Self-RAG 事实校验阈值 ---
# 幻觉分低于该阈值判定为「不可信」，触发 regenerate（原 fact_check 硬编码 0.5）
SELF_RAG_MIN_HALLUCINATION = _env_float("SELF_RAG_MIN_HALLUCINATION", 0.5)
# 注：SELF_RAG_MAX_REGENERATE 已在本文件上方（Self-RAG 闭环块）定义，此处不重复。
