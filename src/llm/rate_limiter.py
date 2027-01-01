"""LLM限流器 + 自动重试 + 全局串行化 — 解决429速率限制问题

v2.8优化：
1. 全局串行锁：保证同一时刻只有一个LLM请求在执行（彻底消除429）
2. 指数退避重试：429时自动等待重试，不崩溃
3. LLM实例缓存：避免每次调用都创建新实例（线程安全）
4. 请求队列：多线程调用LLM时自动排队，一次只执行一个

设计原则：
- 用户要求"要么合并，要么排队" → 这里用排队（全局锁）
- doc_grader 用合并（5篇文档合为1次LLM调用）
- 其他LLM调用（generator等）用排队（全局锁保证串行）

v3.0改进（缓存与限流统一抽象）：
- 所有共享可变状态（串行锁持有者/计数、实例缓存字典）均用 threading.Lock 保护
- 日志统一使用标准库 logging.getLogger(__name__)
- 补充类型注解
"""

import logging
import threading
import time
from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# === 全局/按提供商串行锁与并发上限（防单提供商 429 与跨请求长尾阻塞）===
import os as _os

_LLM_LOCK_WAIT_TIMEOUT = float(_os.getenv("LLM_LOCK_WAIT_TIMEOUT", "20.0") or "20.0")
_llm_lock = threading.Lock()  # 兼容旧测试与单线程串行语义
_llm_tls = threading.local()  # 线程本地重入标记（避免跨线程共享 _llm_lock_holder 竞态）
_stats_lock = (
    threading.Lock()
)  # 保护锁统计信息（_llm_lock_holder / _lock_acquire_count）
_llm_lock_holder: Optional[int] = None  # 当前持有锁的线程标识（调试用）
_lock_acquire_count: int = 0  # 统计排队次数


@contextmanager
def llm_serial(timeout: Optional[float] = None):
    """LLM 串行上下文管理器（带线程本地重入判断与排队超时）。

    默认使用带超时的锁获取（``LLM_LOCK_WAIT_TIMEOUT``，默认 20s），防止某个上游槽位
    慢超时后导致所有并发请求无期限队头阻塞。
    """
    global _llm_lock_holder, _lock_acquire_count
    thread_id = threading.current_thread().ident
    depth = getattr(_llm_tls, "depth", 0)
    if depth > 0:
        _llm_tls.depth = depth + 1
        try:
            yield
        finally:
            _llm_tls.depth = depth
        return

    wait_s = _LLM_LOCK_WAIT_TIMEOUT if timeout is None else float(timeout)
    logger.debug(f"[LLM Lock] 线程 {thread_id} 等待锁 (timeout={wait_s:.1f}s)...")
    acquired = _llm_lock.acquire(timeout=wait_s) if wait_s > 0 else _llm_lock.acquire()
    if not acquired:
        raise TimeoutError(f"等待 LLM 执行槽位超时（>{wait_s:.1f}s）")
    _llm_tls.depth = 1
    with _stats_lock:
        _lock_acquire_count += 1
        _llm_lock_holder = thread_id
    logger.debug(
        f"[LLM Lock] 线程 {thread_id} 获得锁 (排队序号: {_lock_acquire_count})"
    )
    try:
        yield
    finally:
        _llm_tls.depth = 0
        with _stats_lock:
            _llm_lock_holder = None
        _llm_lock.release()
        logger.debug(f"[LLM Lock] 线程 {thread_id} 释放锁")


def get_lock_stats() -> dict:
    """获取锁统计信息（线程安全）"""
    with _stats_lock:
        holder = _llm_lock_holder
        count = _lock_acquire_count
    return {
        "current_holder": holder,
        "total_acquisitions": count,
        "is_locked": _llm_lock.locked(),
    }


# === 指数退避重试（v2.8：集成全局串行锁）===


def retry_with_backoff(
    max_retries: int = 3, base_delay: float = 1.0
) -> Callable[..., Any]:
    """装饰器：LLM调用自动排队 + 429退避重试

    v2.8改进：
    - 自动获取全局串行锁（排队）
    - 429时指数退避重试
    - 一次只有一个LLM请求执行

    Args:
        max_retries: 最大重试次数
        base_delay: 基础延迟（秒），实际延迟 = base_delay * 2^attempt
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_error: Optional[BaseException] = None
            for attempt in range(max_retries + 1):
                try:
                    # v2.8: 全局串行 — 一次只执行一个LLM请求
                    with llm_serial():
                        return func(*args, **kwargs)
                except Exception as e:
                    last_error = e
                    err_str = str(e).lower()

                    # 判断是否为速率限制错误
                    is_rate_limit = (
                        "429" in err_str
                        or "rate limit" in err_str
                        or "速率限制" in err_str
                        or "请求频率" in err_str
                    )
                    # 瞬时故障（超时/连接断/5xx）同样值得退避重试，
                    # 否则一次网络抖动会把上层判据直接打掉（doc_grader 依赖这里的三次重试）。
                    is_transient = isinstance(
                        e, (TimeoutError, ConnectionError)
                    ) or any(
                        k in err_str
                        for k in (
                            "timeout",
                            "timed out",
                            "connection error",
                            "connection reset",
                            "temporarily unavailable",
                            "502",
                            "503",
                            "504",
                        )
                    )
                    if not (is_rate_limit or is_transient) or attempt == max_retries:
                        raise

                    delay = base_delay * (2**attempt) + 0.5
                    logger.warning(
                        f"LLM transient/rate-limit error, retry {attempt + 1}/{max_retries} "
                        f"after {delay:.1f}s delay... ({str(e)[:80]})"
                    )
                    time.sleep(delay)

            if last_error is not None:
                raise last_error
            return None  # 理论上不可达，仅用于类型完整性

        return wrapper

    return decorator


# === LLM实例缓存（线程安全）===

_llm_instances: dict = {}
_llm_instance_lock = threading.Lock()  # 注意：与全局串行锁 _llm_lock 分离，避免互相阻塞


def get_cached_llm(
    backend: str, model: str, temperature: float, factory_fn: Callable[[], Any]
) -> Any:
    """缓存LLM实例，避免每次调用都创建新实例（线程安全，双检锁避免重复创建）

    Args:
        backend: LLM后端名称
        model: 模型名称
        temperature: 温度参数
        factory_fn: 创建LLM实例的函数
    """
    cache_key = f"{backend}:{model}:{temperature}"

    # 第一次检查（只读，不加锁创建）
    with _llm_instance_lock:
        if cache_key in _llm_instances:
            logger.debug(f"LLM instance cache HIT: {cache_key}")
            return _llm_instances[cache_key]

    # 未命中：在锁外创建实例，避免持锁执行耗时构建
    llm = factory_fn()

    # 第二次检查后写入（双检锁，避免并发重复创建）
    with _llm_instance_lock:
        if cache_key not in _llm_instances:
            _llm_instances[cache_key] = llm
            logger.info(f"LLM instance cache MISS: {cache_key}, created new instance")
        else:
            # 已有其他线程先行创建，复用之
            llm = _llm_instances[cache_key]
    return llm


def reset_llm_cache():
    """清除LLM实例缓存（配置变更时调用）"""
    with _llm_instance_lock:
        _llm_instances.clear()
        logger.info("LLM instance cache cleared")
