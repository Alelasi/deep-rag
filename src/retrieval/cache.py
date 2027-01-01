"""检索缓存层 — BM25索引缓存 + 文档列表缓存 + LLM响应缓存

v2.7优化：解决每次查询重建BM25索引导致~10秒浪费的问题
v2.8优化：BM25索引持久化到磁盘，避免重启后重建

v3.0改进（缓存与限流统一抽象）：
- 提炼统一的 TTL 语义与可插拔后端抽象（CacheBackend / MemoryBackend / TTLCache）
- 所有共享可变状态（OrderedDict、TTLCache 内部字典）均用 Lock 保护
- 三个缓存入口共用同一套 TTLCache 抽象，避免各写一套过期/淘汰逻辑
- 日志统一使用标准库 logging.getLogger(__name__)
- 补充类型注解
"""

import abc
import gzip
import hashlib
import logging
import os
import pickle
import threading
import time

try:
    import zstandard as _zstd
except ImportError:  # pragma: no cover - 可选无损压缩依赖
    _zstd = None
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

# === 磁盘缓存路径 ===
CACHE_DIR = Path(__file__).parent.parent.parent / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 统一缓存抽象：TTL 语义 + 可插拔后端
# ============================================================


class CacheBackend(abc.ABC):
    """缓存后端抽象接口（可插拔）。默认实现见 MemoryBackend。

    预留 Redis 等后端钩子：继承本类并实现以下方法即可接入。
    """

    @abc.abstractmethod
    def get(self, key: str) -> Any:
        """按 key 取值，未命中返回 None"""

    @abc.abstractmethod
    def set(self, key: str, value: Any) -> None:
        """写入 key-value"""

    @abc.abstractmethod
    def delete(self, key: str) -> None:
        """删除 key"""

    @abc.abstractmethod
    def contains(self, key: str) -> bool:
        """判断 key 是否存在"""

    @abc.abstractmethod
    def clear(self) -> None:
        """清空全部条目"""

    @abc.abstractmethod
    def items(self) -> List[Tuple[str, Any]]:
        """返回全部 (key, value) 快照（用于枚举）"""

    def __contains__(self, key: str) -> bool:
        """支持 `key in backend` 语法（委托给 contains）。"""
        return self.contains(key)


class MemoryBackend(CacheBackend):
    """内存后端（默认实现），基于 dict，自带锁保护，线程安全。"""

    def __init__(self) -> None:
        self._store: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def get(self, key: str) -> Any:
        with self._lock:
            return self._store.get(key)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._store[key] = value

    def delete(self, key: str) -> None:
        with self._lock:
            self._store.pop(key, None)

    def contains(self, key: str) -> bool:
        with self._lock:
            return key in self._store

    def clear(self) -> None:
        with self._lock:
            self._store.clear()

    def items(self) -> List[Tuple[str, Any]]:
        with self._lock:
            return list(self._store.items())

    def __len__(self) -> int:
        with self._lock:
            return len(self._store)


@dataclass
class _Stored:
    """TTLCache 内部存储单元"""

    value: Any
    timestamp: float


class TTLCache:
    """带 TTL 语义的缓存（线程安全）。

    统一职责：
    - TTL 过期：get/items 时自动剔除过期条目
    - 可选 LRU 淘汰：超过 max_size 时淘汰最久未访问的条目
    - 可插拔后端：默认 MemoryBackend，支持传入自定义 CacheBackend 实现

    Args:
        ttl: 过期秒数（0 或负数表示永不过期）
        max_size: 最大条目数（<=0 表示不限制）
        backend: 缓存后端，默认 MemoryBackend
        lru: 是否启用 LRU 淘汰
    """

    def __init__(
        self,
        ttl: int = 3600,
        max_size: int = 128,
        backend: Optional[CacheBackend] = None,
        lru: bool = True,
    ) -> None:
        self._ttl = ttl
        self._max_size = max_size
        self._backend = backend if backend is not None else MemoryBackend()
        self._lru = lru
        self._lock = threading.Lock()
        self._access: "OrderedDict[str, None]" = OrderedDict()  # LRU 访问顺序

    def _is_expired(self, timestamp: float) -> bool:
        if self._ttl is None or self._ttl <= 0:
            return False
        return (time.time() - timestamp) > self._ttl

    def _touch(self, key: str) -> None:
        if not self._lru:
            return
        self._access.pop(key, None)
        self._access[key] = None

    def get(self, key: str) -> Optional[Any]:
        """取值，过期或缺失返回 None（自动剔除过期条目）"""
        with self._lock:
            item = self._backend.get(key)
            if item is None:
                return None
            if self._is_expired(item.timestamp):
                self._backend.delete(key)
                self._access.pop(key, None)
                return None
            self._touch(key)
            return item.value

    def set(self, key: str, value: Any) -> None:
        """写入值（带当前时间戳）；超容量时按 LRU 淘汰"""
        with self._lock:
            self._touch(key)
            if (
                self._max_size > 0
                and key not in self._backend
                and len(self._backend) >= self._max_size
            ):
                self._evict()
            self._backend.set(key, _Stored(value=value, timestamp=time.time()))

    def delete(self, key: str) -> None:
        with self._lock:
            self._backend.delete(key)
            self._access.pop(key, None)

    def contains(self, key: str) -> bool:
        with self._lock:
            item = self._backend.get(key)
            if item is None:
                return False
            if self._is_expired(item.timestamp):
                self._backend.delete(key)
                self._access.pop(key, None)
                return False
            return True

    def clear(self) -> None:
        with self._lock:
            self._backend.clear()
            self._access.clear()

    def items(self) -> List[Tuple[str, Any]]:
        """返回未过期条目的 (key, value) 快照"""
        with self._lock:
            out: List[Tuple[str, Any]] = []
            expired: List[str] = []
            for k, item in self._backend.items():
                if self._is_expired(item.timestamp):
                    expired.append(k)
                    continue
                out.append((k, item.value))
            for k in expired:
                self._backend.delete(k)
                self._access.pop(k, None)
            return out

    def __len__(self) -> int:
        return len(self.items())

    def _evict(self) -> None:
        """淘汰最久未访问的条目（LRU）"""
        if not self._lru or not self._access:
            # 退化策略：直接清空后端（极端情况保护）
            self._backend.clear()
            self._access.clear()
            return
        oldest, _ = self._access.popitem(last=False)
        self._backend.delete(oldest)
        logger.debug(f"TTLCache LRU evicted: {oldest}")


# === LRU缓存（最大容量限制）===
_MAX_CACHE_SIZE = 128
_doc_cache: "OrderedDict[str, Tuple[Any, float]]" = (
    OrderedDict()
)  # collection_name -> (docs, timestamp)
_bm25_cache: "OrderedDict[str, Tuple[Any, float]]" = (
    OrderedDict()
)  # collection_name -> (bm25_instance, timestamp)
_cache_lock = threading.Lock()  # 保护上述两个 OrderedDict 的共享可变状态
_fts5_cache: dict = {}  # collection_name -> FTS5BM25Retriever（磁盘索引，常驻 <50MB）
_fts5_lock = threading.Lock()
_DOC_CACHE_INMEM = os.getenv("DEEP_RAG_DOC_CACHE_INMEM", "0").strip().lower() not in (
    "0",
    "false",
    "off",
)
_FTS5_ENABLED = os.getenv("DEEP_RAG_FTS5_BM25", "1").strip().lower() not in (
    "0",
    "false",
    "off",
)
_ALLOW_LEGACY_BM25 = os.getenv("DEEP_RAG_ALLOW_LEGACY_BM25", "0").strip().lower() in (
    "1",
    "true",
    "on",
)

_CACHE_TTL = 3600  # 1小时过期（内存缓存）
_DISK_TTL_MULTIPLIER = (
    24 * 30
)  # 磁盘缓存默认 30 天有效（避免大集合每日重建 900MB+ BM25）
_DISK_CACHE_TTL = int(
    os.getenv("DEEP_RAG_DISK_CACHE_TTL", str(_CACHE_TTL * _DISK_TTL_MULTIPLIER))
)


def _touch(cache: "OrderedDict[str, Tuple[Any, float]]", key: str) -> None:
    """LRU: 移到末尾（最近使用）"""
    if key in cache:
        cache.move_to_end(key)


def _evict(cache: "OrderedDict[str, Tuple[Any, float]]") -> None:
    """LRU: 超容量时淘汰最久未使用的"""
    while len(cache) > _MAX_CACHE_SIZE:
        k, _ = cache.popitem(last=False)
        logger.debug(f"Cache evicted: {k}")


# === 文档列表缓存（内存 + 磁盘持久化）===


def _doc_cache_path(collection_name: str) -> Path:
    """文档缓存基础路径（优先匹配 .pkl.zst / .pkl.gz / .pkl）"""
    return CACHE_DIR / f"docs_{collection_name}.pkl"


def _candidate_cache_paths(base_path: Path) -> List[Path]:
    """按优先级返回可能存在的磁盘缓存文件路径。"""
    return [
        base_path.with_suffix(".pkl.zst"),
        base_path.with_suffix(".pkl.gz"),
        base_path,
    ]


def _load_disk_pickle(base_path: Path) -> Optional[Any]:
    """透明读取磁盘缓存（依次尝试 zstd -> gzip -> 原生 pickle）。"""
    for cand in _candidate_cache_paths(base_path):
        if not cand.exists():
            continue
        if cand.name.endswith(".pkl.zst"):
            if _zstd is None:
                continue
            with open(cand, "rb") as f:
                with _zstd.ZstdDecompressor().stream_reader(f) as reader:
                    # 仅反序列化本进程落盘的受信任本地缓存
                    return pickle.load(reader)  # nosec B301
        if cand.name.endswith(".pkl.gz"):
            with gzip.open(cand, "rb") as f:
                return pickle.load(f)  # nosec B301
        with open(cand, "rb") as f:
            return pickle.load(f)  # nosec B301
    return None


def _dump_disk_pickle(base_path: Path, payload: Any) -> Path:
    """无损压缩写入磁盘缓存（优先 zstd，其次 gzip，兜底原生 pickle）。"""
    if _zstd is not None:
        target = base_path.with_suffix(".pkl.zst")
        tmp = target.with_suffix(".zst.tmp")
        cctx = _zstd.ZstdCompressor(level=6, threads=2)
        with open(tmp, "wb") as f:
            with cctx.stream_writer(f) as writer:
                pickle.dump(payload, writer, protocol=pickle.HIGHEST_PROTOCOL)
        tmp.replace(target)
        return target
    target = base_path.with_suffix(".pkl.gz")
    tmp = target.with_suffix(".gz.tmp")
    with gzip.open(tmp, "wb", compresslevel=5) as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(target)
    return target


def get_cached_documents(collection_name: str, fetcher_fn: Callable[[], Any]) -> list:
    """获取collection的所有文档（带缓存 + 磁盘持久化）

    首次调用会通过fetcher_fn获取，后续直接返回缓存。
    重启后从磁盘加载，避免重新读取（节省~5秒）。

    Args:
        collection_name: 集合名称
        fetcher_fn: 从数据源获取文档列表的回调
    """
    now = time.time()

    # 1. 检查内存缓存（默认关闭：全量文档缓存会把 200MB 压缩文件展开成 ~1GB Python 对象）
    if _DOC_CACHE_INMEM:
        with _cache_lock:
            if collection_name in _doc_cache:
                docs, ts = _doc_cache[collection_name]
                if now - ts < _CACHE_TTL:
                    _touch(_doc_cache, collection_name)
                    logger.debug(
                        f"Doc cache HIT (memory): {collection_name} ({len(docs)} docs)"
                    )
                    return docs
                else:
                    del _doc_cache[collection_name]
                    logger.debug(f"Doc cache EXPIRED (memory): {collection_name}")

    # 2. 检查磁盘缓存
    cache_path = _doc_cache_path(collection_name)
    if _DOC_CACHE_INMEM and any(p.exists() for p in _candidate_cache_paths(cache_path)):
        try:
            doc_data = _load_disk_pickle(cache_path)
            if isinstance(doc_data, dict):
                docs = doc_data["docs"]
                ts = doc_data["timestamp"]
                if now - ts < _DISK_CACHE_TTL:  # 磁盘缓存长效保留，由建库主动失效
                    with _cache_lock:
                        # 内存 TTL 从“这次读出来”算起。沿磁盘里的旧 ts 会让内存缓存
                        # 下一次调用就判过期，反复反序列化同一份磁盘文件
                        _doc_cache[collection_name] = (docs, now)
                    logger.info(
                        f"Doc cache HIT (disk): {collection_name} ({len(docs)} docs)"
                    )
                    return docs
                else:
                    logger.debug(f"Doc cache EXPIRED (disk): {collection_name}")
        except Exception as e:
            logger.warning(f"Doc disk cache load failed: {e}")

    # 3. 从数据源获取
    logger.info(f"Doc cache MISS: {collection_name}, fetching...")
    docs = fetcher_fn()
    if _DOC_CACHE_INMEM:
        with _cache_lock:
            _doc_cache[collection_name] = (docs, now)
            _evict(_doc_cache)

        # 4. 持久化到磁盘
        try:
            saved_path = _dump_disk_pickle(cache_path, {"docs": docs, "timestamp": now})
            logger.info(f"Doc cache saved to disk: {saved_path}")
        except Exception as e:
            logger.warning(f"Doc disk cache save failed: {e}")

    logger.info(f"Doc cache LOADED: {collection_name} ({len(docs)} docs)")
    return docs


# === BM25索引缓存（内存 + 磁盘持久化）===


def _bm25_cache_path(collection_name: str) -> Path:
    """BM25 缓存文件路径"""
    return CACHE_DIR / f"bm25_{collection_name}.pkl"


def fts5_path(collection_name: str) -> Path:
    """磁盘型 FTS5 BM25 索引路径（服务器/本机共用同一内存上限）。"""
    return CACHE_DIR / f"fts5_{collection_name}.sqlite3"


def get_cached_bm25(collection_name: str, builder_fn: Callable[[], Any]) -> Any:
    """获取BM25检索器（优先磁盘型 FTS5，常驻内存 <50MB）。

    FTS5 索引不存在时：
      - 默认不反序列化 364MB 的 BM25Okapi pickle，避免 3–4GB 内存膨胀；
      - 如需一次性把旧 pickle 转成 FTS5，可设 DEEP_RAG_ALLOW_LEGACY_BM25=1
        或运行 `python scripts/build_fts5.py`（推荐，从 Qdrant 流式建库）。
    """
    now = time.time()

    if _FTS5_ENABLED:
        with _fts5_lock:
            cached = _fts5_cache.get(collection_name)
            if cached is not None:
                return cached
            p = fts5_path(collection_name)
            if p.is_file():
                from src.retrieval.fts5_bm25 import FTS5BM25Retriever

                cached = FTS5BM25Retriever(p)
                _fts5_cache[collection_name] = cached
                with _cache_lock:
                    _bm25_cache[collection_name] = (cached, now)
                logger.info(
                    "BM25 FTS5 HIT (disk): %s (%d docs)",
                    collection_name,
                    cached.count(),
                )
                return cached
        if not _ALLOW_LEGACY_BM25:
            logger.warning(
                "BM25 FTS5 索引不存在且已禁用旧 pickle：%s。"
                "请运行 python scripts/build_fts5.py 流式建库（当前该路退化为纯向量）。",
                fts5_path(collection_name),
            )
            return None

    # 1. 检查内存缓存
    with _cache_lock:
        if collection_name in _bm25_cache:
            bm25, ts = _bm25_cache[collection_name]
            if now - ts < _CACHE_TTL:
                _touch(_bm25_cache, collection_name)
                logger.debug(f"BM25 cache HIT (memory): {collection_name}")
                return bm25
            else:
                del _bm25_cache[collection_name]
                logger.debug(f"BM25 cache EXPIRED (memory): {collection_name}")

    # 2. 检查磁盘缓存
    cache_path = _bm25_cache_path(collection_name)
    if any(p.exists() for p in _candidate_cache_paths(cache_path)):
        try:
            bm25_data = _load_disk_pickle(cache_path)
            if isinstance(bm25_data, dict):
                bm25 = bm25_data["bm25"]
                ts = bm25_data["timestamp"]
                if now - ts < _DISK_CACHE_TTL:  # 磁盘缓存长效保留，由建库主动失效
                    with _cache_lock:
                        # 同上：内存 TTL 刷新成 now，否则命中磁盘后立刻又被判过期
                        _bm25_cache[collection_name] = (bm25, now)
                    logger.info(f"BM25 cache HIT (disk): {collection_name}")
                    return bm25
                else:
                    logger.debug(f"BM25 cache EXPIRED (disk): {collection_name}")
        except Exception as e:
            logger.warning(f"BM25 disk cache load failed: {e}")

    # 3. 重建索引
    logger.info(f"BM25 cache MISS: {collection_name}, building index...")
    bm25 = builder_fn()
    if bm25 is None:
        return None
    with _cache_lock:
        _bm25_cache[collection_name] = (bm25, now)
        _evict(_bm25_cache)

    # 4. 持久化到磁盘
    try:
        saved_path = _dump_disk_pickle(cache_path, {"bm25": bm25, "timestamp": now})
        logger.info(f"BM25 cache saved to disk: {saved_path}")
    except Exception as e:
        logger.warning(f"BM25 disk cache save failed: {e}")

    logger.info(f"BM25 cache BUILT: {collection_name}")
    return bm25


# === LLM响应缓存（统一使用 TTLCache 抽象）===

_llm_cache: "TTLCache" = TTLCache(ttl=_CACHE_TTL, max_size=_MAX_CACHE_SIZE, lru=True)


def _make_cache_key(
    question: str,
    context: str,
    model: str = "",
    collection_name: str = "",
    tenant_id: str = "",
) -> str:
    """生成缓存键（完整哈希 context，并隔离 collection 与 tenant）。"""
    ctx_hash = hashlib.sha256((context or "").encode("utf-8")).hexdigest()[:24]
    raw = f"{collection_name}|||{tenant_id}|||{question}|||{ctx_hash}|||{model}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def get_cached_llm_response(cache_key: str) -> Optional[str]:
    """获取缓存的LLM响应"""
    resp = _llm_cache.get(cache_key)
    if resp is not None:
        logger.debug(f"LLM cache HIT: {cache_key[:8]}")
    return resp


def set_cached_llm_response(cache_key: str, response: str) -> None:
    """缓存LLM响应"""
    _llm_cache.set(cache_key, response)


def make_llm_cache_key(
    question: str,
    context: str,
    model: str = "",
    collection_name: str = "",
    tenant_id: str = "",
) -> str:
    """公开接口：生成LLM缓存键"""
    return _make_cache_key(
        question,
        context,
        model,
        collection_name=collection_name,
        tenant_id=tenant_id,
    )


# === 缓存管理 ===


def invalidate_collection(collection_name: str) -> None:
    """失效某个collection的内存与磁盘缓存（文档更新时调用，含 FTS5 索引）。"""
    with _cache_lock:
        caches = [_doc_cache, _bm25_cache]
        if "_fts5_cache" in globals() and isinstance(globals()["_fts5_cache"], dict):
            caches.append(globals()["_fts5_cache"])
        for cache in caches:
            if collection_name in cache:
                del cache[collection_name]
                logger.info(f"Cache invalidated: {collection_name}")
        for base in (
            _doc_cache_path(collection_name),
            _bm25_cache_path(collection_name),
        ):
            for p in _candidate_cache_paths(base):
                try:
                    if p.exists():
                        p.unlink()
                except OSError:
                    pass
        # 同步清理 FTS5 SQLite 磁盘缓存及其 WAL/SHM 伴随文件
        fts_safe = hashlib.md5(
            collection_name.encode("utf-8"), usedforsecurity=False
        ).hexdigest()[:12]
        for fts_pattern in (
            f"fts5_{collection_name}.sqlite3*",
            f"fts5_{fts_safe}.sqlite3*",
        ):
            for fp in CACHE_DIR.glob(fts_pattern):
                try:
                    if fp.is_file():
                        fp.unlink()
                        logger.info(f"FTS5 cache removed: {fp.name}")
                except OSError:
                    pass


def get_cache_stats() -> dict:
    """获取缓存统计"""
    with _cache_lock:
        doc_size = len(_doc_cache)
        bm25_size = len(_bm25_cache)
    return {
        "doc_cache_size": doc_size,
        "bm25_cache_size": bm25_size,
        "llm_cache_size": len(_llm_cache.items()),
        "max_cache_size": _MAX_CACHE_SIZE,
        "ttl_seconds": _CACHE_TTL,
    }
