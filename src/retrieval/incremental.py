"""真增量索引支撑层 —— 指纹 / 存量扫描 / 写保护 / 孤儿块规划。

设计约束
--------
1. **只依赖标准库 + src.config**（config 缺失时回落默认值），
   不 import qdrant_client 的任何类型 —— client 走鸭子类型接收，
   这样本模块可以脱离 Qdrant 单测。
2. 所有函数都是纯计算 / 只读查询，**不执行任何删除**。
   删除动作由调用方（qdrant_indexer）在通过写保护闸后自行执行。

写保护的意义：线上 ``proj_*`` 集合合计 7.3GB，误删/误覆盖不可逆。
``ALLOW_WRITE_PROJ=true`` 是唯一开闸方式。
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict

log = logging.getLogger(__name__)

__all__ = [
    "IndexStats",
    "file_fingerprint",
    "scan_existing",
    "is_write_protected",
    "plan_orphan_deletions",
    "PROTECTED_PREFIX",
]

# 受保护的生产集合前缀
PROTECTED_PREFIX = "proj_"

# 读文件指纹时的分块大小（1MB，避免大文件整体载入内存）
_HASH_CHUNK = 1024 * 1024

# scroll 分页大小（一次拉全会 OOM）
_SCROLL_PAGE = 1000

# scroll 分页安全上限，防御异常游标导致的死循环
_MAX_SCROLL_PAGES = 100_000


@dataclass
class IndexStats:
    """一次索引运行的统计结果。"""

    added: int = 0  # 新文件产生的块数
    updated: int = 0  # 内容变化文件重新写入的块数
    skipped: int = 0  # 因指纹未变而跳过的块数
    deleted: int = 0  # 清理掉的孤儿块 / 已删文件块数
    files: int = 0  # 扫描到的文件数
    errors: int = 0  # 解析或写入失败的文件数

    def as_dict(self) -> dict:
        """转普通 dict，便于日志与 API 返回。"""
        return asdict(self)


def file_fingerprint(path: Path) -> tuple[str, float]:
    """计算文件指纹。

    Returns:
        ``(content_hash, mtime)``；content_hash 为文件**原始 bytes** 的 md5
        （分块读取，恒定内存），mtime 为 ``st_mtime`` 秒级浮点。
    """
    p = Path(path)
    h = hashlib.md5(usedforsecurity=False)
    with open(p, "rb") as f:
        while True:
            chunk = f.read(_HASH_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest(), float(p.stat().st_mtime)


def _payload_of(point) -> dict:  # noqa: ANN001 - 鸭子类型
    """安全取 point.payload。"""
    payload = getattr(point, "payload", None)
    return payload if isinstance(payload, dict) else {}


def _as_int(value, default: int = 0) -> int:
    """尽力转 int，失败返回 default。"""
    if isinstance(value, bool):
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default: float = 0.0) -> float:
    """尽力转 float，失败返回 default。"""
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def scan_existing(qdrant_client, collection_name: str) -> dict[str, dict]:
    """分页扫描集合全量 payload，按 source 聚合存量信息。

    Args:
        qdrant_client: 任何提供 ``scroll(collection_name, limit, offset,
            with_payload, with_vectors) -> (points, next_offset)`` 的对象。
        collection_name: 集合名。

    Returns:
        ``{source: {"content_hash", "mtime", "doc_ids", "max_chunk_index",
        "chunk_index_by_doc", "point_id_by_doc"}}``。

        老数据没有 ``content_hash`` 字段时该键为 ``""``（视为「指纹未知」，
        调用方应当重新索引而不是跳过）。``chunk_index`` 缺失时回落
        ``page - 1``（老库 page 语义 = chunk 序号，1-based）。
    """
    result: dict[str, dict] = {}
    offset = None
    pages = 0

    while True:
        try:
            points, offset = qdrant_client.scroll(
                collection_name=collection_name,
                limit=_SCROLL_PAGE,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
        except Exception as exc:  # noqa: BLE001 - 集合不存在/网络抖动 → 视为空存量
            log.warning(
                "扫描集合 %s 失败，按空存量处理 (%s: %s)",
                collection_name,
                type(exc).__name__,
                exc,
            )
            return result

        for point in points or []:
            payload = _payload_of(point)
            source = payload.get("source") or ""
            if not source:
                continue

            entry_opt = result.get(source)
            if entry_opt is None:
                entry: Dict[str, Any] = {
                    "content_hash": "",
                    "mtime": 0.0,
                    "doc_ids": set(),
                    "max_chunk_index": -1,
                    "chunk_index_by_doc": {},
                    "point_id_by_doc": {},
                }
                result[source] = entry
            else:
                entry = entry_opt

            doc_id = payload.get("doc_id") or ""
            if "chunk_index" in payload:
                chunk_index = _as_int(payload.get("chunk_index"), 0)
            else:
                # 老库回落：page 是 1-based chunk 序号
                chunk_index = _as_int(payload.get("page"), 1) - 1

            if doc_id:
                entry["doc_ids"].add(doc_id)
                entry["chunk_index_by_doc"][doc_id] = chunk_index
                entry["point_id_by_doc"][doc_id] = getattr(point, "id", None)

            if chunk_index > entry["max_chunk_index"]:
                entry["max_chunk_index"] = chunk_index

            # 同一 source 的各块指纹一致，取到一个非空值即可
            if not entry["content_hash"]:
                entry["content_hash"] = str(payload.get("content_hash") or "")
            if not entry["mtime"]:
                entry["mtime"] = _as_float(payload.get("mtime"), 0.0)

        pages += 1
        if offset is None or not points:
            break
        if pages >= _MAX_SCROLL_PAGES:
            log.warning(
                "扫描集合 %s 达到分页上限 %s，提前结束",
                collection_name,
                _MAX_SCROLL_PAGES,
            )
            break

    log.info(
        "扫描集合 %s 完成：%s 个 source，%s 页", collection_name, len(result), pages
    )
    return result


def is_write_protected(collection_name: str) -> bool:
    """判断集合是否处于写保护状态。

    ``proj_*`` 前缀（生产库）且 ``config.ALLOW_WRITE_PROJ`` 为 False → True。
    config 不可用时按**保守策略**（视为未开闸）处理。
    """
    name = str(collection_name or "")
    if not name.startswith(PROTECTED_PREFIX):
        return False
    try:
        from src import config

        allow = bool(getattr(config, "ALLOW_WRITE_PROJ", False))
    except Exception:  # noqa: BLE001 - 拿不到配置时保持保护
        allow = False
    return not allow


def plan_orphan_deletions(
    source: str, new_chunk_count: int, existing: dict
) -> list[str]:
    """规划「文件改短」后残留的孤儿块。

    文件从 10 块变成 6 块时，chunk_index 6~9 的旧块不会被 upsert 覆盖，
    会永远留在库里污染检索结果。本函数返回这些块的 doc_id 列表。

    Args:
        source: 目标文件的 source 键。
        new_chunk_count: 本次解析出的块数。
        existing: ``scan_existing`` 的返回值。

    Returns:
        待删 doc_id 列表（按 chunk_index 升序）；无孤儿返回 ``[]``。
    """
    entry = existing.get(source)
    if not isinstance(entry, dict):
        return []

    index_map = entry.get("chunk_index_by_doc")
    if not isinstance(index_map, dict) or not index_map:
        return []

    threshold = max(0, _as_int(new_chunk_count, 0))
    orphans = [
        (idx, doc_id)
        for doc_id, idx in index_map.items()
        if _as_int(idx, 0) >= threshold
    ]
    orphans.sort(key=lambda item: item[0])
    return [doc_id for _, doc_id in orphans]
