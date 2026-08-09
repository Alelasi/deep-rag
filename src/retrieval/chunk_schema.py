"""Qdrant payload 契约（W0 冻结）。

现状（src/retrieval/qdrant_retriever.py:64-74）写入的 payload 形如::

    {"content": ..., "source": ..., "page": ..., "doc_id": ..., **其他meta}

线上 7.3GB 老库里**只有 source / page**，没有本模块新增的任何字段。

核心约束
--------
``page`` 字段语义**保持不变 = chunk 序号（i + 1）**，一个字节都不许改，
否则老库的定位全部错位。物理页另开 ``file_page`` 字段承载。

本模块**零项目内依赖**（只依赖标准库），避免与 retrieval 包形成 import 环。
"""
from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

__all__ = [
    "PAYLOAD_SCHEMA_VERSION",
    "build_metadata",
    "read_meta",
    "display_locator",
    "is_legacy",
]

# payload schema 版本。老库（无该字段）视为 v1。
PAYLOAD_SCHEMA_VERSION = 2


def build_metadata(
    *,
    source: str,
    page: int,
    chunk_index: int,
    project: str = "",
    content_hash: str = "",
    mtime: float = 0.0,
    heading_path: str = "",
    file_page: int | None = None,
    ext: str = "",
) -> dict:
    """统一构造写入 Qdrant 的 metadata，自动附加 ``indexed_at`` 与 ``schema_v``。

    Args:
        source: 来源文件名 / 相对路径（与老库一致）。
        page: **chunk 序号**（1-based，与老库语义完全一致），不是物理页码。
        chunk_index: 同一 chunk 的 0-based 副本，便于新代码做数组索引。
        project: 所属项目 / 集合逻辑分组。
        content_hash: 正文哈希，用于增量索引去重。
        mtime: 源文件修改时间戳（秒）。
        heading_path: 标题层级路径，如 "安装 > 依赖"。
        file_page: 物理定位（PDF 页码 / xlsx sheet 序号 / pptx 幻灯片号）；纯文本为 None。
        ext: 来源扩展名，小写带点。

    Returns:
        可直接展开进 Qdrant payload 的 dict。
    """
    return {
        "source": source,
        "page": page,                 # 语义 = chunk 序号，勿改
        "chunk_index": chunk_index,   # 0-based 副本
        "project": project,
        "content_hash": content_hash,
        "mtime": mtime,
        "heading_path": heading_path,
        "file_page": file_page,       # 物理页 / sheet / slide，纯文本为 None
        "ext": ext,
        "indexed_at": time.time(),
        "schema_v": PAYLOAD_SCHEMA_VERSION,
    }


def read_meta(doc: Mapping, key: str, default: Any = None) -> Any:
    """老数据缺字段的**唯一安全读取入口**。

    ``doc`` 可能是 Qdrant payload dict（字段在顶层），
    也可能是 ``state.Document``（字段嵌在 ``doc["metadata"]`` 里）。

    查找顺序：``doc[key]`` -> ``doc["metadata"][key]`` -> ``default``。
    ``doc`` 不是 Mapping（None / 对象 / 列表等）时返回 default，绝不抛异常。
    """
    if not isinstance(doc, Mapping):
        return default

    if key in doc:
        value = doc[key]
        if value is not None:
            return value

    meta = doc.get("metadata")
    if isinstance(meta, Mapping) and key in meta:
        value = meta[key]
        if value is not None:
            return value

    return default


def _as_positive_int(value: Any) -> int | None:
    """把任意值尽力转成正整数；失败或 <= 0 返回 None。"""
    if isinstance(value, bool):
        return None
    try:
        n = int(value)
    except (TypeError, ValueError):
        return None
    return n if n > 0 else None


def display_locator(doc: Mapping) -> str:
    """展示用定位串。

    有物理页（``file_page``）→ ``"第N页"``；否则回落 chunk 序号（``page``）→ ``"第N块"``。
    两者都取不到时返回空串。
    """
    file_page = _as_positive_int(read_meta(doc, "file_page"))
    if file_page is not None:
        return f"第{file_page}页"

    page = _as_positive_int(read_meta(doc, "page"))
    if page is not None:
        return f"第{page}块"

    return ""


def is_legacy(doc: Mapping) -> bool:
    """``schema_v`` 缺失或 < ``PAYLOAD_SCHEMA_VERSION`` 视为老数据。"""
    raw = read_meta(doc, "schema_v")
    if raw is None:
        return True
    try:
        return int(raw) < PAYLOAD_SCHEMA_VERSION
    except (TypeError, ValueError):
        return True
