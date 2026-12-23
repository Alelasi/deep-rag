"""向量数据库可视化管理 — 查看 Collection、文档预览、删除操作

支持 Qdrant（优先）和 ChromaDB（回退）。
"""

import os
from typing import Dict, List


def _get_qdrant_client():
    """获取 Qdrant 客户端"""
    from src.retrieval.qdrant_retriever import get_qdrant_retriever

    return get_qdrant_retriever()


def _get_chroma_client():
    """获取 ChromaDB 客户端"""
    from ..config import get_chroma_client

    return get_chroma_client()


def _get_client():
    """获取向量数据库客户端（优先 Qdrant，回退 ChromaDB）"""
    try:
        return _get_qdrant_client()
    except Exception:
        return _get_chroma_client()


def get_db_info() -> dict:
    """获取数据库概要信息

    Returns:
        {db_path, total_collections, total_docs, db_size_mb}
    """
    try:
        # 尝试 Qdrant
        retriever = _get_qdrant_client()
        count = retriever.count()
        return {
            "db_path": "Qdrant (Docker)",
            "total_collections": 1,
            "total_docs": count,
            "db_size_mb": 0,  # Qdrant 不直接暴露大小
        }
    except Exception:
        # 回退到 ChromaDB
        try:
            from ..config import CHROMA_DB_PATH

            client = _get_chroma_client()
            collections = client.list_collections()
            total_docs = 0
            for col in collections:
                try:
                    total_docs += col.count()
                except Exception as col_exc:
                    import logging as _logging

                    _logging.getLogger(__name__).debug(
                        "[VectorDBManager] 集合计数跳过: %s", col_exc
                    )
            db_size_mb = 0
            if os.path.exists(CHROMA_DB_PATH):
                for root, _dirs, files in os.walk(CHROMA_DB_PATH):
                    for f in files:
                        db_size_mb += os.path.getsize(os.path.join(root, f))
                db_size_mb = round(db_size_mb / (1024 * 1024), 2)
            return {
                "db_path": CHROMA_DB_PATH,
                "total_collections": len(collections),
                "total_docs": total_docs,
                "db_size_mb": db_size_mb,
            }
        except Exception:
            return {
                "db_path": "N/A",
                "total_collections": 0,
                "total_docs": 0,
                "db_size_mb": 0,
            }


def list_collections() -> List[Dict]:
    """列出所有 Collection

    Returns:
        [{name, count, sample_doc}]
    """
    try:
        # 尝试 Qdrant
        retriever = _get_qdrant_client()
        collections = retriever.client.get_collections().collections
        result = []
        for col in collections:
            info = {"name": col.name, "count": 0}
            try:
                col_info = retriever.client.get_collection(col.name)
                info["count"] = col_info.points_count
                # 获取一个样本文档
                scroll = retriever.client.scroll(
                    collection_name=col.name,
                    limit=1,
                    with_payload=True,
                    with_vectors=False,
                )
                if scroll[0]:
                    payload = scroll[0][0].payload or {}
                    content = payload.get("content", "")
                    info["sample_doc"] = (
                        content[:200] + "..." if len(content) > 200 else content
                    )
                    info["sample_meta"] = {
                        k: v for k, v in payload.items() if k != "content"
                    }
            except Exception as e:
                info["error"] = str(e)
            result.append(info)
        return result
    except Exception:
        # 回退到 ChromaDB
        try:
            client = _get_chroma_client()
            collections = client.list_collections()
            result = []
            for col in collections:
                info = {"name": col.name, "count": 0}
                try:
                    info["count"] = col.count()
                    sample = col.get(limit=1, include=["documents", "metadatas"])
                    if sample["documents"]:
                        info["sample_doc"] = (
                            sample["documents"][0][:200] + "..."
                            if len(sample["documents"][0]) > 200
                            else sample["documents"][0]
                        )
                    if sample["metadatas"]:
                        info["sample_meta"] = sample["metadatas"][0]
                except Exception as e:
                    info["error"] = str(e)
                result.append(info)
            return result
        except Exception:
            return []


def get_collection_docs(name: str, limit: int = 10) -> List[Dict]:
    """获取 Collection 中的文档预览

    Args:
        name: Collection 名称
        limit: 返回文档数

    Returns:
        [{id, document, metadata}]
    """
    try:
        # 尝试 Qdrant
        retriever = _get_qdrant_client()
        scroll = retriever.client.scroll(
            collection_name=name,
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
        result = []
        for point in scroll[0]:
            payload = point.payload or {}
            result.append(
                {
                    "id": payload.get("doc_id", str(point.id)),
                    "document": payload.get("content", "")[:500],
                    "metadata": {k: v for k, v in payload.items() if k != "content"},
                }
            )
        return result
    except Exception:
        # 回退到 ChromaDB
        try:
            client = _get_chroma_client()
            col = client.get_collection(name)
            data = col.get(limit=limit, include=["documents", "metadatas"])
            result = []
            for i, doc_id in enumerate(data["ids"]):
                result.append(
                    {
                        "id": doc_id,
                        "document": (
                            data["documents"][i][:500]
                            if i < len(data["documents"]) and data["documents"][i]
                            else ""
                        ),
                        "metadata": (
                            data["metadatas"][i] if i < len(data["metadatas"]) else {}
                        ),
                    }
                )
            return result
        except Exception as e:
            return [{"error": str(e)}]


def delete_collection(name: str) -> bool:
    """删除 Collection

    Args:
        name: Collection 名称

    Returns:
        是否成功
    """
    try:
        # 尝试 Qdrant
        retriever = _get_qdrant_client()
        retriever.client.delete_collection(name)
        return True
    except Exception:
        try:
            # 回退到 ChromaDB
            client = _get_chroma_client()
            client.delete_collection(name)
            return True
        except Exception:
            return False


def delete_document(collection_name: str, doc_id: str) -> bool:
    """删除单个文档

    Args:
        collection_name: Collection 名称
        doc_id: 文档 ID

    Returns:
        是否成功
    """
    client = _get_client()
    try:
        col = client.get_collection(collection_name)
        col.delete(ids=[doc_id])
        return True
    except Exception:
        return False


def reindex_collection(collection_name: str = "knowledge_base"):
    """重建 Collection（清空后重新索引）

    Args:
        collection_name: Collection 名称

    Returns:
        是否成功
    """
    client = _get_client()
    try:
        client.delete_collection(collection_name)
        return True
    except Exception:
        return False


def _payload_schema_version() -> int:
    """当前 payload schema 版本（chunk_schema 不可用时回落 2）。"""
    try:
        from src.retrieval.chunk_schema import PAYLOAD_SCHEMA_VERSION

        return int(PAYLOAD_SCHEMA_VERSION)
    except Exception:
        return 2


def _is_write_protected(name: str) -> bool:
    """写保护判定（incremental 不可用时按 proj_ 前缀保守判定）。"""
    try:
        from src.retrieval.incremental import is_write_protected

        return bool(is_write_protected(name))
    except Exception:
        return (
            str(name or "").startswith("proj_")
            and os.getenv("ALLOW_WRITE_PROJ", "").strip().lower() != "true"
        )


def _tally_payloads(payloads: List[Dict], min_version: int, source_limit: int) -> Dict:
    """统计一批 payload 的 schema 版本分布与样本 source。"""
    current = 0
    legacy = 0
    sources: List[str] = []
    seen = set()
    for payload in payloads:
        payload = payload or {}
        raw = payload.get("schema_v")
        try:
            version = int(raw)
        except (TypeError, ValueError):
            version = 0
        if version >= min_version:
            current += 1
        else:
            legacy += 1
        src = payload.get("source")
        if src and src not in seen:
            seen.add(src)
            if len(sources) < source_limit:
                sources.append(str(src))
    return {"current": current, "legacy": legacy, "sources": sources}


def collection_stats(
    name: str, sample_limit: int = 200, source_limit: int = 20
) -> Dict:
    """采样统计单个 Collection（供 Streamlit 与 API 复用）。

    只用一次 scroll 采样，**不做全量拉取**。

    Args:
        name: Collection 名称
        sample_limit: 采样的 point 数上限
        source_limit: 返回的样本 source 数上限

    Returns:
        {
            name, exists, points, sampled,
            schema_version: 当前 payload schema 版本,
            schema_current: 采样中 schema_v >= 当前版本 的条数,
            schema_legacy:  采样中缺失 / 低于当前版本 的条数,
            write_protected: 是否处于写保护,
            sources: 样本 source 列表（去重，最多 source_limit 个）,
            backend: 'qdrant' | 'chroma' | 'none',
            error: 可选，异常信息
        }
    """
    min_version = _payload_schema_version()
    result: Dict = {
        "name": name,
        "exists": False,
        "points": 0,
        "sampled": 0,
        "schema_version": min_version,
        "schema_current": 0,
        "schema_legacy": 0,
        "write_protected": _is_write_protected(name),
        "sources": [],
        "backend": "none",
    }

    # 优先 Qdrant
    try:
        retriever = _get_qdrant_client()
        client = retriever.client
        info = client.get_collection(name)
        result["exists"] = True
        result["backend"] = "qdrant"
        result["points"] = int(getattr(info, "points_count", 0) or 0)
        points, _ = client.scroll(
            collection_name=name,
            limit=max(1, int(sample_limit)),
            with_payload=True,
            with_vectors=False,
        )
        payloads = [getattr(p, "payload", None) or {} for p in (points or [])]
        result["sampled"] = len(payloads)
        tally = _tally_payloads(payloads, min_version, source_limit)
        result["schema_current"] = tally["current"]
        result["schema_legacy"] = tally["legacy"]
        result["sources"] = tally["sources"]
        return result
    except Exception as qdrant_err:
        qdrant_error = str(qdrant_err)

    # 回退 ChromaDB
    try:
        client = _get_chroma_client()
        col = client.get_collection(name)
        result["exists"] = True
        result["backend"] = "chroma"
        try:
            result["points"] = int(col.count())
        except Exception:
            result["points"] = 0
        data = col.get(limit=max(1, int(sample_limit)), include=["metadatas"])
        payloads = [m or {} for m in (data.get("metadatas") or [])]
        result["sampled"] = len(payloads)
        tally = _tally_payloads(payloads, min_version, source_limit)
        result["schema_current"] = tally["current"]
        result["schema_legacy"] = tally["legacy"]
        result["sources"] = tally["sources"]
        return result
    except Exception as chroma_err:
        result["error"] = (
            f"qdrant: {qdrant_error[:150]} | chroma: {str(chroma_err)[:150]}"
        )
        return result
