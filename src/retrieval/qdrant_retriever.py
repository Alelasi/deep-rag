"""Qdrant 向量检索器 — 多 collection + local/server

替代 Chroma 作为主向量后端（重启不烂 HNSW）。
集合名请用 ``project_collections.resolve_collection``。
"""

from __future__ import annotations

import hashlib
import logging
import os
from typing import Dict, List

from qdrant_client.models import Distance, NearestQuery, PointStruct, VectorParams

from src.retrieval.project_collections import DEFAULT_COLLECTION, resolve_collection
from src.retrieval.qdrant_client_factory import get_qdrant_client

log = logging.getLogger(__name__)


def _resolve_vector_size() -> int:
    """解析新建 Qdrant 集合的向量维度。

    优先读取环境变量 `EMBEDDING_DIM`（显式整数覆盖）；
    否则查 `src.config.EMBEDDING_DIM_MAP`；查不到时兜底 768。
    注意：仅用于创建不存在的新集合，不会修改既有集合的维度。
    """
    raw = os.getenv("EMBEDDING_DIM", "").strip()
    if raw:
        try:
            dim = int(raw)
            if dim > 0:
                return dim
        except ValueError:
            log.warning("[Qdrant] 非法 EMBEDDING_DIM=%r，回退按模型名查表", raw)
    try:
        from src.config import EMBEDDING_DIM_MAP, EMBEDDING_MODEL

        dim = EMBEDDING_DIM_MAP.get(EMBEDDING_MODEL)
        if dim:
            return int(dim)
    except Exception as exc:
        log.debug("[Qdrant] 查表解析 EMBEDDING_DIM 失败，回退 768: %s", exc)
    return 768


# 模块导入期默认值（兼容既有单测与脚本对 VECTOR_SIZE 的直接引用）
VECTOR_SIZE = _resolve_vector_size()

# qdrant-client 是否可用（测试与降级逻辑用）
try:
    import qdrant_client  # noqa: F401

    QDRANT_AVAILABLE = True
except Exception:  # pragma: no cover - 环境缺依赖
    QDRANT_AVAILABLE = False


class QdrantRetriever:
    """单 collection 检索器；客户端由工厂共享。"""

    def __init__(self, collection_name: str = DEFAULT_COLLECTION, client=None):
        """初始化检索器，并把目标集合准备到可用状态。

        collection_name 先过 resolve_collection 归一化：调用方可以传
        work / proj_work / default 这类别名，统一映射成真实集合名。

        name 字段是**为兼容旧 Chroma 接口**保留的——历史代码按 .name 读取集合名，
        两个字段值相同但语义不同，新增代码请统一用 collection_name。

        client 允许外部注入（测试时可传 mock 客户端）；不传则取全局单例。
        构造末尾调用 _ensure_collection()，保证集合一定存在才返回，
        避免调用方拿到一个"能构造但不能用"的对象。
        """
        # 支持 work / proj_work / default 等别名
        self.collection_name = resolve_collection(collection_name)
        self.name = self.collection_name  # 兼容旧 Chroma 接口字段
        self.client = client or get_qdrant_client()
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        """集合不存在则按当前 EMBEDDING_DIM / 模型维度创建 cosine 集合。

        可选环境变量 ``QDRANT_INT8_QUANTIZATION=1`` 在新建集合时开启 INT8 标量量化
        （约省 75% 向量内存，不影响已有集合）。
        """
        names = [c.name for c in self.client.get_collections().collections]
        if self.collection_name not in names:
            dim = _resolve_vector_size()
            q_flag = os.getenv("QDRANT_INT8_QUANTIZATION", "").strip().lower()
            quant_cfg = None
            if q_flag in {"1", "true", "yes", "on"}:
                try:
                    from qdrant_client.models import (
                        ScalarQuantization,
                        ScalarQuantizationConfig,
                        ScalarType,
                    )

                    quant_cfg = ScalarQuantization(
                        scalar=ScalarQuantizationConfig(
                            type=ScalarType.INT8,
                            quantile=0.99,
                            always_ram=True,
                        )
                    )
                except Exception as exc:
                    log.debug("[Qdrant] 构建 INT8 量化配置失败，回退默认: %s", exc)
            create_kwargs = {
                "collection_name": self.collection_name,
                "vectors_config": VectorParams(size=dim, distance=Distance.COSINE),
            }
            if quant_cfg is not None:
                create_kwargs["quantization_config"] = quant_cfg
            self.client.create_collection(**create_kwargs)
            log.info(
                "[Qdrant] Created collection: %s (dim=%s, int8=%s)",
                self.collection_name,
                dim,
                quant_cfg is not None,
            )

    def add_documents(
        self,
        documents: List[str],
        embeddings: List[List[float]],
        metadatas: List[Dict],
        ids: List[str],
    ) -> None:
        """批量 upsert 文档。"""
        points = []
        for doc, emb, meta, doc_id in zip(documents, embeddings, metadatas, ids):
            # 稳定 int id，避免字符串 id 兼容问题
            point_id = int(
                hashlib.md5(doc_id.encode(), usedforsecurity=False).hexdigest()[:15], 16
            )
            points.append(
                PointStruct(
                    id=point_id,
                    vector=emb,
                    payload={
                        "content": doc,
                        "source": meta.get("source", ""),
                        "page": meta.get("page", 0),
                        "doc_id": doc_id,
                        **{
                            k: v for k, v in meta.items() if k not in ("source", "page")
                        },
                    },
                )
            )
        batch_size = 100
        for i in range(0, len(points), batch_size):
            self.client.upsert(
                collection_name=self.collection_name,
                points=points[i : i + batch_size],
            )
        log.info("[Qdrant] Added %s docs → %s", len(points), self.collection_name)

    def search(self, query_embedding: List[float], top_k: int = 5) -> List[Dict]:
        """向量检索，返回统一文档字典列表。"""
        # 必须包成 NearestQuery：Qdrant 1.20+ 服务端会把裸数组 query
        # 当成 multivector 解析，直接返回 400 "Conversion between multi and
        # regular vectors failed"。客户端 1.18 的 query_points 默认发裸数组，
        # 所以这里显式指定 nearest，两边版本都能正常检索。
        results = self.client.query_points(
            collection_name=self.collection_name,
            query=NearestQuery(nearest=query_embedding),
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        docs = []
        for r in results.points:
            payload = r.payload or {}
            score = r.score if r.score is not None else 0.0
            docs.append(
                {
                    "doc_id": payload.get("doc_id", str(r.id)),
                    "content": payload.get("content", ""),
                    "source": payload.get("source", ""),
                    "page": payload.get("page", 0),
                    "metadata": payload,
                    "_vector_distance": 1.0 - score,
                    "_score": score,
                }
            )
        try:
            from src.retrieval.source_filter import filter_docs

            docs = filter_docs(docs)
        except Exception as exc:
            log.warning("[Qdrant] source_filter 执行失败，跳过过滤: %s", exc)
        return docs

    def count(self) -> int:
        """集合内点数。"""
        info = self.client.get_collection(self.collection_name)
        return int(info.points_count or 0)

    def is_ready(self) -> bool:
        """是否已有数据可检索。"""
        try:
            return self.count() > 0
        except Exception:
            return False

    def clear(self) -> None:
        """删除并重建空集合。"""
        try:
            self.client.delete_collection(self.collection_name)
        except Exception as exc:
            log.debug("[Qdrant] clear 删除旧集合失败（可能尚不存在）: %s", exc)
        self._ensure_collection()


# collection_name → 实例（修复旧版「忽略后续 collection」单例 bug）
_retrievers: Dict[str, QdrantRetriever] = {}


def get_qdrant_retriever(collection_name: str = DEFAULT_COLLECTION) -> QdrantRetriever:
    """按 collection 缓存检索器。"""
    name = resolve_collection(collection_name)
    if name not in _retrievers:
        _retrievers[name] = QdrantRetriever(name)
    return _retrievers[name]


def list_collection_stats() -> List[Dict]:
    """列出中心库全部 collection 及点数与向量维度（验收与前端自动选库用）。"""
    client = get_qdrant_client()
    out = []
    for c in client.get_collections().collections:
        if c.name.startswith("_deeprag_"):
            continue
        dim = None
        try:
            info = client.get_collection(c.name)
            n = info.points_count or 0
            vc = getattr(getattr(info.config, "params", None), "vectors", None)
            if vc is not None:
                dim = getattr(vc, "size", None)
                if dim is None and isinstance(vc, dict) and vc:
                    dim = getattr(next(iter(vc.values())), "size", None)
        except Exception:
            n = -1
        row = {"name": c.name, "points": int(n)}
        if dim is not None:
            row["dim"] = int(dim)
        out.append(row)
    return out
