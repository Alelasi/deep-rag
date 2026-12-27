"""Qdrant 混合检索器 — BM25(关键词) + Qdrant向量(语义) 融合

替代 ChromaDB 版 HybridRetriever，解决 HNSW 重启损坏问题。

v2.9 架构要点：
1. **BM25 同步注入**：支持调用方注入已构建好的 BM25 索引，避免查询进程退化为纯向量检索。
2. **payload 保留**：RRF 融合构造 Document 时合并上游完整 payload 与 rrf_score。
3. **融合解耦**：RRF 逻辑抽到 src/retrieval/fusion.py（纯函数，可单测）。
4. **配置集中化**：k 与权重参数统一从 src.config 读取。
"""

import logging

import jieba

from src.retrieval import term_protection
from src.retrieval.fusion import reciprocal_rank_fusion
from src.retrieval.qdrant_indexer import QdrantIndexer
from src.state import Document

log = logging.getLogger(__name__)

# config 不可用时的字面量兜底，避免整个检索模块崩掉（与 src/config.py 2026-12-27 实测默认对齐）
_FALLBACK_RRF_K = 10
_FALLBACK_BM25_WEIGHT = 0.5
_FALLBACK_VECTOR_WEIGHT = 0.5


def _cfg(name: str, fallback):
    """从 src.config 读取配置项，不可用时回落字面量默认值。"""
    try:
        from src import config

        return getattr(config, name, fallback)
    except Exception:
        return fallback


class QdrantHybridRetriever:
    """BM25 + Qdrant 向量检索，Reciprocal Rank Fusion 合并"""

    def __init__(self, indexer: QdrantIndexer, bm25=None, bm25_docs=None):
        """bm25/bm25_docs 为可选注入。

        调用方（node_retrieve）已通过 get_cached_bm25 构建并缓存了 BM25，
        注入可避免在每个查询进程重复 jieba 分词全库。
        未注入时回落到 indexer.get_bm25()（索引进程内可用）。

        Args:
            indexer: QdrantIndexer 实例（向量检索 + BM25 回落来源）
            bm25: 可选，两种形态皆可
                - BM25Retriever 实例（src/retrieval/bm25_retriever.py，自带 search()）
                - 裸 BM25Okapi（需同时传 bm25_docs），或 (BM25Okapi, docs) 二元组
            bm25_docs: 当 bm25 为裸 BM25Okapi 时对应的文档列表
        """
        self.indexer = indexer
        self.bm25 = bm25
        self.bm25_docs = bm25_docs
        # 只在首次拿不到 BM25 时 debug 一次，避免每查询刷屏
        self._bm25_missing_logged = False

    def search(
        self,
        query: str,
        top_k: int = 8,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
    ) -> list[Document]:
        """混合检索（兼容旧接口）"""
        return self.retrieve(query, top_k, bm25_weight, vector_weight)

    def retrieve(
        self,
        query: str,
        top_k: int = 8,
        bm25_weight: float | None = None,
        vector_weight: float | None = None,
    ) -> list[Document]:
        """混合检索：BM25 + Qdrant 向量 + RRF 融合"""
        # 默认值在调用期解析（而非 import 期），保证改 config 立即生效、也便于测试
        if bm25_weight is None:
            bm25_weight = _cfg("HYBRID_BM25_WEIGHT", _FALLBACK_BM25_WEIGHT)
        if vector_weight is None:
            vector_weight = _cfg("HYBRID_VECTOR_WEIGHT", _FALLBACK_VECTOR_WEIGHT)
        k = _cfg("RRF_K", _FALLBACK_RRF_K)

        # 广度优先：两路各取 top_k*4 进入 RRF 融合，先把召回面拉开，
        # 再在精确率阶段按专名命中/来源多样性筛选（内存开销为零）。
        pool_k = min(max(top_k * 4, 64), 256)
        bm25_results = self._bm25_search(query, top_k=pool_k)
        vector_results = self._vector_search(query, top_k=pool_k)

        # 本次融合实际用上了哪几路 —— 一眼看出是否又退化成单路
        fusion_paths = []
        if bm25_results:
            fusion_paths.append("bm25")
        if vector_results:
            fusion_paths.append("vector")
        if len(fusion_paths) < 2:
            log.info(
                "混合检索仅命中 %s 路: bm25=%d篇, vector=%d篇",
                fusion_paths or ["无"],
                len(bm25_results),
                len(vector_results),
            )

        # RRF 合并（纯函数，见 src/retrieval/fusion.py）
        fused = reciprocal_rank_fusion(
            {"bm25": bm25_results, "vector": vector_results},
            weights={"bm25": bm25_weight, "vector": vector_weight},
            k=k,
            id_key="doc_id",
        )

        # 合并文档信息（与旧实现一致：向量结果覆盖同 id 的 BM25 结果）
        all_docs = {}
        for doc in bm25_results + vector_results:
            did = doc.get("doc_id")
            if did is not None:
                all_docs[did] = doc
        # BM25 分数单独留存，避免被 vector 覆盖后丢失
        bm25_scores = {
            doc["doc_id"]: doc["_bm25_score"]
            for doc in bm25_results
            if doc.get("doc_id") is not None and "_bm25_score" in doc
        }

        # 专名保护：查询与正文同时完整命中 ReAct/Self-RAG/fact_check/RRF 时加权，
        # 并把正文完整命中的候选前置；其余候选保留以维持广度。
        if term_protection.enabled():
            fused = sorted(
                [
                    (
                        did,
                        term_protection.boost_score(
                            query, (all_docs.get(did) or {}).get("content"), sc
                        ),
                        matched,
                    )
                    for did, sc, matched in fused
                ],
                key=lambda x: -x[1],
            )
            fused = term_protection.strict_priority(
                query,
                fused,
                lambda did: (all_docs.get(did) or {}).get("content", ""),
            )

        results = []
        for did, rrf_score, matched in fused[: top_k * 3]:  # 多取再滤脏源
            if did in all_docs:
                doc = all_docs[did]
                # 合并上游 payload，不再覆盖（chunk_index/content_hash/
                # file_page/heading_path 等字段得以保留到下游）
                metadata = dict(doc.get("metadata") or {})
                metadata["rrf_score"] = round(rrf_score, 6)
                metadata["fusion_paths"] = list(fusion_paths)
                metadata["matched_paths"] = sorted(matched)
                if did in bm25_scores:
                    metadata["bm25_score"] = bm25_scores[did]
                if doc.get("_score") is not None:
                    metadata["vector_score"] = doc["_score"]
                if doc.get("_vector_distance") is not None:
                    metadata["vector_distance"] = doc["_vector_distance"]

                results.append(
                    Document(
                        doc_id=did,
                        content=doc["content"],
                        source=doc.get("source", ""),
                        page=doc.get("page", 0),
                        metadata=metadata,
                    )
                )
        try:
            from src.retrieval.source_filter import (
                apply_source_diversification,
                filter_docs,
                prefer_exact_type_stack,
            )

            results = filter_docs(results)
            results = apply_source_diversification(
                results, max_per_source=2, bib_penalty=0.08
            )
            # query 从调用方传入：在 retrieve() 内可用
            results = prefer_exact_type_stack(query, results)
            if term_protection.strict_enabled():
                # 来源多样化后再保一次专名优先，避免专名文档被 max_per_source 挤掉
                ranked = [
                    (d.doc_id, float(d.metadata.get("rrf_score") or 0), ())
                    for d in results
                ]
                by_id = {d.doc_id: d for d in results}
                ranked = term_protection.strict_priority(
                    query, ranked, lambda did: by_id[did].content
                )
                results = [by_id[did] for did, _, _ in ranked]
            results = results[:top_k]
        except Exception:
            results = results[:top_k]
        return results

    def _resolve_bm25(self):
        """解析可用的 BM25，优先级：注入值 > indexer.get_bm25()。

        Returns:
            ("retriever", BM25Retriever, None)  — 有自己的 search() 方法
            ("raw", BM25Okapi, docs)            — 裸索引 + 文档列表
            (None, None, None)                  — 都拿不到
        """
        candidate = self.bm25
        if candidate is not None:
            # 形态 1：(BM25Okapi, docs) 二元组
            if isinstance(candidate, tuple) and len(candidate) == 2:
                raw, docs = candidate
                if raw is not None and docs:
                    return "raw", raw, docs
            # 形态 2：BM25Retriever 实例（自带 search()）
            elif callable(getattr(candidate, "search", None)):
                return "retriever", candidate, None
            # 形态 3：裸 BM25Okapi + 单独传入的 bm25_docs
            elif callable(getattr(candidate, "get_scores", None)):
                docs = self.bm25_docs or getattr(candidate, "documents", None)
                if docs:
                    return "raw", candidate, docs

        # 回落：索引进程内 indexer 跑过 index_directory() 时可用
        try:
            raw, docs = self.indexer.get_bm25()
        except Exception as e:
            log.debug("indexer.get_bm25() 不可用: %s", e)
            raw, docs = None, None
        if raw is not None and docs:
            return "raw", raw, docs

        return None, None, None

    def _bm25_search(self, query: str, top_k: int = 16) -> list[dict]:
        """BM25 关键词检索，返回 list[dict]，每项带 _bm25_score"""
        kind, obj, docs = self._resolve_bm25()

        if kind is None:
            if not self._bm25_missing_logged:
                self._bm25_missing_logged = True
                log.debug(
                    "BM25 不可用（未注入且 indexer.get_bm25() 为空，"
                    "通常因为查询进程未跑过 index_directory）；"
                    "本检索器将退化为纯向量单路。"
                )
            return []

        if kind == "retriever":
            # BM25Retriever.search() 返回的 doc 带归一化后的 "similarity"
            try:
                hits = obj.search(query, top_k=top_k) or []
            except Exception as e:
                log.warning("BM25Retriever.search 失败: %s", e)
                return []
            results = []
            for hit in hits:
                if not isinstance(hit, dict):
                    continue
                doc = dict(hit)
                score = doc.get("_bm25_score", doc.get("similarity", 0.0))
                try:
                    doc["_bm25_score"] = float(score)
                except (TypeError, ValueError):
                    doc["_bm25_score"] = 0.0
                results.append(doc)
            return results

        # kind == "raw"：裸 BM25Okapi + docs，走 jieba 分词 + get_scores
        try:
            tokens = list(jieba.cut(query))
            scores = obj.get_scores(tokens)
        except Exception as e:
            log.warning("BM25 打分失败: %s", e)
            return []

        indexed = sorted(enumerate(scores), key=lambda x: -x[1])[:top_k]
        results = []
        for idx, score in indexed:
            if score > 0 and idx < len(docs):
                doc = docs[idx].copy()
                doc["_bm25_score"] = float(score)
                results.append(doc)

        if not results and indexed:
            # 小语料兜底：BM25 的 IDF = log((N-df+0.5)/(df+0.5))，当某词出现在
            # **全部**文档里（df==N）时 IDF 为负，整篇得分可能全 <= 0。
            # 实测 2 篇文档均含查询词时 scores=[-0.88, -0.73] → `score>0` 会把
            # 两条全滤掉，混合检索静默退化为纯向量单路。
            # 而 RRF 融合**只用名次、不用绝对分值**，负分并不代表"不相关"，
            # 丢弃它们等于白白扔掉一路召回。故此处按相对名次回落。
            for idx, score in indexed:
                if idx < len(docs):
                    doc = docs[idx].copy()
                    doc["_bm25_score"] = float(score)
                    results.append(doc)
            if results:
                log.debug(
                    "BM25 全部得分非正（语料 %d 篇，查询词覆盖过广导致 IDF<=0），"
                    "按相对名次回落 %d 条，避免退化为单路",
                    len(docs),
                    len(results),
                )
        return results

    def _vector_search(self, query: str, top_k: int = 16) -> list[dict]:
        """Qdrant 向量检索"""
        embedder = self.indexer._get_embedder()
        query_embedding = embedder.encode([query], convert_to_numpy=True).tolist()[0]

        try:
            results = self.indexer.retriever.search(
                query_embedding=query_embedding,
                top_k=top_k,
            )
            return results
        except Exception as e:
            log.warning(f"Qdrant 查询失败: {e}")
            return []
