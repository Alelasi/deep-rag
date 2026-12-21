"""
DeepRAG 主 Pipeline — LangGraph 状态机

7 层 Pipeline + Corrective RAG + Self-RAG + 增强检索与事实验证：
1. 问题拒识与查询改写
2. 并行混合检索（BM25 + Qdrant）+ RRF 融合 + Cross-Encoder 精排（BGE）
3. Web 兜底检索与片段级引用溯源
4. 事实校验、多源冲突检测与可观测追踪

本文件为薄转发层：所有实现拆分在以下子模块，公开 API 符号集合保持不变：
- src/pipeline/caches.py       全局索引器/检索器缓存（含 threading.Lock）
- src/pipeline/build.py        Pipeline 节点与图构建（build_graph 等）
- src/pipeline/run.py          编排入口（query / stream_query / batch_query / precision_query）
- src/rag/react.py             ReAct 循环
- src/rag/guards.py            实时新闻守卫、域守卫
"""

import logging

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, StateGraph

from src.agents.doc_grader import check_confidence
from src.agents.generator import generate_answer  # 生成默认走 LLM 版（失败内部降级）
from src.config import (
    ENABLE_AGENTIC_RAG,
    ENABLE_SELF_RAG_LOOP,
    SELF_RAG_MAX_REGENERATE,
    USE_LLM_PIPELINE_NODES,
)
from src.logging_config import get_logger

# 可观测性模块（v2.3新增）
from src.observability.tracer import performance_monitor, trace_node

# === Pipeline 节点与图构建 ===
from src.pipeline.build import (
    _PIPELINE_NODE_MODE,
    analyze_query,
    build_graph,
    check_facts,
    create_app,
    grade_documents,
    node_analyze_query,
    node_check_conflicts,
    node_fact_check,
    node_generate,
    node_grade_docs,
    node_human_review,
    node_retrieve,
    node_rewrite_query,
    node_web_search,
    resolve_conflicts,
    route_after_fact_check,
    route_after_grading,
    route_after_grading_with_hitl,
)

# === 缓存与检索器工厂（单一定义，含 threading.Lock）===
from src.pipeline.caches import (
    _CACHE_LOCK,
    _QDRANT_IMPORT_ERROR,
    _QDRANT_IMPORT_OK,
    _VECTOR_DB_CFG,
    USE_QDRANT,
    QdrantHybridRetriever,
    QdrantIndexer,
    _agentic_retrievers,
    _batch_get_all,
    _enhanced_retrievers,
    _indexers,
    _QdrantUnifiedAdapter,
    get_agentic_retriever,
    get_enhanced_retriever,
    get_indexer,
    get_qdrant_indexer,
)

# === 编排入口 ===
from src.pipeline.run import (
    _precision_re_search,
    batch_query,
    precision_query,
    query,
    stream_query,
)

# === 守卫逻辑（实时新闻 / 域守卫）===
from src.rag.guards import (
    _auto_route_collection,
    _ensure_answer_or_refuse,
    _format_today_news_answer,
    _guard_domain_mismatch,
    _query_realtime_web,
)

# === ReAct 循环 ===
from src.rag.react import (
    REACT_PROMPT,
    _parse_json_response,
    _summarize_docs,
    build_agentic_graph,
    create_agentic_app,
    node_agent_decision,
    node_react_exact_match,
    node_react_generate,
    node_react_graph_search,
    node_react_kb_stats,
    node_react_vector_search,
    node_react_web_search,
    route_react_agent,
)
from src.retrieval.hybrid import HybridRetriever  # 主 Hybrid：HybridRetriever(indexer)
from src.retrieval.indexer import Indexer
from src.retrieval.web_fallback import web_search_fallback
from src.state import RAGState

__all__ = [
    "InMemorySaver",
    "END",
    "StateGraph",
    "check_confidence",
    "generate_answer",
    "ENABLE_AGENTIC_RAG",
    "ENABLE_SELF_RAG_LOOP",
    "SELF_RAG_MAX_REGENERATE",
    "USE_LLM_PIPELINE_NODES",
    "performance_monitor",
    "trace_node",
    "_PIPELINE_NODE_MODE",
    "analyze_query",
    "build_graph",
    "check_facts",
    "create_app",
    "grade_documents",
    "node_analyze_query",
    "node_check_conflicts",
    "node_fact_check",
    "node_generate",
    "node_grade_docs",
    "node_human_review",
    "node_retrieve",
    "node_rewrite_query",
    "node_web_search",
    "resolve_conflicts",
    "route_after_fact_check",
    "route_after_grading",
    "route_after_grading_with_hitl",
    "_CACHE_LOCK",
    "_QDRANT_IMPORT_ERROR",
    "_QDRANT_IMPORT_OK",
    "_VECTOR_DB_CFG",
    "USE_QDRANT",
    "QdrantHybridRetriever",
    "QdrantIndexer",
    "_agentic_retrievers",
    "_batch_get_all",
    "_enhanced_retrievers",
    "_indexers",
    "_QdrantUnifiedAdapter",
    "get_agentic_retriever",
    "get_enhanced_retriever",
    "get_indexer",
    "get_qdrant_indexer",
    "_precision_re_search",
    "batch_query",
    "precision_query",
    "query",
    "stream_query",
    "_auto_route_collection",
    "_ensure_answer_or_refuse",
    "_format_today_news_answer",
    "_guard_domain_mismatch",
    "_query_realtime_web",
    "REACT_PROMPT",
    "_parse_json_response",
    "_summarize_docs",
    "build_agentic_graph",
    "create_agentic_app",
    "node_agent_decision",
    "node_react_exact_match",
    "node_react_generate",
    "node_react_graph_search",
    "node_react_kb_stats",
    "node_react_vector_search",
    "node_react_web_search",
    "route_react_agent",
    "HybridRetriever",
    "Indexer",
    "web_search_fallback",
    "RAGState",
]

# 库模块不配置 root logger，日志配置由入口（api.py / start_mcp_server.py / app.py）负责
log = get_logger("deeprag")
log.info(
    "[Graph] pipeline_nodes=%s self_rag_loop=%s max_regenerate=%s",
    _PIPELINE_NODE_MODE,
    ENABLE_SELF_RAG_LOOP,
    SELF_RAG_MAX_REGENERATE,
)


if __name__ == "__main__":
    import sys

    from src.logging_config import configure_logging

    configure_logging(logging.INFO)
    if len(sys.argv) < 3:
        print("Usage: python -m src.graph <docs_dir> <question>")
        print("  Indexes docs_dir and answers the question.")
        sys.exit(1)

    docs_dir = sys.argv[1]
    question = " ".join(sys.argv[2:])

    # 索引文档
    indexer = get_indexer("cli_kb")
    count = indexer.index_directory(docs_dir)
    print(f"Indexed {count} chunks from {docs_dir}")

    # 查询
    result = query(question, collection_name="cli_kb")
    print(f"\nQuestion: {question}")
    print(f"Answer:\n{result.get('answer', 'No answer')}")
    print(f"\nHallucination: {result.get('hallucination_score', 0):.2f}")
    print(f"Citations: {len(result.get('citations', []))}")
    print(f"Conflicts: {len(result.get('conflicts', []))}")
    print(f"History: {result.get('history', [])}")
