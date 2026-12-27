# -*- coding: utf-8 -*-
"""L1 离线单元测试 — 覆盖剩余 0% 与低覆盖核心运行时/UI/检索/Agent 模块（纯 mock、禁网）。

覆盖模块：
- src/agents/dual_agent.py
- src/retrieval/hybrid_retriever.py
- src/retrieval/unified_retriever.py
- src/retrieval/qdrant_hybrid.py
- src/retrieval/agentic_tools.py
- src/retrieval/agent_router.py
- src/retrieval/cache.py
- src/pipeline/query_runner.py
- src/rag/react.py
- src/llm/ollama_helper.py
- src/ui/config_persistence.py
- src/ui/user_history.py
- src/ui/evaluation_engine.py
- src/ui/vector_db_manager.py
"""
from __future__ import annotations

import io
import json
import sqlite3
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.L1


# ---------------------------------------------------------------------------
# 1. DualAgent
# ---------------------------------------------------------------------------
class TestDualAgent:
    def test_build_context_and_local_conflict_check(self, monkeypatch):
        import src.agents.dual_agent as da

        docs = [
            {
                "source": "a.md",
                "page": 1,
                "content": "准确率90%，由 Alpha 组件驱动",
                "relevance_score": 0.9,
            },
            {
                "source": "b.md",
                "page": 2,
                "content": "召回率80%",
                "relevance_score": 0.5,
            },
        ]
        # 强制跳过压缩器以覆盖截断降级分支
        monkeypatch.setattr(
            "src.llm.prompt_compressor.get_compressor",
            lambda: (_ for _ in ()).throw(RuntimeError("off")),
        )
        ctx = da._build_context("测试", docs, max_docs=2)
        assert "a.md" in ctx and "b.md" in ctx

        # 一致
        agree = da._local_conflict_check(
            "q", "系统使用 Qdrant 检索", "系统使用 Qdrant 检索"
        )
        assert agree["verdict"] == "agree" and agree["recommendation"] == "merge"

        # 矛盾：数字 + 长度 + 肯定/否定 + 英文实体
        c = da._local_conflict_check(
            "q",
            "Alpha 系统不是基于 10 节点架构运行。",
            "Beta Gamma 集群是 200 节点并支持高可用扩展非常长的说明文本" * 5,
        )
        assert c["verdict"] == "partial" and c["recommendation"] == "show_both"
        assert len(c["conflict_points"]) >= 2

    def test_dual_compare_merge_arbitrate_sc_and_precision(self, monkeypatch):
        import src.agents.dual_agent as da

        class _FakeLLM:
            def __init__(self, content: str, fail: bool = False):
                self.content = content
                self.fail = fail

            def invoke(self, _msgs):
                if self.fail:
                    raise RuntimeError("llm down")
                return SimpleNamespace(content=self.content)

        docs = [
            {
                "doc_id": "d1",
                "source": "s1.md",
                "page": 1,
                "content": "证据内容 s1.md",
                "relevance_score": 0.9,
            }
        ]

        # 无文档早退
        empty = da.precision_generate("q", [], use_a2a=False)
        assert empty["verdict"] == "no_docs"

        # 标准双 Agent + fast_mode agree
        monkeypatch.setattr(
            da, "_get_llm_for_model", lambda *_a, **_k: _FakeLLM("同一答案 s1.md")
        )
        res_fast = da.precision_generate("q", docs, fast_mode=True, use_a2a=False)
        assert res_fast["verdict"] == "agree" and res_fast["citations"]

        # Self-Consistency + show_both
        monkeypatch.setattr(
            da,
            "self_consistency_generate",
            lambda *_a, **_k: {
                "answer": "Alpha 10 不是",
                "samples": [{}],
                "vote_counts": {},
                "consistency": 1.0,
                "total_samples": 2,
                "winning_votes": 2,
            },
        )
        monkeypatch.setattr(
            da,
            "_local_conflict_check",
            lambda *_a: {
                "verdict": "partial",
                "conflict_points": ["差异"],
                "recommendation": "show_both",
            },
        )
        res_sc = da.precision_generate(
            "q", docs, use_self_consistency=True, sc_samples=2, use_a2a=False
        )
        assert res_sc["show_both"] is True and "Agent A" in res_sc["answer"]

        # 真实 self_consistency_generate 投票
        monkeypatch.undo()
        monkeypatch.setattr(
            da, "_get_llm_for_model", lambda *_a, **_k: _FakeLLM("共识结论文本")
        )
        sc = da.self_consistency_generate("q", docs, n_samples=2)
        assert sc["consistency"] == 1.0 and sc["winning_votes"] == 2

        # LLM compare + merge + arbitrate + re_search 分支
        monkeypatch.setattr(
            "src.llm.constrained_decoder.get_structured_llm",
            lambda *_a, **_k: SimpleNamespace(
                invoke=lambda _m: {
                    "verdict": "conflict",
                    "conflict_points": ["p1"],
                    "recommendation": "re_search",
                }
            ),
        )
        res_rs = da.precision_generate(
            "q",
            docs,
            fast_mode=False,
            show_both_on_conflict=False,
            use_a2a=False,
            re_search_fn=lambda _q, _cp: [
                {"doc_id": "d2", "source": "s2.md", "page": 1, "content": "新证据"}
            ],
        )
        assert res_rs["re_searched"] is True

        # merge / prefer_a / prefer_b / 失败降级
        monkeypatch.setattr(
            da, "_get_llm_for_model", lambda *_a, **_k: _FakeLLM("x", fail=True)
        )
        assert da.merge_answers("q", "短", "更长的答案", docs) == "更长的答案"
        assert da.arbitrate_answer("q", "A答", "B答", ["c"], docs) == "A答"
        assert da.compare_answers("q", "A", "B", docs)["verdict"] in (
            "agree",
            "conflict",
        )

        for rec, expect_fn in [
            ("merge", lambda r: r["answer"]),
            ("prefer_a", lambda r: r["answer"] == "A答"),
            ("prefer_b", lambda r: r["answer"] == "B答"),
        ]:
            monkeypatch.setattr(
                da,
                "dual_generate",
                lambda *_a, **_k: {
                    "answer_a": "A答",
                    "answer_b": "B答",
                    "elapsed_a": 0.1,
                    "elapsed_b": 0.1,
                    "strategy_a": "direct",
                    "strategy_b": "analytical",
                },
            )
            monkeypatch.setattr(
                da,
                "compare_answers",
                lambda *_a, _rec=rec, **_k: {
                    "verdict": "partial",
                    "conflict_points": ["x"],
                    "recommendation": _rec,
                },
            )
            out = da.precision_generate(
                "q", docs, fast_mode=False, show_both_on_conflict=False, use_a2a=False
            )
            assert expect_fn(out)


# ---------------------------------------------------------------------------
# 2. ParallelHybridRetriever / UnifiedRetriever / QdrantHybridRetriever
# ---------------------------------------------------------------------------
class TestRetrieversSuite:
    def test_parallel_hybrid_retriever_search_and_chroma_fallback(self):
        from src.retrieval.hybrid_retriever import ParallelHybridRetriever

        bm25 = MagicMock()
        bm25.search.return_value = [
            {"doc_id": "d1", "content": "bm25命中", "source": "a.md", "page": 1},
            {"doc_id": "d2", "content": "仅bm25", "source": "b.md", "page": 1},
        ]
        # 分支 1：有 search() 方法
        vec = MagicMock()
        vec.search.return_value = [
            {"doc_id": "d1", "content": "vec命中", "source": "a.md", "page": 1}
        ]
        r = ParallelHybridRetriever(bm25, vec)
        out = r.search("测试", top_k=2)
        assert (
            out[0]["doc_id"] == "d1"
            and out[0]["bm25_rank"] == 1
            and out[0]["vector_rank"] == 1
        )

        # 分支 2：无 search() -> 回落 get_all_collections + _get_embedder
        col = MagicMock()
        col.count.return_value = 1
        col.query.return_value = {
            "ids": [["d3"]],
            "documents": [["chroma doc"]],
            "metadatas": [[{"source": "c.md", "page": 2}]],
            "distances": [[0.2]],
        }
        vec_old = MagicMock(spec=["get_all_collections", "_get_embedder"])
        vec_old.get_all_collections.return_value = [col]
        emb = MagicMock()
        emb.encode.return_value = MagicMock(tolist=lambda: [[0.1, 0.2]])
        vec_old._get_embedder.return_value = emb
        r2 = ParallelHybridRetriever(bm25, vec_old)
        out2 = r2.search("q", top_k=3)
        assert any(d["doc_id"] == "d3" for d in out2)

        # 异常处理
        bm25.search.side_effect = RuntimeError("bm25 fail")
        assert r._bm25_search("q") == []

    def test_unified_retriever_modes_and_stats(self, monkeypatch):
        import src.retrieval.unified_retriever as ur

        fake_har = MagicMock()
        fake_har.collection = MagicMock(count=lambda: 42)
        fake_har.retrieve_with_explanation.return_value = {
            "results": [{"source": "a.md", "page": 1, "similarity": 0.8}],
            "confidence": "high",
            "explanation": "ok",
        }

        # expanded 会按同义词生成最多 5 个子查询，用函数按查询返回而非固定 2 项列表
        def _fake_retrieve(q, top_k=2):
            if "加速" in q:
                return (
                    [
                        {"source": "a.md", "page": 1, "similarity": 0.85},
                        {"source": "b.md", "page": 2, "similarity": 0.55},
                    ],
                    "high",
                )
            return ([{"source": "a.md", "page": 1, "similarity": 0.6}], "medium")

        fake_har.retrieve.side_effect = _fake_retrieve
        monkeypatch.setattr(ur, "HallucinationAwareRetriever", lambda **_k: fake_har)

        u = ur.UnifiedRetriever(collection_name="c", enable_query_optimization=True)
        smart = u.search("RAG", top_k=2, mode="smart")
        assert "optimized_query" in smart and smart["confidence"] == "high"

        simple = u.search("RAG", top_k=2, mode="simple")
        assert "optimized_query" not in simple

        expanded = u.search("优化 方案", top_k=2, mode="expanded")
        assert expanded["results"][0]["similarity"] == 0.85
        assert u._compute_confidence([]) == "no_results"
        assert u._compute_confidence([{"similarity": 0.4}]) == "very_low"
        assert u.get_stats()["total_docs"] == 42
        assert len(u.batch_search(["q1", "q2"])) == 2

    def test_qdrant_hybrid_retriever_all_bm25_forms(self):
        from src.retrieval.qdrant_hybrid import QdrantHybridRetriever

        indexer = MagicMock()
        emb = MagicMock()
        emb.encode.return_value = MagicMock(tolist=lambda: [[0.1, 0.2]])
        indexer._get_embedder.return_value = emb
        indexer.retriever.search.return_value = [
            {
                "doc_id": "v1",
                "content": "向量文档",
                "source": "v.md",
                "page": 1,
                "_score": 0.8,
                "_vector_distance": 0.2,
                "metadata": {"file_page": 3},
            },
        ]
        indexer.get_bm25.return_value = (None, None)

        # 1) 无 BM25 -> 纯向量
        qh0 = QdrantHybridRetriever(indexer)
        out0 = qh0.search("q", top_k=2)
        assert out0[0]["doc_id"] == "v1" and out0[0]["metadata"]["file_page"] == 3

        # 2) BM25Retriever 形态
        bm25_ret = MagicMock()
        bm25_ret.search.return_value = [
            {
                "doc_id": "b1",
                "content": "BM25文档",
                "source": "b.md",
                "page": 1,
                "similarity": 0.9,
            }
        ]
        qh1 = QdrantHybridRetriever(indexer, bm25=bm25_ret)
        out1 = qh1.retrieve("q", top_k=3)
        assert {d["doc_id"] for d in out1} == {"v1", "b1"}

        # 3) 裸 BM25Okapi 二元组且全非正分 -> 触发小语料负分回落
        raw_bm25 = MagicMock(spec=["get_scores"])
        raw_bm25.get_scores.return_value = [-0.8, -0.5]
        raw_docs = [
            {"doc_id": "r1", "content": "d1", "source": "r1.md", "page": 1},
            {"doc_id": "r2", "content": "d2", "source": "r2.md", "page": 1},
        ]
        qh2 = QdrantHybridRetriever(indexer, bm25=(raw_bm25, raw_docs))
        out2 = qh2._bm25_search("q", top_k=2)
        assert [d["doc_id"] for d in out2] == ["r2", "r1"]

        # 4) 裸 BM25Okapi + 独立 bm25_docs + 向量异常兜底
        raw_bm25.get_scores.return_value = [1.5, 0.2]
        indexer.retriever.search.side_effect = RuntimeError("qdrant down")
        qh3 = QdrantHybridRetriever(indexer, bm25=raw_bm25, bm25_docs=raw_docs)
        out3 = qh3.retrieve("q", top_k=2)
        assert out3[0]["doc_id"] == "r1"


# ---------------------------------------------------------------------------
# 3. AgenticTools & AgentRouter & Cache
# ---------------------------------------------------------------------------
class TestToolsRouterAndCache:
    def test_exact_match_graph_kbstats_and_toolbox(self, tmp_path, monkeypatch):
        from src.retrieval.agentic_tools import (
            AgenticRAGToolbox,
            ExactMatchTool,
            GraphSearchTool,
            KBStatsTool,
            VectorSearchTool,
        )

        # ExactMatchTool SQLite 精确命中
        db_file = tmp_path / "k.db"
        ex = ExactMatchTool(str(db_file))
        with sqlite3.connect(str(db_file)) as conn:
            conn.execute(
                "INSERT INTO documents (id, content, source, metadata) VALUES (?, ?, ?, ?)",
                ("DOC-001", "精准内容", "sqlite.md", json.dumps({"tag": "x"})),
            )
            conn.commit()
        assert ex.search("查无ID") == []
        hits = ex.search("帮我查 DOC-001 的内容")
        assert len(hits) == 1 and hits[0]["content"] == "精准内容"

        # GraphSearchTool 出入边检索（networkx 为可选传递依赖，缺装时跳过该子段）
        try:
            import networkx  # noqa: F401
        except ImportError:
            networkx_ok = False
        else:
            networkx_ok = True
        if networkx_ok:
            gp = tmp_path / "g.pkl"
            gt = GraphSearchTool(str(gp))
            gt.add_relation("DeepRAG", "Qdrant", "依赖")
            gt.add_relation("API", "DeepRAG", "调用")
            g_hits = gt.search("DeepRAG 依赖谁")
            assert len(g_hits) == 2
            assert {h["metadata"]["direction"] for h in g_hits} == {"out", "in"}

        # KBStatsTool（隔离 Chroma HttpClient 与 DOCS_DIR，避免无超时探测 localhost:8000）
        monkeypatch.setattr(
            "src.config.get_chroma_client",
            lambda: SimpleNamespace(list_collections=lambda: []),
        )
        monkeypatch.setattr("src.config.DOCS_DIR", tmp_path)
        stats_doc = KBStatsTool().search("stats")
        assert len(stats_doc) == 1 and "Embedding 模型" in stats_doc[0]["page_content"]

        # Toolbox
        tb = AgenticRAGToolbox()
        vr = MagicMock()
        vr.retrieve.return_value = [{"content": "v"}]
        tb.register_tool("vector_search", VectorSearchTool(vr))
        assert tb.execute_tool("vector_search", "q", top_k=1) == [{"content": "v"}]
        with pytest.raises(ValueError, match="Tool not found"):
            tb.execute_tool("missing", "q")

    def test_routers_and_agentic_retriever(self):
        from src.retrieval.agent_router import (
            AgenticRetriever,
            BaseRouter,
            LLMRouter,
            RuleBasedRouter,
        )
        from src.retrieval.agentic_tools import AgenticRAGToolbox

        with pytest.raises(NotImplementedError):
            BaseRouter().route("q")

        rr = RuleBasedRouter()
        assert rr.route("查用户ID: 12345") == "exact_match"
        assert rr.route("A和B的关系是什么") == "graph_search"
        assert rr.route("2026最新进展") == "web_search"
        assert rr.route("解释向量检索") == "vector_search"

        tb = AgenticRAGToolbox()
        tool = MagicMock()
        tool.get_description.return_value = "desc"
        tool.search.return_value = [{"content": "ok"}]
        tb.register_tool("vector_search", tool)
        tb.register_tool("exact_match", tool)

        lr_ok = LLMRouter(
            SimpleNamespace(invoke=lambda _p: SimpleNamespace(content="exact_match")),
            tb,
        )
        assert lr_ok.route("q") == "exact_match"

        lr_bad = LLMRouter(lambda _p: (_ for _ in ()).throw(RuntimeError("err")), tb)
        assert lr_bad.route("q") == "vector_search"

        ar = AgenticRetriever(tb, rr)
        pack = ar.retrieve_with_decision("q", top_k=2)
        assert pack["tool"] == "vector_search" and pack["documents"] == [
            {"content": "ok"}
        ]

    def test_ttl_cache_disk_cache_and_invalidation(self, monkeypatch, tmp_path):
        import src.retrieval.cache as cache

        # 隔离磁盘缓存目录到 tmp_path
        monkeypatch.setattr(cache, "CACHE_DIR", tmp_path)
        cache._doc_cache.clear()
        cache._bm25_cache.clear()

        tc = cache.TTLCache(ttl=1, max_size=2, lru=True)
        tc.set("k1", "v1")
        tc.set("k2", "v2")
        assert tc.get("k1") == "v1"  # touch k1，k2 变最旧
        tc.set("k3", "v3")
        assert tc.contains("k2") is False and tc.get("k3") == "v3"
        assert len(tc) == 2

        # 磁盘 + 内存 doc/bm25 缓存命中与失效
        monkeypatch.setattr(cache, "_DOC_CACHE_INMEM", True)
        monkeypatch.setattr(cache, "_FTS5_ENABLED", False)
        monkeypatch.setattr(cache, "_ALLOW_LEGACY_BM25", True)
        calls = {"doc": 0, "bm25": 0}

        def fetch():
            calls["doc"] += 1
            return [{"content": "doc1"}]

        def build():
            calls["bm25"] += 1
            return {"bm25_obj": 1}

        d1 = cache.get_cached_documents("unit_tmp_col", fetch)
        cache._doc_cache.clear()  # 强制走磁盘反序列化命中
        d2 = cache.get_cached_documents("unit_tmp_col", fetch)
        assert d1 == d2 and calls["doc"] == 1

        b1 = cache.get_cached_bm25("unit_tmp_col", build)
        cache._bm25_cache.clear()
        b2 = cache.get_cached_bm25("unit_tmp_col", build)
        assert b1 == b2 and calls["bm25"] == 1

        k = cache.make_llm_cache_key("q", "ctx", "m")
        cache.set_cached_llm_response(k, "resp")
        assert cache.get_cached_llm_response(k) == "resp"

        cache.invalidate_collection("unit_tmp_col")
        assert "unit_tmp_col" not in cache._doc_cache


# ---------------------------------------------------------------------------
# 4. QueryRunner / ReAct / OllamaHelper
# ---------------------------------------------------------------------------
class TestRunnerReactAndOllama:
    def test_query_runner_stream_nonstream_and_errors(self, monkeypatch, tmp_path):
        import src.pipeline.query_runner as qr

        # 1) 非法 req JSON -> stdout error
        bad_req = tmp_path / "bad.json"
        bad_req.write_text("{broken", encoding="utf-8")
        monkeypatch.setattr(sys, "argv", ["query_runner", "--req", str(bad_req)])
        buf_err = io.StringIO()
        monkeypatch.setattr(sys, "stdout", buf_err)
        qr.main()
        assert json.loads(buf_err.getvalue().strip())["type"] == "error"

        # 2) stream=True 与 stream=False（TextIOWrapper 退出后会 close 底层 buffer，改用不可关闭包装保留字节）
        class _KeepOpenBytesIO(io.BytesIO):
            def close(self):
                pass

        req_file = tmp_path / "req.json"
        req_file.write_text(
            json.dumps({"question": "hi", "collection_name": "c", "stream": True}),
            encoding="utf-8",
        )
        monkeypatch.setattr(sys, "argv", ["query_runner", "--req", str(req_file)])
        raw_buf = _KeepOpenBytesIO()
        fake_stdout = SimpleNamespace(
            buffer=raw_buf, flush=lambda: None, write=lambda _s: 0
        )
        monkeypatch.setattr(sys, "stdout", fake_stdout)
        monkeypatch.setattr(
            "src.graph.stream_query",
            lambda *_a, **_k: iter(
                [
                    {"type": "token", "content": "你"},
                    {"type": "metadata", "state": {"answer": "你好"}},
                ]
            ),
        )
        qr.main()
        lines = [
            json.loads(ln)
            for ln in raw_buf.getvalue().decode("utf-8").splitlines()
            if ln.strip()
        ]
        assert lines[0] == {"type": "token", "content": "你"}
        assert lines[1]["type"] == "metadata"

        req_file.write_text(
            json.dumps({"question": "hi", "stream": False}), encoding="utf-8"
        )
        raw_buf2 = _KeepOpenBytesIO()
        monkeypatch.setattr(
            sys,
            "stdout",
            SimpleNamespace(buffer=raw_buf2, flush=lambda: None, write=lambda _s: 0),
        )
        monkeypatch.setattr("src.graph.query", lambda *_a, **_k: {"answer": "sync"})
        qr.main()
        assert (
            json.loads(raw_buf2.getvalue().decode("utf-8").strip())["state"]["answer"]
            == "sync"
        )

    def test_react_nodes_and_routing(self, monkeypatch):
        import src.rag.react as rx

        assert rx._summarize_docs([]) == "（暂无文档）"
        assert "a.md" in rx._summarize_docs([{"source": "a.md", "content": "内容"}])
        assert (
            rx._parse_json_response('text {"action":"web_search"} tail')["action"]
            == "web_search"
        )
        assert rx._parse_json_response("not json")["reason"] == "parse_error"

        # 首轮 0 文档强制 vector_search；向量后仍 0 文档强制 web_search
        d1 = rx.node_agent_decision(
            {
                "question": "q",
                "retrieved_docs": [],
                "used_tools": [],
                "retrieval_round": 0,
            }
        )
        assert d1["next_action"] == "vector_search"
        d2 = rx.node_agent_decision(
            {
                "question": "q",
                "retrieved_docs": [],
                "used_tools": ["vector_search"],
                "retrieval_round": 1,
            }
        )
        assert d2["next_action"] == "web_search"

        # 无 LLM 且有文档 -> generate
        monkeypatch.setattr("src.config.get_llm_with_fallback", lambda: None)
        d3 = rx.node_agent_decision(
            {
                "question": "q",
                "retrieved_docs": [{"content": "x"}],
                "used_tools": ["vector_search"],
                "retrieval_round": 1,
            }
        )
        assert d3["next_action"] == "generate"

        # 路由上限强制 generate，非法工具强制 generate
        assert (
            rx.route_react_agent(
                {"next_action": "web_search", "retrieval_round": 3, "max_retries": 3}
            )
            == "generate"
        )
        assert (
            rx.route_react_agent(
                {"next_action": "bad_tool", "retrieval_round": 0, "max_retries": 3}
            )
            == "generate"
        )
        assert (
            rx.route_react_agent(
                {"next_action": "kb_stats", "retrieval_round": 0, "max_retries": 3}
            )
            == "kb_stats"
        )

        # kb_stats 节点（兼容 dict 返回，已修 AttributeError）
        monkeypatch.setattr(
            "src.retrieval.agentic_tools.KBStatsTool.search",
            lambda _self, _q: [
                {"page_content": "统计文本", "metadata": {"source": "系统"}}
            ],
        )
        ks = rx.node_react_kb_stats(
            {"question": "统计", "retrieved_docs": [], "used_tools": [], "history": []}
        )
        assert ks["retrieved_docs"][0]["content"] == "统计文本"

        # generate 节点带 prior_context
        monkeypatch.setattr(
            "src.graph.generate_answer",
            lambda *_a, **_k: {
                "answer": "答",
                "citations": [],
                "hallucination_score": 0.1,
            },
        )
        gen = rx.node_react_generate(
            {
                "question": "q",
                "retrieved_docs": [{"content": "x", "source": "a.md"}],
                "prior_context": "已确认事实",
                "history": [],
            }
        )
        assert gen["answer"] == "答" and "[prior_context]" in gen["history"][-1]

    def test_ollama_helper_mocked(self, monkeypatch):
        import urllib.request

        import src.llm.ollama_helper as oh

        oh.set_think_mode(True)
        assert oh.get_think_mode() is True
        oh.set_think_mode(False)

        captured = {}

        class _Resp:
            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self):
                return json.dumps(
                    {"message": {"content": "最终答案", "thinking": "思考过程"}}
                ).encode("utf-8")

        def fake_urlopen(req, timeout=60):
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return _Resp()

        monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
        content, thinking = oh.ollama_chat(
            [{"role": "user", "content": "hi"}], model="qwen3:4b", think=True
        )
        assert (
            content == "最终答案"
            and thinking == "思考过程"
            and captured["body"]["think"] is True
        )

        # 非 qwen3 强制关 think
        oh.ollama_chat(
            [{"role": "user", "content": "hi"}], model="llama3:8b", think=True
        )
        assert captured["body"]["think"] is False

        # 回退 langchain
        monkeypatch.setattr("src.config.LLM_BACKEND", "zhipu")
        res = oh.ollama_chat_or_fallback(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}],
            model="qwen3:4b",
            llm=SimpleNamespace(
                invoke=lambda _m: SimpleNamespace(content="fallback_ok")
            ),
        )
        assert res == "fallback_ok"


# ---------------------------------------------------------------------------
# 5. UI Helpers（config_persistence / user_history / evaluation_engine / vector_db_manager）
# ---------------------------------------------------------------------------
class TestUIModules:
    def test_config_persistence_and_user_history(self, monkeypatch, tmp_path):
        import src.ui.config_persistence as cp
        import src.ui.user_history as uh

        env_file = tmp_path / ".env"
        monkeypatch.setattr(cp, "_get_env_path", lambda: env_file)
        assert cp.load_env_dict() == {}
        cp.save_to_env({"TEST_UNIT_KEY_123": "abc", "TEST_UNIT_KEY_456": "xyz"})
        loaded = cp.load_env_dict()
        assert loaded["TEST_UNIT_KEY_123"] == "abc"
        assert cp.get_env_value("TEST_UNIT_KEY_123") == "abc"
        monkeypatch.delenv("TEST_UNIT_KEY_123", raising=False)
        monkeypatch.delenv("TEST_UNIT_KEY_456", raising=False)

        monkeypatch.setattr(uh, "HISTORY_DIR", tmp_path / "hist")
        assert uh.load("u1") == [] and uh.stats("u1") == {"total": 0, "user": "u1"}
        uh.add(
            "u1",
            "什么是RAG",
            "检索增强生成",
            mode="enhanced",
            timestamp="2026-12-19T10:00:00",
        )
        uh.add(
            "u1",
            "什么是Qdrant",
            "向量库",
            mode="enhanced",
            timestamp="2026-12-19T10:01:00",
        )
        assert uh.stats("u1")["total"] == 2
        assert uh.load("u1", limit=1)[0]["question"] == "什么是Qdrant"
        assert len(uh.search("u1", "rag")) == 1
        assert len(uh.search("u1", "")) == 2

    def test_evaluation_engine_and_vector_db_manager(self, monkeypatch):
        import src.ui.vector_db_manager as vdb
        from src.ui.evaluation_engine import EvaluationEngine

        eng = EvaluationEngine()
        out = eng.evaluate(
            state={
                "graded_docs": [{"grade": "relevant"}],
                "hallucination_score": 0.1,
                "citations": [{"source": "a.md"}],
                "conflicts": [],
                "fact_check_passed": True,
                "fact_check_confidence": 0.9,
            },
            response_time=1.5,
            question="什么是RAG",
            answer="RAG是检索增强生成",
            contexts=["RAG是检索增强生成技术"],
        )
        assert 0 <= out["overall_score"] <= 100
        assert out["metrics"]["response_time"] == 1.0
        assert out["metrics"]["fact_check_passed"] == 1.0
        assert "weights" in eng.get_metric_info()

        # 未校验区分
        out_uncheck = eng.evaluate({"fact_check_confidence": 0.0}, response_time=12.0)
        assert out_uncheck["metrics"]["fact_check_note"] == "unchecked"
        assert out_uncheck["metrics"]["response_time"] == 0.0

        # vector_db_manager 全 mock（Qdrant 成功 + 回退 Chroma）
        fake_q = MagicMock()
        fake_q.count.return_value = 99
        fake_col = SimpleNamespace(name="demo_kb")
        fake_q.client.get_collections.return_value = SimpleNamespace(
            collections=[fake_col]
        )
        fake_q.client.get_collection.return_value = SimpleNamespace(points_count=10)
        fake_pt = SimpleNamespace(
            id="1",
            payload={
                "doc_id": "d1",
                "content": "你好世界",
                "source": "a.md",
                "schema_v": 2,
            },
        )
        fake_q.client.scroll.return_value = ([fake_pt], None)
        monkeypatch.setattr(vdb, "_get_qdrant_client", lambda: fake_q)

        assert vdb.get_db_info()["total_docs"] == 99
        assert vdb.list_collections()[0]["name"] == "demo_kb"
        assert vdb.get_collection_docs("demo_kb")[0]["id"] == "d1"
        st = vdb.collection_stats("demo_kb")
        assert (
            st["backend"] == "qdrant"
            and st["schema_current"] == 1
            and st["schema_legacy"] == 0
        )
        assert vdb.delete_collection("demo_kb") is True

        # Qdrant 故障回退 Chroma
        monkeypatch.setattr(
            vdb,
            "_get_qdrant_client",
            lambda: (_ for _ in ()).throw(RuntimeError("no qdrant")),
        )
        chroma_col = MagicMock()
        chroma_col.name = "c1"
        chroma_col.count.return_value = 3
        chroma_col.get.return_value = {
            "ids": ["i1"],
            "documents": ["txt"],
            "metadatas": [{"source": "s.md", "schema_v": 1}],
        }
        chroma = MagicMock()
        chroma.list_collections.return_value = [chroma_col]
        chroma.get_collection.return_value = chroma_col
        monkeypatch.setattr(vdb, "_get_chroma_client", lambda: chroma)

        assert vdb.get_db_info()["total_docs"] == 3
        assert vdb.list_collections()[0]["count"] == 3
        st_c = vdb.collection_stats("proj_test")
        assert (
            st_c["backend"] == "chroma"
            and st_c["schema_legacy"] == 1
            and st_c["write_protected"] is True
        )
        assert vdb.delete_document("c1", "i1") is True
        assert vdb.reindex_collection("c1") is True
