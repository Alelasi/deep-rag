"""L1 单元测试：引用片段定位、Web 证据校验闭环、RRF 统一融合与 ErrorBook 自动去重写入。"""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest

from src.agents.citation_extractor import extract_citations, locate_best_snippet
from src.agents.error_book import ErrorBook
from src.pipeline.build import _collect_evidence_docs, node_fact_check
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.qdrant_indexer import QdrantIndexer


pytestmark = pytest.mark.L1


def test_locate_best_snippet_anchors_matching_sentence():
    doc_text = (
        "第一章介绍系统安装和环境配置。"
        "核心参数说明：设备连续清扫续航为150分钟，充电时间约为4小时。"
        "第三章列出日常维护注意事项。"
    )
    snippet, start, end, score = locate_best_snippet("该设备续航为150分钟，充电约4小时。[1]", doc_text)
    assert "150分钟" in snippet
    assert start > 0 and end > start
    assert score > 0.2


def test_extract_citations_populates_char_offsets_for_markers():
    docs = [
        {
            "doc_id": "d1",
            "source": "manual.md",
            "page": 2,
            "relevance_score": 0.9,
            "content": "前置准备工作略。系统默认开启 RRF 融合排序与 BGE 重排。",
        }
    ]
    cites = extract_citations("系统开启了 RRF 融合排序与 BGE 重排 [1]。", docs, mode="marker")
    assert len(cites) == 1
    assert cites[0]["method"] == "marker"
    assert "RRF" in cites[0]["text"]
    assert cites[0]["char_start"] > 0
    assert cites[0]["char_end"] > cites[0]["char_start"]


def test_fact_check_includes_real_web_results(monkeypatch):
    captured = {}

    def fake_check_facts(answer, source_docs):
        captured["source_docs"] = source_docs
        return {"hallucination_score": 0.0, "passed": True, "confidence": 1.0, "reason": "ok", "unsupported_claims": []}

    monkeypatch.setattr("src.graph.check_facts", fake_check_facts)
    state = {
        "answer": "实测回答内容",
        "no_knowledge": False,
        "graded_docs": [{"doc_id": "kb1", "content": "旧知识", "source": "a.md", "grade": "irrelevant"}],
        "web_results": [
            {
                "doc_id": "web_1",
                "content": "官方公告确认新接口支持流式响应",
                "source": "https://example.com/news",
                "metadata": {"is_web": True, "is_mock": False},
            }
        ],
    }
    docs, _ = _collect_evidence_docs(state)
    assert len(docs) == 1 and docs[0]["source"] == "https://example.com/news"

    out = node_fact_check(state)
    assert out["fact_check_passed"] is True
    assert len(captured["source_docs"]) == 1
    assert captured["source_docs"][0]["doc_id"] == "web_1"


def test_hybrid_retriever_uses_shared_rrf():
    fake_indexer = MagicMock()
    retriever = HybridRetriever(fake_indexer)
    retriever._bm25_search = lambda q, top_k=16: [
        {"doc_id": "a", "content": "alpha", "source": "a.md", "page": 1},
        {"doc_id": "b", "content": "beta", "source": "b.md", "page": 1},
    ]
    retriever._vector_search = lambda q, top_k=16: [
        {"doc_id": "b", "content": "beta-v", "source": "b.md", "page": 1},
        {"doc_id": "c", "content": "gamma", "source": "c.md", "page": 1},
    ]
    res = retriever.retrieve("query", top_k=3)
    assert [d["doc_id"] for d in res] == ["b", "c", "a"]
    assert res[0]["content"] == "beta-v"


def test_error_book_record_deduplicates_by_question(tmp_path):
    store = tmp_path / "error_book.json"
    eb = ErrorBook(storage_path=str(store))
    eb.record("测试问题", "第一次回答", {"retrieved_docs": [], "fact_check_passed": False})
    eb.mark_corrected(eb.records[0]["id"], "标准修正")
    eb.record("测试问题", "第二次回答", {"retrieved_docs": [], "fact_check_passed": False})
    assert len(eb.records) == 1
    assert eb.records[0]["answer"] == "第二次回答"
    assert eb.records[0]["corrected"] is True
    assert eb.records[0]["correction"] == "标准修正"


def test_qdrant_incremental_writes_before_deleting_orphans_and_rolls_back(tmp_path, monkeypatch):
    from src.retrieval.incremental import IndexStats

    (tmp_path / "f_new.md").write_text("hi", encoding="utf-8")
    idx = QdrantIndexer.__new__(QdrantIndexer)
    events = []
    idx.retriever = MagicMock()
    idx._target_collection = lambda: "test_col"
    idx._list_files = lambda p: [tmp_path / "f_new.md"]
    idx._delete_points = lambda pids: events.append(("delete", list(pids))) or len(pids)
    idx._collect_chunks_ex = lambda changed, path, max_workers: (
        [{"doc_id": "f_new.md:0", "source": "f_new.md", "content": "hi", "page": 1}],
        0,
    )
    monkeypatch.setattr(
        "src.retrieval.qdrant_indexer.scan_existing",
        lambda client, col: {
            "f_new.md": {
                "content_hash": "old_hash",
                "chunk_count": 3,
                "doc_ids": ["f_new.md:0", "f_new.md:1", "f_new.md:2"],
                "point_id_by_doc": {"f_new.md:2": 999},
            },
        },
    )
    monkeypatch.setattr(
        "src.retrieval.qdrant_indexer.file_fingerprint",
        lambda fp: ("new_hash", 1.0),
    )

    def failing_add(chunks, batch_size=100):
        events.append(("add", [c["doc_id"] for c in chunks]))
        raise RuntimeError("simulated qdrant error")

    idx._add_chunks = failing_add

    with pytest.raises(RuntimeError, match="simulated qdrant error"):
        idx._run_incremental(tmp_path, IndexStats(), batch_size=10, max_workers=1)

    assert len(events) == 1
    assert events[0][0] == "add"
    # 新块写入失败时绝不能提前删掉旧孤儿点
    assert all(e[0] != "delete" for e in events)


def test_collection_router_preserves_custom_collections_and_blocks_cross_domain():
    from src.retrieval.collection_router import collection_conflicts_with_query

    # 自定义/测试集合不得被强行劫持
    conflict, _, _ = collection_conflicts_with_query("什么是 Agentic RAG", "test_agentic")
    assert conflict is False

    # 跨领域明确冲突（人格心理题误用论文库）仍须触发阻断改路
    conflict_cross, _, suggested = collection_conflicts_with_query("INTJ 的主导功能是什么", "proj_thesis")
    assert conflict_cross is True
    assert suggested in ("general_kb", "proj_psychology")


def test_stream_empty_chunks_falls_back_without_blank_answer(monkeypatch):
    from types import SimpleNamespace
    from src.agents.generator import generate_answer_stream

    class EmptyStreamLLM:
        def stream(self, _messages):
            yield SimpleNamespace(content="", additional_kwargs={})

        def invoke(self, _messages):
            return SimpleNamespace(content="", additional_kwargs={})

    monkeypatch.setattr("src.agents.generator.get_llm", lambda **kwargs: EmptyStreamLLM())
    docs = [
        {
            "doc_id": "d1",
            "source": "mbti.md",
            "page": 1,
            "relevance_score": 0.9,
            "content": "INTJ 的主导功能是内倾直觉 Ni，常见误区是把刻板冷漠等同于 Ni。",
        }
    ]
    out = "".join(generate_answer_stream("主导功能有哪些常见误区？", docs))
    assert out.strip() != ""
    assert "mbti.md" in out or "主导功能" in out


def test_generate_answer_empty_response_falls_back_to_offline(monkeypatch):
    from types import SimpleNamespace
    from src.agents.generator import generate_answer

    class EmptyInvokeLLM:
        def invoke(self, _messages):
            return SimpleNamespace(content="", additional_kwargs={})

    monkeypatch.setattr("src.agents.generator.get_llm", lambda **kwargs: EmptyInvokeLLM())
    docs = [
        {
            "doc_id": "d1",
            "source": "mbti.md",
            "page": 1,
            "relevance_score": 0.9,
            "content": "INTJ 的主导功能是 Ni，辅助功能是 Te。",
        }
    ]
    res = generate_answer("INTJ 主导功能是什么？", docs, force_regenerate=True)
    assert res["answer"].strip() != ""
    assert res.get("degraded") is True
    assert "模型未返回有效内容" not in res["answer"]
