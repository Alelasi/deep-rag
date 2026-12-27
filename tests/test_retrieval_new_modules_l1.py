# -*- coding: utf-8 -*-
"""L1 离线单测：覆盖 2026-12-26 新增检索三模块（term_protection / fts5_bm25 / http_embedder）。"""
from __future__ import annotations

import io
import json
import urllib.request

import numpy as np
import pytest

pytestmark = pytest.mark.L1


def test_term_protection_boundary_and_case(monkeypatch):
    from src.retrieval import term_protection as tp

    monkeypatch.setenv("TERM_PROTECTION", "1")
    monkeypatch.setenv("TERM_PROTECTION_STRICT", "1")

    assert tp.query_terms("ReAct 与 fact_check 对比") == ["ReAct", "fact_check"]
    # 区分大小写：JS 小写 react 不应误命中 ReAct 保护
    assert tp.query_terms("react hooks usage") == []
    # 词边界：避免 ReactOS / factorial / mod_rewrite 同形噪声
    assert (
        tp.matched_terms("ReAct fact_check RRF", "ReactOS factorial mod_rewrite") == []
    )
    assert tp.matched_terms("ReAct fact_check RRF", "使用 ReAct 与 RRF 融合") == [
        "ReAct",
        "RRF",
    ]
    assert tp.boost_score("ReAct 原理", "ReAct 交替推理", 1.0) > 1.0

    # 关闭总开关时退化为透传
    monkeypatch.setenv("TERM_PROTECTION", "0")
    assert tp.enabled() is False
    assert tp.strict_enabled() is False
    assert tp.boost_score("ReAct 原理", "ReAct 交替推理", 1.0) == 1.0


def test_term_protection_strict_priority(monkeypatch):
    from src.retrieval import term_protection as tp

    monkeypatch.setenv("TERM_PROTECTION", "1")
    monkeypatch.setenv("TERM_PROTECTION_STRICT", "1")
    ranked = [("noise", 0.9, ()), ("hit1", 0.5, ()), ("hit2", 0.4, ())]
    texts = {
        "noise": "ReactOS system overview",
        "hit1": "ReAct agent loop",
        "hit2": "ReAct with RRF",
    }
    # min_exact=3 时仅命中 2 条，不触发严格前置
    assert [
        x[0] for x in tp.strict_priority("ReAct RRF", ranked, texts.get, min_exact=3)
    ] == [
        "noise",
        "hit1",
        "hit2",
    ]
    # min_exact=2 时按命中专名数降序前置，且保留广度候选
    assert [
        x[0] for x in tp.strict_priority("ReAct RRF", ranked, texts.get, min_exact=2)
    ] == [
        "hit2",
        "hit1",
        "noise",
    ]


def test_fts5_bm25_build_search_and_missing(tmp_path, monkeypatch):
    from src.retrieval import fts5_bm25 as fb

    monkeypatch.setenv("TERM_PROTECTION", "1")
    missing = tmp_path / "absent.sqlite3"
    with pytest.raises(FileNotFoundError):
        fb.FTS5BM25Retriever(missing)

    db_path = tmp_path / "fts5_unit.sqlite3"
    docs = [
        {
            "doc_id": "d1",
            "content": "ReAct 与函数调用交替执行",
            "source": "ai/react.md",
            "page": 1,
        },
        {
            "doc_id": "d2",
            "content": "ReactOS 内核与 factorial 示例",
            "source": "os/noise.md",
            "page": 2,
        },
        {
            "doc_id": "d3",
            "content": "Self-RAG 中的 fact_check 与 RRF 融合",
            "source": "ai/self_rag.md",
            "page": 3,
        },
        {"doc_id": "", "content": "空 doc_id 应被跳过", "source": "skip.md"},
    ]
    assert fb.build_from_docs(docs, db_path) == 3

    ret = fb.FTS5BM25Retriever(db_path)
    try:
        assert ret.count() == 3
        assert ret.search("   ") == []
        hits = ret.search("ReAct 推理", top_k=3)
        assert hits and hits[0]["doc_id"] == "d1"
        assert "ReAct" in hits[0]["metadata"]["fts5_exact_terms"]
        hits_rrf = ret.search("fact_check RRF", top_k=3)
        assert hits_rrf and hits_rrf[0]["doc_id"] == "d3"
    finally:
        ret.close()


def test_http_embedder_encode_and_local_fallback(monkeypatch):
    from src.retrieval.http_embedder import HttpEmbedder

    captured = {}

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _ok_urlopen(req, timeout=30.0):
        captured["url"] = req.full_url
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _FakeResp(json.dumps({"embeddings": [[0.25, 0.75]]}).encode("utf-8"))

    monkeypatch.setattr(urllib.request, "urlopen", _ok_urlopen)
    monkeypatch.setenv("EMBEDDING_DIM", "1024")
    emb = HttpEmbedder(url="http://127.0.0.1:8011/embed", timeout=2.0)
    assert emb.get_sentence_embedding_dimension() == 1024
    arr = emb.encode("hello")
    assert isinstance(arr, np.ndarray) and arr.shape == (1, 2)
    assert captured["body"] == {"texts": ["hello"]}
    assert emb.encode(["hello"], convert_to_numpy=False) == [[0.25, 0.75]]

    # 服务不可达时回落到本地模型（mock 防加载 torch）
    def _fail_urlopen(req, timeout=30.0):
        raise OSError("connection refused")

    class _FakeLocal:
        def encode(self, texts, convert_to_numpy=True, **kw):
            return [[1.0, 0.0] for _ in texts]

    monkeypatch.setattr(urllib.request, "urlopen", _fail_urlopen)
    monkeypatch.setattr(
        "src.ui.model_cache.get_embedding_model", lambda m, d: _FakeLocal()
    )
    assert emb.encode(["fallback"]) == [[1.0, 0.0]]

    with pytest.raises(ValueError, match="不支持的嵌入服务 URL 协议"):
        HttpEmbedder(url="file:///etc/passwd")
