# -*- coding: utf-8 -*-
"""L1 离线单元测试 — 检索、分块契约、RRF 融合、源过滤、多格式解析器与幻觉检索器。"""
from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.L1


# ---------------------------------------------------------------------------
# 1. BM25Retriever
# ---------------------------------------------------------------------------
class TestBM25Retriever:
    def test_search_update_dedup_remove_save_load(self, tmp_path):
        from src.retrieval.bm25_retriever import BM25Retriever

        r = BM25Retriever([])
        assert r.search("空索引") == []

        docs = [
            {
                "doc_id": "d1",
                "content": "Python 向量检索与 BM25 混合搜索",
                "source": "a.md",
                "page": 1,
                "metadata": {},
            },
            {
                "doc_id": "d2",
                "content": "红烧肉烹饪教程与火候控制",
                "source": "b.md",
                "page": 1,
                "metadata": {},
            },
        ]
        r.update(docs)
        hits = r.search("向量检索 BM25", top_k=2)
        assert hits and hits[0]["doc_id"] == "d1"
        assert 0.0 <= hits[0]["similarity"] <= 1.0

        # 仅停用词查询应返回空
        assert r.search("的 了 和 是") == []

        # 同批次重复 doc_id 应覆盖而非重复追加
        r.update(
            [
                {
                    "doc_id": "d3",
                    "content": "Qdrant 集合持久化方案",
                    "source": "c.md",
                    "page": 1,
                    "metadata": {},
                },
                {
                    "doc_id": "d3",
                    "content": "Qdrant 集合持久化方案修订版",
                    "source": "c.md",
                    "page": 1,
                    "metadata": {},
                },
            ]
        )
        assert len([d for d in r.documents if d["doc_id"] == "d3"]) == 1
        assert "修订版" in [d for d in r.documents if d["doc_id"] == "d3"][0]["content"]

        # 保存与重新加载
        pkl_path = tmp_path / "bm25.pkl"
        r.save(str(pkl_path))
        r2 = BM25Retriever([])
        r2.load(str(pkl_path))
        assert len(r2.documents) == 3

        # 删除文档
        r2.remove(["d2"])
        assert [d["doc_id"] for d in r2.documents] == ["d1", "d3"]


# ---------------------------------------------------------------------------
# 2. QueryOptimizer
# ---------------------------------------------------------------------------
class TestQueryOptimizer:
    def test_optimize_word_boundary_and_decompose(self):
        from src.retrieval.query_optimizer import QueryOptimizer

        opt = QueryOptimizer()
        # 'program' 内含 'rag' 子串，不得误扩展
        res_prog = opt.optimize("python program!")
        assert "retrieval augmented generation" not in res_prog["rewritten"].lower()

        res_rag = opt.optimize("RAG 优化 方案")
        assert "retrieval augmented generation" in res_rag["rewritten"].lower()
        assert len(res_rag["expanded"]) >= 2
        assert res_rag["expanded"][0] == res_rag["rewritten"]

        assert opt.decompose_query("GPU 和 内存") == ["GPU", "内存"]
        assert opt.decompose_query("安装，配置") == ["安装", "配置"]
        assert opt.decompose_query("单一问题") == ["单一问题"]

        alts = opt.suggest_alternatives("gpu 安装 优化 教程", no_results=True)
        assert "GPU 加速" in alts and "安装指南" in alts
        assert opt.suggest_alternatives("gpu", no_results=False) == []


# ---------------------------------------------------------------------------
# 3. chunk_schema / fusion / source_filter
# ---------------------------------------------------------------------------
class TestChunkSchemaFusionFilter:
    def test_chunk_schema_full_contract(self):
        from src.retrieval.chunk_schema import (
            PAYLOAD_SCHEMA_VERSION,
            build_metadata,
            display_locator,
            is_legacy,
            read_meta,
        )

        meta = build_metadata(
            source="doc.pdf", page=3, chunk_index=2, file_page=10, ext=".pdf"
        )
        assert meta["schema_v"] == PAYLOAD_SCHEMA_VERSION
        assert is_legacy(meta) is False
        assert is_legacy({"source": "old.txt", "page": 1}) is True
        assert is_legacy({"schema_v": "bad"}) is True

        assert read_meta(None, "page", 99) == 99
        assert read_meta({"metadata": {"page": 4}}, "page") == 4
        assert read_meta({"page": None, "metadata": {"page": 5}}, "page") == 5

        assert display_locator({"file_page": 7, "page": 2}) == "第7页"
        assert display_locator({"file_page": False, "page": 2}) == "第2块"
        assert display_locator({"file_page": 0, "page": "bad"}) == ""

    def test_rrf_fusion_edge_cases(self, caplog):
        from src.retrieval.fusion import reciprocal_rank_fusion

        assert reciprocal_rank_fusion({}) == []
        assert reciprocal_rank_fusion({"a": [], "b": None}) == []  # type: ignore[dict-item]

        with caplog.at_level(logging.WARNING):
            out = reciprocal_rank_fusion(
                {
                    "vec": [
                        {"doc_id": "d1"},
                        {"doc_id": "d1"},
                        "bad-item",
                        {"doc_id": ""},
                    ],
                    "bm25": [{"doc_id": "d2"}, {"doc_id": "d1"}],
                },
                weights={"vec": 2.0, "bm25": "not-a-float"},  # type: ignore[dict-item]
                k=60,
            )
        assert out[0][0] == "d1"
        assert out[0][2] == {"vec", "bm25"}
        assert "缺少 'doc_id'" in caplog.text

    def test_source_filter_helpers(self):
        from src.retrieval.source_filter import (
            filter_docs,
            is_denied_source,
            prefer_exact_type_stack,
            source_of,
        )

        class _DocObj:
            source = r"a\b\chat_history.json"
            content = "INTJ: Ni-Te-Fi-Se"

        assert is_denied_source(source_of(_DocObj())) is True
        assert source_of({"metadata": {"source": "notes.md"}}) == "notes.md"

        # 全部脏源时退回原列表（既有契约）
        all_dirty = [{"source": "logs/chat_history.json"}]
        assert filter_docs(all_dirty) == all_dirty
        assert filter_docs([]) == []

        mixed = [{"source": "chat_history.json"}, {"source": "clean.md"}]
        assert [d["source"] for d in filter_docs(mixed)] == ["clean.md"]

        # MBTI 堆栈置顶
        docs = [
            {"content": "关于 INTJ 的泛谈"},
            {"content": "INTJ: Ni-Te-Fi-Se 经典功能堆栈"},
        ]
        reordered = prefer_exact_type_stack("INTJ 功能排序", docs)
        assert "Ni-Te-Fi-Se" in reordered[0]["content"]


# ---------------------------------------------------------------------------
# 4. Document Parsers（markdown / plain / docx / xlsx / registry）
# ---------------------------------------------------------------------------
class TestDocumentParsers:
    def test_markdown_respects_code_fences_and_headings(self, tmp_path):
        from src.retrieval.parsers import markdown

        md = tmp_path / "sample.md"
        md.write_text(
            "# 第一章\n前言\n```python\n# 不是标题\nprint(1)\n```\n## 1.1 子节\n正文\n~~~\n## 也不是标题\n~~~\n# 第二章\n结语\n",
            encoding="utf-8",
        )
        blocks = markdown.parse(md)
        sections = [b["section"] for b in blocks]
        assert sections == ["第一章", "第一章 > 1.1 子节", "第二章"]
        assert "# 不是标题" in blocks[0]["text"]
        assert "## 也不是标题" in blocks[1]["text"]

    def test_plain_and_html_parsers(self, tmp_path):
        from src.retrieval.parsers import parse_file, plain

        txt = tmp_path / "a.txt"
        txt.write_text("hello world", encoding="utf-8")
        assert plain.parse(txt)[0]["text"] == "hello world"

        empty = tmp_path / "empty.txt"
        empty.write_text("   \n", encoding="utf-8")
        assert plain.parse(empty) == []

        html = tmp_path / "page.html"
        html.write_text(
            "<html><style>.a{}</style><script>alert(1)</script><body><h1>标题</h1><p>正文&amp;内容</p></body></html>",
            encoding="utf-8",
        )
        hb = plain.parse(html)
        assert hb[0]["ext"] == ".html"
        assert "alert" not in hb[0]["text"] and "正文&内容" in hb[0]["text"]

        # 未注册扩展名返回空列表而不抛错
        assert parse_file(tmp_path / "x.unknown_ext") == []

    def test_docx_and_xlsx_parsers(self, tmp_path):
        # 必须在 import 对应解析器模块前做 importorskip，否则缺失可选依赖时会直接 ImportError
        docx_mod = pytest.importorskip("docx")
        from src.retrieval.parsers import docx as docx_parser

        # docx 段落 + 表格
        dp = tmp_path / "doc.docx"
        d = docx_mod.Document()
        d.add_heading("总览", level=1)
        d.add_paragraph("第一段内容")
        tbl = d.add_table(rows=2, cols=2)
        tbl.cell(0, 0).text = "指标"
        tbl.cell(0, 1).text = "值"
        tbl.cell(1, 0).text = "召回"
        tbl.cell(1, 1).text = "90%"
        d.save(str(dp))

        d_blocks = docx_parser.parse(dp)
        assert any(
            b["section"] == "总览" and "第一段内容" in b["text"] for b in d_blocks
        )
        assert any(
            "| 指标 | 值 |" in b["text"] and "| 召回 | 90% |" in b["text"]
            for b in d_blocks
        )

        # xlsx 多 sheet + 空行跳过
        ox = pytest.importorskip("openpyxl")
        from src.retrieval.parsers import xlsx as xlsx_parser

        xp = tmp_path / "book.xlsx"
        wb = ox.Workbook()
        ws = wb.active
        ws.title = "指标表"
        ws.append(["名称", "得分"])
        ws.append([None, None])
        ws.append(["RAG", 0.9])
        wb.create_sheet("空表")
        wb.save(str(xp))
        wb.close()

        x_blocks = xlsx_parser.parse(xp)
        assert len(x_blocks) == 1
        assert x_blocks[0]["file_page"] == 1
        assert x_blocks[0]["section"] == "指标表"
        assert "| RAG | 0.9 |" in x_blocks[0]["text"]


# ---------------------------------------------------------------------------
# 5. HallucinationAwareRetriever（mock embedder + qdrant / chroma）
# ---------------------------------------------------------------------------
class TestHallucinationAwareRetriever:
    def _make_retriever(
        self, monkeypatch, backend: str = "qdrant", qdrant=None, chroma_col=None
    ):
        import src.retrieval.hallucination_aware_retriever as har

        fake_model = MagicMock()
        fake_model.encode.return_value = [MagicMock(tolist=lambda: [0.1, 0.2])]
        monkeypatch.setattr(
            "src.ui.model_cache.get_embedding_model", lambda *_a, **_k: fake_model
        )
        monkeypatch.setattr(har, "VECTOR_DB", backend)
        if backend == "qdrant":
            monkeypatch.setattr(
                "src.retrieval.qdrant_retriever.get_qdrant_retriever",
                lambda _name: qdrant,
            )
        else:
            r = har.HallucinationAwareRetriever.__new__(har.HallucinationAwareRetriever)
            r.model = fake_model
            r.collection_name = "c"
            r.similarity_threshold = 0.5
            r.backend = "chromadb"
            r.collection = chroma_col
            r._qdrant = None
            return r
        return har.HallucinationAwareRetriever(
            collection_name="c", similarity_threshold=0.5
        )

    def test_qdrant_path_confidence_and_explanation(self, monkeypatch):
        q = MagicMock()
        q.search.return_value = [
            {
                "score": 0.85,
                "payload": {"content": "高分文档", "source": "a.md", "page": 1},
            },
            {
                "score": 0.40,
                "payload": {"content": "低分文档", "source": "b.md", "page": 2},
            },
        ]
        r = self._make_retriever(monkeypatch, backend="qdrant", qdrant=q)
        out = r.retrieve_with_explanation("问题", top_k=2)
        assert len(out["results"]) == 1
        assert out["results"][0]["source"] == "a.md"
        assert out["confidence"] == "high"
        assert out["should_trust"] is True
        assert "相似度高" in out["explanation"]

        # 无结果分支
        q.search.return_value = []
        out_empty = r.retrieve_with_explanation("无结果")
        assert out_empty["confidence"] == "no_results"
        assert out_empty["should_trust"] is False

    def test_chroma_path_low_confidence_and_batch(self, monkeypatch):
        col = MagicMock()
        col.query.return_value = {
            "documents": [["不相关"]],
            "metadatas": [[{"source": "x.md", "page": 1}]],
            "distances": [[0.9]],  # similarity = 0.1 < 0.5
        }
        r = self._make_retriever(monkeypatch, backend="chromadb", chroma_col=col)
        res, conf = r.retrieve("测试", top_k=2)
        assert res == [] and conf == "low_confidence"

        batch = r.batch_retrieve(["q1", "q2"], top_k=1)
        assert len(batch) == 2 and all(
            x["confidence"] == "low_confidence" for x in batch
        )
