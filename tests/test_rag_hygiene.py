"""L1 单元测试：PDF 连字清洗、参考文献降权与单源折叠、年份噪声排除与引用透明字段透传。"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

pytestmark = pytest.mark.L1


def test_pdf_clean_ligatures():
    pytest.importorskip("pypdf")
    from src.retrieval.parsers.pdf import clean_ligatures

    raw = "An efﬁcient ﬂow of ofﬁce workﬂow with ﬀ ﬃ ﬄ ﬅ ﬆ"
    cleaned = clean_ligatures(raw)
    assert cleaned == "An efficient flow of office workflow with ff ffi ffl ft st"
    assert clean_ligatures("") == ""


def test_bibliography_downweight_and_per_source_cap():
    from src.retrieval.source_filter import (
        apply_source_diversification,
        is_bibliography_chunk,
    )

    bib_text = (
        "[1] Vaswani A, et al. Attention Is All You Need. 2017.\n"
        "[2] Lewis P, et al. Retrieval-Augmented Generation. 2020.\n"
        "[3] Gao Y, et al. RAG Survey. doi:10.1000/xyz 2024.\n"
    )
    assert is_bibliography_chunk(bib_text) is True
    assert is_bibliography_chunk("正常正文段", heading_path="正文 > 参考文献") is True
    assert is_bibliography_chunk("INTJ 的主导功能是 Ni（内倾直觉）。") is False

    docs = [
        {
            "doc_id": "bib1",
            "source": "paper.pdf",
            "content": bib_text,
            "metadata": {"rrf_score": 0.09},
        },
        {
            "doc_id": "body1",
            "source": "paper.pdf",
            "content": "正文第一块：核心架构说明",
            "metadata": {"rrf_score": 0.05},
        },
        {
            "doc_id": "body2",
            "source": "paper.pdf",
            "content": "正文第二块：实验结论",
            "metadata": {"rrf_score": 0.04},
        },
        {
            "doc_id": "other1",
            "source": "notes.md",
            "content": "另一份笔记的正文内容",
            "metadata": {"rrf_score": 0.03},
        },
    ]
    diversified = apply_source_diversification(docs, max_per_source=2, bib_penalty=0.08)
    # paper.pdf 最多保留 2 块，且参考文献(0.09-0.08=0.01)被压到正文两块与 notes.md 之后并被折叠
    assert [d["doc_id"] for d in diversified] == ["body1", "body2", "other1"]
    assert diversified[0]["metadata"]["source_collapsed_count"] == 1
    assert "source_collapsed_count" not in diversified[2]["metadata"]


def test_doc_grader_preserves_metadata_and_filters_year_tokens():
    from src.agents.citation_extractor import extract_citations
    from src.agents.doc_grader import grade_documents_offline

    docs = [
        {
            "doc_id": "d1",
            "source": "mbti_theory.md",
            "page": 1,
            "content": "INTJ 的认知功能堆栈为 Ni-Te-Fi-Se，发布于 2026 年修订版。",
            "metadata": {
                "vector_score": 0.882,
                "bm25_score": 4.15,
                "rrf_score": 0.016,
                "heading_path": "MBTI > INTJ功能堆栈",
                "file_page": 3,
                "source_collapsed_count": 2,
                "bib_penalized": True,
                "matched_paths": ["bm25", "vector"],
            },
        },
        {
            "doc_id": "d2",
            "source": "timeline.md",
            "page": 1,
            "content": "2026 年夏季发生了普通天气记录事件。",
            "metadata": {"vector_score": 0.12},
        },
    ]

    # 仅年份“2026年”相同但核心实体完全无关 → 不应靠年份巧合升为 relevant
    graded_ood = grade_documents_offline("2026年量子纠缠实验设备型号", [docs[1]])
    assert graded_ood[0]["grade"] == "irrelevant"

    graded = grade_documents_offline("INTJ 功能堆栈", [docs[0]])
    assert graded[0]["metadata"]["vector_score"] == 0.882
    assert graded[0]["metadata"]["heading_path"] == "MBTI > INTJ功能堆栈"

    cites = extract_citations("INTJ 的堆栈是 Ni-Te-Fi-Se [1]。", graded, mode="marker")
    assert len(cites) == 1
    assert cites[0]["vector_score"] == 0.882
    assert cites[0]["bm25_score"] == 4.15
    assert cites[0]["rrf_score"] == 0.016
    assert cites[0]["heading_path"] == "MBTI > INTJ功能堆栈"
    assert cites[0]["file_page"] == 3
    assert cites[0]["source_collapsed_count"] == 2
    assert cites[0]["bib_penalized"] is True
    assert cites[0]["matched_paths"] == ["bm25", "vector"]


def test_streamlit_app_has_three_demo_presets_and_syntax_ok():
    app_src = (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("app.py")
        .read_text(encoding="utf-8")
    )
    ast.parse(app_src)
    for label in ("精确命中", "跨概念融合", "域外拒答"):
        assert label in app_src
    assert "本知识库里有没有介绍量子纠缠实验设备型号？" in app_src
    for field in (
        "vector_score",
        "bm25_score",
        "rrf_score",
        "heading_path",
        "source_collapsed_count",
        "bib_penalized",
    ):
        assert field in app_src
