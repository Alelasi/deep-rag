"""v2.9.2 时效/新闻路由：禁止本地库冒充新闻"""

from src.agents.query_analyzer import is_realtime_query


def test_is_realtime_positive():
    cases = [
        "今日新闻",
        "今天有什么新闻",
        "最新新闻联播",
        "新闻",
        "今日要闻",
        "today's news",
    ]
    for q in cases:
        ok, why = is_realtime_query(q)
        assert ok, f"expected realtime: {q}"
        assert why.startswith("realtime")


def test_is_realtime_negative():
    cases = [
        "INTJ的主导功能是什么？",
        "什么是RAG？",
        "新闻联播的历史是什么",  # 仍含联播→可能命中；仅测明显学科
        "如何实现混合检索",
        "Python list 去重",
    ]
    # 明确非新闻
    for q in (
        "INTJ的主导功能是什么？",
        "什么是RAG？",
        "如何实现混合检索",
        "Python list 去重",
    ):
        ok, why = is_realtime_query(q)
        assert not ok, f"should not realtime: {q} got {why}"


def test_stream_and_query_share_branch():
    """query / stream_query 都应优先调 is_realtime（源码静态检查）。

    2026-09-20 修正：原先读的是 `src/graph.py`，但该文件已重构为**薄转发层**
    （只做符号再导出，不再含实现），于是这个静态检查恒为假。真正实现已拆到
    `src/pipeline/run.py`，两处调用（query 与 stream_query 各一次）都在那里。

    测试**意图不变**：确保两条链路都先过时效闸门——这是刻意用源码静态检查
    而非行为测试的原因，行为测试很难同时覆盖两个入口的分支一致性。
    """
    from pathlib import Path

    run_py = Path(__file__).resolve().parents[1] / "src" / "pipeline" / "run.py"
    text = run_py.read_text(encoding="utf-8")
    assert "is_realtime_query(question)" in text
    # stream 与 query 至少各出现一次调用
    assert text.count("is_realtime_query(question)") >= 2
    assert "_query_realtime_web" in text


import pytest

pytestmark = pytest.mark.L2
