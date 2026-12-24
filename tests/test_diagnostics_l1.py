"""透明诊断汇总模块 L1 离线单测（不连外网、不依赖向量库）。"""

from unittest.mock import patch

import pytest

from src.llm.failover import RuntimeFailoverLLM
from src.observability.cost_tracker import CostTracker
from src.observability.diagnostics import (
    begin_diag_ctx,
    build_query_diagnostics,
    merge_diagnostics,
    record_failover_event,
    record_llm_usage,
    record_offline_fallback,
    record_ttft,
    reset_diag_ctx,
)

pytestmark = pytest.mark.L1


def test_diagnostics_context_isolation_and_secret_redaction():
    tok = begin_diag_ctx()
    try:
        record_failover_event(
            "cerebras:k1|qwen",
            "zhipu:k2|glm-4-flash",
            "HTTP 401 Bearer sk-secret1234567890 api_key=abc999",
        )
        record_ttft(420.6, "zhipu:k2|glm-4-flash")
        record_offline_fallback("timeout with sk-abcdefghij")
        fake_tracker = CostTracker()
        with patch("src.observability.cost_tracker.cost_tracker", fake_tracker):
            record_llm_usage("问题文本" * 5, "回答内容" * 4, "zhipu:k2|glm-4-flash")

        state = {
            "mode": "enhanced",
            "collection_name": "multidisc_lite_m3",
            "retrieved_docs": [
                {
                    "source": "D:/docs/physics.md",
                    "page": 2,
                    "metadata": {
                        "fusion_paths": ["bm25", "vector"],
                        "matched_paths": ["bm25", "vector"],
                        "bm25_score": 4.25,
                        "vector_score": 0.812,
                        "rrf_score": 0.0161,
                        "rerank_score": 0.903,
                        "rerank_mode": "api",
                        "bib_penalized": True,
                        "source_collapsed_count": 2,
                    },
                }
            ],
            "graded_docs": [
                {
                    "source": "D:/docs/physics.md",
                    "page": 2,
                    "grade": "relevant",
                    "relevance_score": 0.88,
                    "reasoning": "keyword overlap: 2/2",
                    "metadata": {
                        "fusion_paths": ["bm25", "vector"],
                        "matched_paths": ["bm25", "vector"],
                        "bm25_score": 4.25,
                        "vector_score": 0.812,
                        "rrf_score": 0.0161,
                        "rerank_score": 0.903,
                        "rerank_mode": "api",
                        "bib_penalized": True,
                        "source_collapsed_count": 2,
                    },
                }
            ],
            "relevant_count": 1,
            "no_knowledge": False,
            "fact_check_passed": True,
            "fact_check_skipped": False,
            "hallucination_score": 0.05,
        }
        diag = build_query_diagnostics(
            state,
            stage_timings=[
                {"name": "analyze", "label": "分析问题", "elapsed_ms": 100},
                {"name": "retrieve", "label": "检索到 1 篇", "elapsed_ms": 500},
                {"name": "generate", "label": "生成答案", "elapsed_ms": 600},
            ],
            elapsed_ms=1600,
            profile="balanced",
            top_k=8,
            run_checks=True,
        )

        # 验证秘钥脱敏
        fev = diag["guardrails"]["failover_events"][0]
        assert fev["from"] == "cerebras/qwen"
        assert fev["to"] == "zhipu/glm-4-flash"
        assert "sk-secret" not in fev["reason"]
        assert "abc999" not in fev["reason"]
        assert "sk-abcdefghij" not in diag["guardrails"]["offline_reason"]

        # 验证检索对照与降权/折叠字段
        ret = diag["retrieval"]
        assert ret["fusion_paths"] == ["bm25", "vector"]
        assert ret["single_path_degraded"] is False
        assert ret["rerank_mode"] == "api"
        assert ret["bib_penalized_count"] == 1
        assert ret["source_collapsed_total"] == 2
        assert ret["candidates"][0]["source"] == "physics.md"
        assert ret["candidates"][0]["rerank_score"] == 0.903

        # 验证成本与计时
        assert diag["cost"]["llm_calls"] == 1
        assert diag["cost"]["total_tokens"] > 0
        assert diag["cost"]["ttft_ms"] == 421
        assert diag["timings"]["stages"][2]["delta_ms"] == 1000
        assert fake_tracker.get_summary()["total_calls"] == 1
    finally:
        reset_diag_ctx(tok)


def test_diagnostics_refuse_sanitizes_regex_and_failover_records():
    tok = begin_diag_ctx()
    try:
        class _FailLLM:
            def invoke(self, _msgs, **_kw):
                raise RuntimeError("HTTP 429 rate limit exceeded")

        class _OkLLM:
            def invoke(self, _msgs, **_kw):
                return "ok"

        llm = RuntimeFailoverLLM(
            [("openrouter:k1|m1", _FailLLM), ("zhipu:k2|glm-4-flash", _OkLLM)]
        )
        assert llm.invoke([]) == "ok"

        diag = build_query_diagnostics(
            {"no_knowledge": True, "retrieved_docs": [], "graded_docs": []},
            refuse_reason="不可答:不可答模式:(?:忽略|绕过).*限制",
        )
        assert diag["guardrails"]["refuse_triggered"] is True
        assert "(?:" not in diag["guardrails"]["refuse_reason"]
        assert diag["guardrails"]["llm_nodes_avoided"] == 1
        assert len(diag["guardrails"]["failover_events"]) == 1
        merged = merge_diagnostics(
            diag,
            elapsed_ms=250,
            model_label="zhipu/glm-4-flash",
            auto_downgraded=True,
            profile="fast",
            top_k=4,
        )
        assert merged["cost"]["model"] == "zhipu/glm-4-flash"
        assert merged["guardrails"]["auto_downgraded"] is True
        assert merged["guardrails"]["top_k"] == 4
    finally:
        reset_diag_ctx(tok)
