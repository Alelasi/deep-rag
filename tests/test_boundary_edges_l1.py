"""L1 边界单测补强：覆盖本次治理模块（fact_checker / citation_extractor / key_pool / evaluation_engine / failover）。"""

from __future__ import annotations

import pytest


@pytest.mark.L1
class TestFactCheckerAndCitationEdges:
    def test_empty_answer_or_docs_return_clean_zero(self):
        from src.agents.fact_checker import check_facts_offline

        assert check_facts_offline("", [])["hallucination_score"] == 0.0
        assert check_facts_offline("一段足够长的测试回答内容。", [])["passed"] is True
        assert check_facts_offline("", [{"content": "源文"}])["confidence"] == 1.0

    def test_strips_format_tags_and_markers_before_scoring(self):
        from src.agents.fact_checker import check_facts_offline

        src = [{"source": "doc.md", "content": "量子纠缠描述了两个粒子在状态上存在非局域关联的现象。"}]
        ans = "【直接回答】\n量子纠缠描述了两个粒子在状态上存在非局域关联的现象[1,2]。"
        res = check_facts_offline(ans, src)
        assert res["passed"] is True
        assert res["hallucination_score"] <= 0.15

    def test_citation_locate_handles_empty_claim_and_doc(self):
        from src.agents.citation_extractor import locate_best_snippet

        assert locate_best_snippet("任意断言", "", 100) == ("", 0, 0, 0.0)
        snip, start, end, score = locate_best_snippet("", "这是一段测试正文。", 5)
        assert snip == "这是一段测"
        assert (start, end, score) == (0, 5, 0.0)

    def test_citation_locate_low_overlap_falls_back_to_head(self):
        from src.agents.citation_extractor import locate_best_snippet

        doc = "完全无关的天气记录：今天晴转多云，气温二十度。"
        snip, start, _end, score = locate_best_snippet("线性代数矩阵特征值分解算法", doc, 12)
        assert start == 0
        assert len(snip) == 12
        assert score < 0.12


@pytest.mark.L1
class TestKeyPoolEdges:
    def test_invalid_json_array_falls_back_gracefully(self):
        from src.llm.key_pool import parse_key_pool

        raw = "[not-valid-json\nsk-or-v1-abcdef1234567890wxyz"
        entries = parse_key_pool(raw)
        assert len(entries) == 1
        assert entries[0].provider == "openrouter"
        assert entries[0].masked_key == "···wxyz"

    def test_pipe_formats_two_three_four_segments(self):
        from src.llm.key_pool import parse_key_pool

        raw = "\n".join(
            [
                "groq|gsk_key_two_0002",
                "amd|https://example.com/v1|amd_key_three_0003",
                "zhipu|https://open.bigmodel.cn/api/paas/v4|zp_key_four_0004|glm-4-flash-250414",
            ]
        )
        entries = parse_key_pool(raw)
        assert len(entries) == 3
        assert entries[0].provider == "groq"
        assert entries[1].base_url == "https://example.com/v1"
        assert entries[2].model == "glm-4-flash-250414"

    def test_unknown_token_and_empty_input_ignored(self):
        from src.llm.key_pool import parse_key_pool

        assert parse_key_pool("") == []
        assert parse_key_pool("# only comment\n   \nunknown_random_str") == []


@pytest.mark.L1
class TestEvaluationEngineEdges:
    def test_weighted_and_group_scores_handle_empty_and_none(self):
        from src.ui.evaluation_engine import EvaluationEngine

        eng = EvaluationEngine()
        assert eng._weighted_score({}) == 0.0
        assert eng._weighted_score({"faithfulness": None, "precision": "bad"}) == 0.0
        groups = eng._group_scores({})
        assert all(v == 0.0 for v in groups.values())
        assert eng._weighted_score({"faithfulness": 0.8}) == 80.0

    def test_evaluate_marks_unchecked_fact_check_when_confidence_zero(self):
        from src.ui.evaluation_engine import EvaluationEngine

        eng = EvaluationEngine()
        res = eng.evaluate(
            question="测试问题",
            answer="测试回答",
            state={
                "fact_check_confidence": 0.0,
                "fact_check_passed": True,
                "citations": [],
                "hallucination_score": 0.2,
            },
            response_time=1.0,
        )
        assert res["metrics"]["fact_check_passed"] == 0.0
        assert res["metrics"]["fact_check_note"] == "unchecked"
        assert res["metrics"]["response_time"] == 1.0


@pytest.mark.L1
class TestSourceFilterEdges:
    def test_windows_backslash_denied_source_and_all_dirty_fallback(self):
        from src.retrieval.source_filter import filter_docs, is_denied_source

        assert is_denied_source(r"D:\data\CHAT_HISTORY.json") is True
        assert is_denied_source("notes/physics.md") is False

        mixed = [
            {"source": r"a\b\chat_history.json", "content": "dirty"},
            {"source": "notes/good.md", "content": "clean"},
        ]
        assert [d["source"] for d in filter_docs(mixed)] == ["notes/good.md"]

        all_dirty = [{"source": "evaluation_reports/r1.json", "content": "only"}]
        assert len(filter_docs(all_dirty)) == 1

    def test_prefer_exact_type_stack_moves_match_first(self):
        from src.retrieval.source_filter import prefer_exact_type_stack

        docs = [
            {"source": "a.md", "content": "一般性格概述"},
            {"source": "b.md", "content": "INTJ: Ni-Te-Fi-Se 典型认知堆栈"},
        ]
        ordered = prefer_exact_type_stack("INTJ 的功能堆栈是什么", docs)
        assert ordered[0]["source"] == "b.md"

    def test_bibliography_detection_penalty_and_source_collapse(self):
        from src.retrieval.source_filter import (
            apply_source_diversification,
            is_bibliography_chunk,
        )

        bib_text = "\n".join(
            [
                "[1] Smith et al. Deep retrieval methods, 2024.",
                "[2] Zhang et al. Hybrid ranking systems, pp. 10-20, 2025.",
                "[3] Lee et al. Citation extraction, doi:10.1000/xyz, 2026.",
            ]
        )
        assert is_bibliography_chunk("正文内容", heading_path="第3章 / 参考文献") is True
        assert is_bibliography_chunk(bib_text) is True
        assert is_bibliography_chunk("牛顿第二定律 F=ma。") is False

        docs = [
            {"source": "paper.pdf", "content": bib_text, "metadata": {"rrf_score": 0.5}},
            {"source": "paper.pdf", "content": "正文片段一", "metadata": {"rrf_score": 0.45}},
            {"source": "paper.pdf", "content": "正文片段二", "metadata": {"rrf_score": 0.44}},
            {"source": "other.md", "content": "独立证据", "metadata": {"rrf_score": 0.43}},
        ]
        out = apply_source_diversification(docs, max_per_source=2, bib_penalty=0.08)
        assert len(out) == 3
        assert out[0]["content"] == "正文片段一"
        assert out[0]["metadata"]["source_collapsed_count"] == 1
        assert docs[0]["metadata"]["rrf_score"] == 0.5  # 不原地篡改入参


@pytest.mark.L1
class TestAutoSelectorEdges:
    def test_latency_sliding_window_and_invalid_samples(self):
        from src.llm import auto_selector as sel

        sel.reset_auto_selector_stats()
        sel.record_latency("zhipu:m1", 0.0)
        sel.record_latency("zhipu:m1", -1.2)
        sel.record_latency("", 2.0)
        assert sel.get_avg_ttft("zhipu:m1") is None

        for val in (10.0, 2.0, 2.0, 2.0, 2.0, 2.0):
            sel.record_latency("zhipu:m1", val)
        # 仅保留最近 5 个（10.0 已被滑出）
        assert sel.get_avg_ttft("zhipu:m1") == pytest.approx(2.0)
        sel.reset_auto_selector_stats()

    def test_set_last_used_model_ignores_empty_and_parses_slot(self):
        from src.llm import auto_selector as sel

        sel.reset_auto_selector_stats()
        sel.set_last_used_model("")
        assert sel.get_last_choice() == {}
        sel.set_last_used_model("zhipu:abc#0|glm-4.7-flash", question_type="reasoning", profile="precise")
        last = sel.get_last_choice()
        assert last["provider"] == "zhipu"
        assert last["model"] == "glm-4.7-flash"
        assert last["tier"] == "strong"
        assert last["question_type"] == "reasoning"
        sel.reset_auto_selector_stats()


@pytest.mark.L1
class TestHighFanInCoreModules:
    def test_logging_config_returns_named_logger_and_is_idempotent(self):
        import logging
        from src.logging_config import _CONSOLE_MARK, configure_logging, get_logger

        lg = get_logger("deeprag.test_unit")
        assert isinstance(lg, logging.Logger)
        assert lg.name == "deeprag.test_unit"
        configure_logging(logging.INFO)
        count_before = sum(
            1 for h in logging.getLogger().handlers if getattr(h, _CONSOLE_MARK, False)
        )
        configure_logging(logging.INFO)
        count_after = sum(
            1 for h in logging.getLogger().handlers if getattr(h, _CONSOLE_MARK, False)
        )
        assert count_after == count_before

    def test_rate_limiter_cache_reentrant_lock_and_reset(self):
        from src.llm.rate_limiter import (
            get_cached_llm,
            get_lock_stats,
            llm_serial,
            reset_llm_cache,
            retry_with_backoff,
        )

        reset_llm_cache()
        calls = {"n": 0}

        def _factory():
            calls["n"] += 1
            return object()

        a = get_cached_llm("mock", "m1", 0.2, _factory)
        b = get_cached_llm("mock", "m1", 0.2, _factory)
        assert a is b
        assert calls["n"] == 1
        reset_llm_cache()
        c = get_cached_llm("mock", "m1", 0.2, _factory)
        assert c is not a

        with llm_serial():
            with llm_serial():
                st = get_lock_stats()
                assert st["is_locked"] is True

        tries = {"n": 0}

        @retry_with_backoff(max_retries=2, base_delay=0.0)
        def _flaky():
            tries["n"] += 1
            if tries["n"] < 2:
                raise ConnectionError("transient reset")
            return "ok"

        assert _flaky() == "ok"
        assert tries["n"] == 2

    def test_project_collections_resolve_and_list(self):
        from src.retrieval.project_collections import (
            DEFAULT_COLLECTION,
            PROJECT_COLLECTIONS,
            list_projects,
            resolve_collection,
        )

        assert resolve_collection(None) == DEFAULT_COLLECTION
        assert resolve_collection("work") == "proj_work"
        assert resolve_collection("proj_custom") == "proj_custom"
        assert resolve_collection("general_kb") == "general_kb"
        assert resolve_collection("psychology_kb") == "proj_psychology"
        assert resolve_collection("multidisc_lite_m3") == "multidisc_lite_m3"
        items = list_projects()
        assert len(items) == len(PROJECT_COLLECTIONS)
        assert all({"key", "label", "collection"} == set(x.keys()) for x in items)

    def test_prompt_compressor_extractive_and_empty_inputs(self):
        from src.llm.prompt_compressor import PromptCompressor

        comp = PromptCompressor(strategy="extractive")
        assert comp.compress("量子纠缠是什么？", []) == ""
        docs = [
            {"source": "a.md", "content": "量子纠缠描述粒子间的非局域关联。今天天气晴朗无云。"},
            {"source": "b.md", "content": "量子纠缠是量子力学的重要特性，用于量子通信。"},
        ]
        out = comp.compress("量子纠缠 量子通信", docs, max_tokens=120)
        assert "量子纠缠" in out
        assert "天气" not in out or len(out) <= 160

    def test_adaptive_throttle_modes_and_invalid_input(self, monkeypatch):
        from src.utils import adaptive_throttle as at

        monkeypatch.setenv("DEEPRAG_THROTTLE", "off")
        assert at.throttle_delay() == (0.0, "off")
        assert at.describe() == "throttle=off"

        monkeypatch.setenv("DEEPRAG_THROTTLE", "0.25")
        assert at.throttle_delay() == (0.25, "fixed 0.25s")

        monkeypatch.setenv("DEEPRAG_THROTTLE", "not-a-number")
        assert at.throttle_delay() == (0.0, "off")

        monkeypatch.setenv("DEEPRAG_THROTTLE", "auto")
        monkeypatch.setattr(at, "gpu_temperature", lambda: 90)
        assert at.throttle_delay()[0] == 0.45

    def test_audit_log_writes_valid_utf8_jsonl(self, tmp_path, monkeypatch):
        import json
        from src.security.audit import audit_log

        log_file = tmp_path / "audit.jsonl"
        monkeypatch.setenv("AUDIT_LOG_PATH", str(log_file))
        audit_log("unit_test_event", request_id="r1", client="127.0.0.1", detail={"中文": "校验"})
        lines = log_file.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 1
        rec = json.loads(lines[0])
        assert rec["event"] == "unit_test_event"
        assert rec["detail"]["中文"] == "校验"
        assert rec["request_id"] == "r1"

    def test_prompt_manager_load_variable_replace_and_missing(self, tmp_path):
        from src.tools.modules.prompt_manager import PromptManager

        (tmp_path / "demo_v1.txt").write_text("你好，{{name}}！", encoding="utf-8")
        (tmp_path / "metadata.json").write_text('{"demo": {"latest": "v1", "versions": ["v1"]}}', encoding="utf-8")
        pm = PromptManager(str(tmp_path))
        assert pm.load_prompt("demo", version="v1", variables={"name": "测试"}) == "你好，测试！"
        with pytest.raises(FileNotFoundError):
            pm.load_prompt("nonexistent", version="v1")



