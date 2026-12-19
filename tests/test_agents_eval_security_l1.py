# -*- coding: utf-8 -*-
"""L1 离线单元测试 — Agents 校验/冲突、评测模块、Web 鉴权、守卫与延迟哨兵。"""
from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.L1


# ---------------------------------------------------------------------------
# 1. CitationValidator
# ---------------------------------------------------------------------------
class TestCitationValidator:
    def test_validate_valid_orphan_invalid_and_warning(self):
        from src.agents.citation_validator import CitationValidator, get_validator

        v = CitationValidator()
        assert get_validator() is get_validator()
        assert v.validate("", num_docs=2).citation_rate == 0.0

        ans = (
            "系统采用了混合检索与重排架构来提高召回稳定性[1]。"
            "同时在离线环境下启用规则校验兜底降低超时风险[5]。"
            "这一段断言长度足够但没有标注任何引用来源信息。"
            "综上所述以上方案兼顾稳定性与可解释性。"
        )
        res = v.validate(ans, num_docs=2)
        assert res.valid_citations == ["[1]"]
        assert res.invalid_refs == ["[5]"]
        assert len(res.orphan_claims) == 1
        assert res.total_sentences == 3
        assert res.total_cited == 2
        assert res.citation_rate == pytest.approx(0.67, abs=0.01)

        d = res.to_dict()
        assert set(d.keys()) == {
            "valid_citations",
            "orphan_claims",
            "invalid_refs",
            "citation_rate",
            "total_sentences",
            "total_cited",
        }
        warn = v.format_warning(res)
        assert "未标注引用来源" in warn and "[5]" in warn

        clean = v.validate("全部事实都有可靠来源标注支持并且内容足够长[1]。", num_docs=1)
        assert v.format_warning(clean) == ""


# ---------------------------------------------------------------------------
# 2. ConflictResolver（离线 + mock LLM）
# ---------------------------------------------------------------------------
class TestConflictResolver:
    def test_offline_numeric_conflict_and_single_source_ignored(self):
        from src.agents.conflict_resolver import resolve_conflicts_offline

        assert resolve_conflicts_offline("q", [{"source": "a", "content": "准确率90%"}]) == []

        same_src = [
            {"source": "a", "content": "准确率90%"},
            {"source": "a", "content": "准确率95%"},
        ]
        assert resolve_conflicts_offline("q", same_src) == []

        diff_src = [
            {"source": "doc_a.md", "content": "结论：准确率90%"},
            {"source": "doc_b.md", "content": "复测：准确率75%"},
        ]
        conflicts = resolve_conflicts_offline("准确率是多少", diff_src)
        assert len(conflicts) == 1
        assert len(conflicts[0]["positions"]) == 2

    def test_llm_resolve_conflicts_fallback_and_parse(self, monkeypatch):
        import src.agents.conflict_resolver as cr

        docs = [
            {"source": "a", "page": 1, "content": "准确率90%"},
            {"source": "b", "page": 1, "content": "准确率80%"},
        ]
        # LLM None -> 降级离线
        monkeypatch.setattr(cr, "get_llm", lambda temperature=0: None)
        assert len(cr.resolve_conflicts("q", docs)) == 1

        # LLM 返回 fenced JSON
        class _LLM:
            def invoke(self, _msgs):
                return SimpleNamespace(
                    content='```json\n{"has_conflict": true, "conflicts": [{"topic": "版本", "positions": [], "resolution": "核实"}]}\n```'
                )

        monkeypatch.setattr(cr, "get_llm", lambda temperature=0: _LLM())
        res = cr.resolve_conflicts("版本", docs)
        assert len(res) == 1 and res[0]["topic"] == "版本"

        # LLM 抛异常 -> 安全返回空列表
        class _BadLLM:
            def invoke(self, _msgs):
                raise RuntimeError("boom")

        monkeypatch.setattr(cr, "get_llm", lambda temperature=0: _BadLLM())
        assert cr.resolve_conflicts("q", docs) == []


# ---------------------------------------------------------------------------
# 3. FactChecker（离线 + mock LLM）
# ---------------------------------------------------------------------------
class TestFactChecker:
    def test_offline_and_llm_paths(self, monkeypatch):
        import src.agents.fact_checker as fc

        assert fc.check_facts_offline("", [])["passed"] is True
        docs = [{"source": "s.md", "content": "DeepRAG 使用 Qdrant 向量数据库与 BGE 重排器完成检索"}]
        good = fc.check_facts_offline("DeepRAG 使用 Qdrant 向量数据库与 BGE 重排器进行检索。", docs)
        bad = fc.check_facts_offline("火星基地已经建成了十万座太阳能核聚变发射台。", docs)
        assert good["hallucination_score"] < bad["hallucination_score"]
        assert good["reason"] == "offline_approximation"

        monkeypatch.setattr(fc, "get_llm", lambda temperature=0: None)
        assert fc.check_facts("测试", docs)["reason"] == "offline_approximation"

        # LLM 失败 + 二次降级仍失败 -> passed=True 但 confidence=0.0 + check_unavailable
        class _BrokenLLM:
            def invoke(self, _msgs):
                raise RuntimeError("down")

        monkeypatch.setattr(fc, "get_llm", lambda temperature=0: _BrokenLLM())
        monkeypatch.setattr("src.llm.constrained_decoder.get_structured_llm", lambda *_a: _BrokenLLM())
        fallback = fc.check_facts("测试断言", docs)
        assert fallback["passed"] is True
        assert fallback["confidence"] == 0.0
        assert fallback["reason"] == fc.REASON_UNAVAILABLE


# ---------------------------------------------------------------------------
# 4. IntentEvaluator
# ---------------------------------------------------------------------------
class TestIntentEvaluator:
    def test_empty_and_populated_dataset(self):
        from src.evaluation.intent_evaluator import IntentEvaluator

        class _MockPred:
            def __init__(self, l1, l2, route, conf):
                self.intent_l1 = SimpleNamespace(value=l1)
                self.intent_l2 = SimpleNamespace(value=l2)
                self.route_decision = route
                self.confidence = conf
                self.reason = "rule"

        class _MockClassifier:
            def classify(self, query: str):
                if "拒答" in query:
                    return _MockPred("Refusal", "None", "refuse", 0.9)
                return _MockPred("Knowledge Query", "Concept", "kb_only", 0.5)

        ev = IntentEvaluator(_MockClassifier())  # type: ignore[arg-type]
        empty = ev.evaluate([])
        assert empty["l1_accuracy"] == 0.0 and empty["route_accuracy"] == 0.0

        dataset = [
            {"query": "什么是RAG", "intent_l1": "Knowledge Query", "intent_l2": "Concept"},
            {"query": "请拒答本题", "intent_l1": "Refusal", "intent_l2": "Other", "should_refuse": True},
        ]
        res = ev.evaluate(dataset)
        assert res["l1_accuracy"] == 1.0
        assert res["l2_accuracy"] == 0.5
        assert res["route_accuracy"] == 1.0
        assert len(res["low_confidence_cases"]) == 1
        assert len(res["error_cases"]) == 1
        ev.print_report(res)


# ---------------------------------------------------------------------------
# 5. MultiAgentMetrics & LLMJudge（tmp feedback log）
# ---------------------------------------------------------------------------
class TestMultiAgentMetricsAndJudge:
    def test_multi_agent_metrics_lifecycle(self):
        from src.evaluation.multi_agent_metrics import MultiAgentMetrics

        m = MultiAgentMetrics()
        assert m.collaboration.calculate_metrics()["total_agents_called"] == 0
        assert m.communication.calculate_metrics()["api_calls"] == 0

        m.collaboration.log_agent_execution("a1", 0.0, 2.0, True)
        m.collaboration.log_agent_execution("a2", 0.0, 2.0, False)
        m.communication.log_token_usage("a1", "gpt-3.5-turbo", 1000, 500)
        m.communication.log_api_call("a1", "search", 0.4, True)
        m.decision.log_routing_decision("q1", "kb_only", "kb_only", 0.8)
        m.decision.log_agent_decision("a1", "ok", True, 0.9)

        all_m = m.get_all_metrics()
        assert all_m["collaboration"]["parallelism"] == 2.0
        assert all_m["communication"]["total_tokens"] == 1500
        assert all_m["decision"]["routing_accuracy"] == 1.0

        rep = m.generate_report()
        assert "Multi-Agent 评测报告" in rep and "a1" in rep
        m.clear()
        assert m.get_all_metrics()["collaboration"]["total_agents_called"] == 0

    def test_llm_judge_and_feedback_isolated(self, monkeypatch, tmp_path):
        import src.evaluation.llm_judge as lj

        monkeypatch.setattr(lj, "FEEDBACK_LOG_PATH", tmp_path / "feedback.json")
        lj.record_feedback("问题1", "回答1", "up", mode="enhanced")
        lj.record_feedback("问题2", "回答2", "down", mode="enhanced")
        stats = lj.get_feedback_stats()
        assert stats == {"total": 2, "up": 1, "down": 1, "satisfaction_rate": 50.0}

        class _JudgeLLM:
            def invoke(self, _msgs):
                return SimpleNamespace(content="8.5")

        judge = lj.LLMJudge()
        monkeypatch.setattr(judge, "_get_llm", lambda: _JudgeLLM())
        res = judge.evaluate("q", "ans [1]", reference="ref", context="ctx " * 20)
        assert res["overall"] == 8.5
        batch = judge.batch_evaluate([{"query": "q", "actual_answer": "ans [1]", "category": "c", "difficulty": "easy"}])
        # 无 reference 时 _eval_completeness 固定返回 7.0 -> (8.5*4 + 7.0) / 5 = 8.2
        assert batch["total_evaluated"] == 1 and batch["avg_by_category"]["c"] == 8.2
        assert judge.batch_evaluate([])["avg_overall"] == 0


# ---------------------------------------------------------------------------
# 6. WebAuth（完全隔离在 tmp_path）
# ---------------------------------------------------------------------------
class TestWebAuth:
    def test_user_create_auth_and_token_lifecycle(self, monkeypatch, tmp_path):
        import src.security.web_auth as wa

        monkeypatch.setattr(wa, "DATA_DIR", tmp_path)
        monkeypatch.setattr(wa, "USERS_FILE", tmp_path / "users.json")
        monkeypatch.setattr(wa, "SECRET_FILE", tmp_path / ".session_secret")
        monkeypatch.setenv("DEEP_RAG_SESSION_SECRET", "unit-test-secret-key")
        monkeypatch.setenv("DEEP_RAG_WEB_AUTH", "on")

        assert wa.is_web_auth_enabled() is True
        monkeypatch.setenv("DEEP_RAG_WEB_AUTH", "off")
        assert wa.is_web_auth_enabled() is False

        ok, _ = wa.create_user("ab", "12345678")
        assert ok is False
        ok, _ = wa.create_user("alice_01", "short")
        assert ok is False

        ok, err = wa.create_user("alice_01", "StrongPass123!")
        assert ok is True and err == ""
        ok_dup, _ = wa.create_user("alice_01", "StrongPass123!")
        assert ok_dup is False

        assert wa.authenticate("alice_01", "StrongPass123!") is True
        assert wa.authenticate("alice_01", "WrongPass!") is False
        assert wa.authenticate("nobody", "StrongPass123!") is False

        tok = wa.issue_token("alice_01")
        assert wa.verify_token(tok) == "alice_01"
        assert wa.verify_token(tok[:-1] + ("A" if tok[-1] != "A" else "B")) is None
        assert wa.verify_token("no-dot-token") is None

        # 过期 token
        expired_payload = wa._b64(json.dumps({"u": "alice_01", "exp": int(time.time()) - 10}).encode())
        import hashlib, hmac
        sig = wa._b64(hmac.new(wa._secret(), expired_payload.encode(), hashlib.sha256).digest())
        assert wa.verify_token(f"{expired_payload}.{sig}") is None


# ---------------------------------------------------------------------------
# 7. Guards & LatencyGuard
# ---------------------------------------------------------------------------
class TestGuardsAndLatencyGuard:
    def test_latency_guard_full_transitions(self):
        from src.reliability import latency_guard as lg

        lg.reset()
        assert lg.record(-1.0) is False
        for _ in range(5):
            assert lg.record(30.0) is False  # 样本 <6 不降载
        assert lg.record(30.0) is True  # 第 6 个慢请求 -> 降载
        snap = lg.snapshot()
        assert snap["degraded"] is True and snap["samples"] == 6 and snap["slow"] == 6
        lg.reset()
        assert lg.is_degraded() is False and lg.snapshot()["samples"] == 0

    def test_guards_auto_route_domain_mismatch_and_empty_answer(self, monkeypatch):
        from src.rag import guards

        # 自动换库
        monkeypatch.setattr(
            "src.retrieval.collection_router.collection_conflicts_with_query",
            lambda _q, _c: (True, "域冲突", "proj_psychology"),
        )
        col, notes = guards._auto_route_collection("INTJ 是什么", "proj_thesis")
        assert col == "proj_psychology" and notes

        # 域不匹配拒答
        monkeypatch.setattr(
            "src.retrieval.collection_router.docs_match_query_domain",
            lambda _q, _d, min_hits=1: False,
        )
        refused = guards._guard_domain_mismatch("INTJ", {"graded_docs": [{"grade": "relevant", "content": "卷积网络"}]})
        assert refused["no_knowledge"] is True and refused["citations"] == []

        # 今日新闻格式化
        ans, cites = guards._format_today_news_answer(
            "今日新闻",
            [{"source": "https://example.com/1", "content": "摘要", "metadata": {"title": "头条A", "date": "2026-12-19"}}],
            "2026-12-19",
        )
        assert "2026-12-19" in ans and len(cites) == 1

        # 空答案兜底拒答
        fallback = guards._ensure_answer_or_refuse("一般性未知问题", {"answer": "", "relevant_count": 0})
        assert fallback["no_knowledge"] is True and fallback["answer"]
