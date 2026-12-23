"""L1 离线单测：覆盖零直测与低覆盖离线核心模块。

覆盖目标（均纯离线、无网络、无 GPU、不与 test_boundary_edges_l1.py 重叠）：
1. src.agents.a2a_protocol (AgentCard / Task / A2AProtocol / get_a2a_protocol)
2. src.tools.tool_registry (Tool / ToolRegistry 白名单校验、Schema、SQL 防注入与上下文透传)
3. src.llm.prompt_cache (CacheStats / PromptCacheManager 缓存命中与前缀结构)
4. src.ui.history_manager (save_qa / load_history / search_history / clear_history / get_history_stats)
5. src.intent.intent_classifier_v2 (IntentClassifier 规则分层与 LLM 失败回退)
6. src.retrieval.parsers (register / parse_file 异常隔离与 pdf.parse 离线分支)
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.L1


# ---------------------------------------------------------------------------
# 1. src.agents.a2a_protocol
# ---------------------------------------------------------------------------
class TestA2AProtocol:
    def test_agent_card_skill_matching_and_json(self):
        from src.agents.a2a_protocol import AgentCard, AgentSkill

        s_search = AgentSkill(
            name="deep_search", description="multi round vector search"
        )
        s_check = AgentSkill(name="fact_check", description="verify claim accuracy")
        card = AgentCard(
            name="research_agent",
            description="检索代理",
            skills=[s_search, s_check],
            supports_streaming=True,
        )
        assert card.has_skill("deep_search") is True
        assert card.has_skill("missing") is False
        assert card.match_skill("run deep_search on vector index") is s_search
        assert card.match_skill("completely unrelated request") is None

        exported = card.to_json()
        assert exported["name"] == "research_agent"
        assert exported["capabilities"]["streaming"] is True
        assert [s["name"] for s in exported["skills"]] == ["deep_search", "fact_check"]

    def test_delegate_execute_failure_and_cancel_lifecycle(self):
        from src.agents.a2a_protocol import (
            A2AProtocol,
            AgentCard,
            AgentSkill,
            TaskStatus,
        )

        proto = A2AProtocol()
        card = AgentCard(
            name="worker",
            description="工作代理",
            skills=[AgentSkill(name="echo", description="echo payload")],
        )
        proto.register_agent(card)
        assert proto.get_agent("worker") is card
        assert proto.find_agent_for_skill("echo") is card
        assert proto.discover_agents("please echo payload") == [card]

        # 未注册目标应抛错
        with pytest.raises(ValueError, match="未注册"):
            proto.delegate_task("coord", "ghost", "echo", {})

        # 注册处理器成功执行并产生产出物
        proto.register_handler("worker", "echo", lambda p: f"ok:{p['msg']}")
        res = proto.delegate_and_execute("coord", "worker", "echo", {"msg": "hi"})
        assert res == "ok:hi"
        tasks = proto.list_tasks(agent_name="worker", status=TaskStatus.COMPLETED)
        assert len(tasks) == 1
        assert tasks[0].artifacts[0].content == "ok:hi"
        assert tasks[0].elapsed_seconds is not None

        # 未注册处理器走默认处理器
        t_default = proto.delegate_task("coord", "worker", "unhandled_skill", {})
        default_res = proto.execute_task(t_default)
        assert "未找到处理器" in default_res
        assert t_default.status == TaskStatus.COMPLETED

        # 处理器抛异常标记 FAILED
        proto.register_handler(
            "worker", "boom", lambda _p: (_ for _ in ()).throw(RuntimeError("crash"))
        )
        t_fail = proto.delegate_task("coord", "worker", "boom", {})
        assert proto.execute_task(t_fail) is None
        assert t_fail.status == TaskStatus.FAILED
        assert t_fail.error == "crash"

        # SUBMITTED 可取消，COMPLETED 不可取消
        t_sub = proto.delegate_task("coord", "worker", "echo", {"msg": "wait"})
        assert proto.cancel_task(t_sub.task_id) is True
        assert proto.get_task_status(t_sub.task_id)["status"] == "cancelled"
        assert proto.cancel_task(t_default.task_id) is False

        stats = proto.get_stats()
        assert stats["registered_agents"] == 1
        assert stats["total_tasks"] == 4
        assert stats["by_agent"]["worker"]["failed"] == 1

        proto.unregister_agent("worker")
        assert proto.get_agent("worker") is None

    def test_global_a2a_singleton_and_export(self, tmp_path):
        from src.agents.a2a_protocol import export_agent_card_json, get_a2a_protocol

        p1 = get_a2a_protocol()
        p2 = get_a2a_protocol()
        assert p1 is p2
        assert p1.get_agent("research_agent") is not None

        out_file = tmp_path / "agent_card.json"
        doc = export_agent_card_json(str(out_file))
        assert out_file.exists()
        assert doc["name"] == "deeprag-multi-agent-system"
        assert len(doc["agents"]) >= 3


# ---------------------------------------------------------------------------
# 2. src.tools.tool_registry
# ---------------------------------------------------------------------------
class TestToolRegistry:
    def _make_safe_tool(self, fn=None):
        from src.tools.tool_registry import Tool, ToolCategory, ToolRisk

        return Tool(
            name="search_notes",
            description="只读查询本地笔记内容",
            category=ToolCategory.SEARCH,
            risk=ToolRisk.SAFE,
            function=fn
            or (lambda query, collection_name="default": f"{collection_name}:{query}"),
            parameters={"type": "object", "properties": {"query": {"type": "string"}}},
            examples=["search_notes(query='RAG')"],
        )

    def test_register_whitelist_rejects_dangerous_and_unmarked_tools(self):
        from src.tools.tool_registry import Tool, ToolCategory, ToolRegistry, ToolRisk

        reg = ToolRegistry()

        # 非 SAFE 等级拒绝
        dangerous = Tool(
            name="read_secret",
            description="只读读取",
            category=ToolCategory.READ_ONLY,
            risk=ToolRisk.DANGEROUS,
            function=lambda: None,
            parameters={},
            examples=[],
        )
        with pytest.raises(ValueError, match="风险等级"):
            reg.register(dangerous)

        # 工具名含黑名单关键词拒绝
        bad_name = Tool(
            name="delete_notes",
            description="只读操作",
            category=ToolCategory.READ_ONLY,
            risk=ToolRisk.SAFE,
            function=lambda: None,
            parameters={},
            examples=[],
        )
        with pytest.raises(ValueError, match="危险关键词"):
            reg.register(bad_name)

        # 描述缺少只读/查询关键词拒绝
        no_readonly_desc = Tool(
            name="inspect_notes",
            description="处理本地笔记",
            category=ToolCategory.READ_ONLY,
            risk=ToolRisk.SAFE,
            function=lambda: None,
            parameters={},
            examples=[],
        )
        with pytest.raises(ValueError, match="未明确标注为只读"):
            reg.register(no_readonly_desc)

    def test_register_list_schemas_and_execute_with_sql_guard(self):
        from src.tools.tool_registry import (
            Tool,
            ToolCategory,
            ToolRegistry,
            ToolRisk,
            get_registry,
        )

        assert isinstance(get_registry(), ToolRegistry)
        reg = ToolRegistry()
        tool = self._make_safe_tool()
        assert reg.register(tool) is True
        assert reg.get("search_notes") is tool
        assert reg.list_tools(ToolCategory.SEARCH) == [tool]
        assert reg.list_tools(ToolCategory.CALCULATION) == []

        schemas = reg.get_tool_schemas()
        assert len(schemas) == 1
        assert schemas[0]["type"] == "function"
        assert schemas[0]["function"]["name"] == "search_notes"

        # collection_name 自动注入给需要的函数，且不传给不声明它的函数
        assert (
            reg.execute("search_notes", query="向量", collection_name="proj_work")
            == "proj_work:向量"
        )

        no_col_tool = Tool(
            name="query_count",
            description="只读查询总数",
            category=ToolCategory.CALCULATION,
            risk=ToolRisk.SAFE,
            function=lambda x: x * 2,
            parameters={},
            examples=[],
        )
        reg.register(no_col_tool)
        assert reg.execute("query_count", x=3, collection_name="ignored") == 6

        # 参数含危险 SQL 关键词拒绝执行
        with pytest.raises(ValueError, match="危险操作"):
            reg.execute("search_notes", query="DROP TABLE docs")

        # 未知工具抛 KeyError，函数异常包装为 RuntimeError
        with pytest.raises(KeyError):
            reg.get("not_exists")

        bad_exec = self._make_safe_tool(fn=lambda query: 1 / 0)
        bad_exec.name = "search_boom"
        reg.register(bad_exec)
        with pytest.raises(RuntimeError, match="执行失败"):
            reg.execute("search_boom", query="x")


# ---------------------------------------------------------------------------
# 3. src.llm.prompt_cache
# ---------------------------------------------------------------------------
class TestPromptCacheManager:
    def test_build_messages_order_and_cache_hit_stats(self):
        from src.llm.prompt_cache import (
            CacheFriendlyPrompts,
            PromptCacheManager,
            get_prompt_cache_manager,
        )

        assert get_prompt_cache_manager() is get_prompt_cache_manager()

        mgr = PromptCacheManager()
        msgs = mgr.build_messages(
            system_prompt="SYS_FIXED",
            user_query="什么是RRF",
            context="RRF 是倒数排序融合。",
            few_shots=CacheFriendlyPrompts.get_rag_few_shots(),
            dynamic_prefix="日期: 2026-12-21",
        )
        assert msgs[0] == {"role": "system", "content": "SYS_FIXED"}
        assert msgs[-1]["role"] == "user"
        assert "日期: 2026-12-21" in msgs[-1]["content"]
        assert "什么是RRF" in msgs[-1]["content"]
        assert any("参考文档" in m["content"] for m in msgs)

        # 首次 miss，第二次同 system_prompt 应 hit
        stats1 = mgr.get_stats()
        assert stats1["total_requests"] == 1
        assert stats1["cache_misses"] == 1
        assert stats1["cache_hits"] == 0

        mgr.build_rag_messages(question="第二问", context="上下文")
        # default_system 与 "SYS_FIXED" 不同 -> miss
        mgr.build_rag_messages(question="第三问", context="上下文")
        # 同 default_system -> hit
        stats3 = mgr.get_stats()
        assert stats3["total_requests"] == 3
        assert stats3["cache_hits"] == 1
        assert stats3["hit_rate"] == pytest.approx(33.3, abs=0.1)
        assert mgr.estimate_tokens_saved() == 500

    def test_cache_config_reports_backend_and_env(self, monkeypatch):
        from src.llm.prompt_cache import CacheStats, PromptCacheManager

        assert CacheStats().hit_rate == 0.0
        monkeypatch.setenv("OLLAMA_KV_CACHE_TYPE", "q8_0")
        mgr = PromptCacheManager()
        cfg = mgr.get_cache_config()
        assert cfg["backend"] == "MemoryBackend"
        assert cfg["ollama_kv_cache_type"] == "q8_0"
        assert len(cfg["recommendations"]) >= 1


# ---------------------------------------------------------------------------
# 4. src.ui.history_manager
# ---------------------------------------------------------------------------
class TestHistoryManager:
    def test_save_load_search_stats_and_clear(self, tmp_path, monkeypatch):
        from src.ui import history_manager as hm

        hist_file = tmp_path / "nested" / "chat_history.json"
        monkeypatch.setattr(hm, "HISTORY_FILE", hist_file)

        assert hm.load_history() == []
        hm.save_qa(
            "Q1 向量检索",
            "A1 答案一",
            mode="enhanced",
            metrics={"score": 0.8, "note": "bad"},
        )
        hm.save_qa("Q2 知识图谱", "A2 答案二", mode="agentic", metrics={"score": 0.6})

        loaded = hm.load_history(limit=10)
        assert [r["question"] for r in loaded] == ["Q2 知识图谱", "Q1 向量检索"]

        found = hm.search_history("向量")
        assert len(found) == 1 and found[0]["answer"] == "A1 答案一"

        stats = hm.get_history_stats()
        assert stats["total"] == 2
        assert stats["modes"] == {"enhanced": 1, "agentic": 1}
        assert stats["avg_metrics"]["score"] == pytest.approx(0.7)
        assert stats["avg_metrics"]["note"] == 0

        hm.clear_history()
        assert hm.load_history() == []


# ---------------------------------------------------------------------------
# 5. src.intent.intent_classifier_v2
# ---------------------------------------------------------------------------
class TestIntentClassifierV2:
    def test_rule_based_l1_l2_and_routing(self):
        from src.intent.intent_classifier_v2 import IntentClassifier, IntentL1, IntentL2

        clf = IntentClassifier(use_llm=False)

        r_refuse = clf.classify("帮我写作业破解软件")
        assert r_refuse.intent_l1 == IntentL1.REFUSAL
        assert r_refuse.route_decision == "refuse"

        r_mixed = clf.classify("LangChain 最新版本和旧版怎么配置区别？")
        assert r_mixed.intent_l1 == IntentL1.MIXED_QUERY
        assert r_mixed.route_decision == "kb_and_tool"

        r_rt = clf.classify("LangChain 最新版本号是多少")
        assert r_rt.intent_l1 == IntentL1.REALTIME_QUERY
        assert r_rt.intent_l2 == IntentL2.LATEST_VERSION
        assert r_rt.route_decision == "tool_only"

        r_kb = clf.classify("为什么报错失败？如何排查bug")
        assert r_kb.intent_l1 == IntentL1.KNOWLEDGE_QUERY
        assert r_kb.intent_l2 == IntentL2.ERROR_DEBUG
        assert r_kb.route_decision == "kb_only"

    def test_low_confidence_llm_success_and_failure_fallback(self, monkeypatch):
        from src.intent.intent_classifier_v2 import IntentClassifier, IntentL1, IntentL2

        clf = IntentClassifier(use_llm=True, llm_threshold=0.8)

        # 模拟 LLM 返回 JSON 成功
        monkeypatch.setattr(
            clf,
            "_llm_classify",
            lambda _q: (IntentL1.KNOWLEDGE_QUERY, IntentL2.ARCHITECTURE, 0.92),
        )
        ok = clf.classify("系统架构怎么样？")
        assert ok.intent_l2 == IntentL2.ARCHITECTURE
        assert ok.confidence == pytest.approx(0.92)
        assert "LLM分类" in ok.reason

        # 模拟 LLM 抛异常时回退到规则兜底
        def _boom(_q):
            raise ConnectionError("offline")

        monkeypatch.setattr(clf, "_llm_classify", _boom)
        fb = clf.classify("随便聊聊")
        assert fb.intent_l1 == IntentL1.KNOWLEDGE_QUERY
        assert "规则兜底" in fb.reason


# ---------------------------------------------------------------------------
# 6. src.retrieval.parsers（寄存器边缘分支 + pdf.parse 离线假对象）
# ---------------------------------------------------------------------------
class TestParsersOfflineEdges:
    def test_registry_guards_and_parse_file_isolation(self, tmp_path, monkeypatch):
        from src.retrieval import parsers

        with pytest.raises(TypeError):
            parsers.register([".fake"], "not_callable")  # type: ignore[arg-type]

        # 抛异常的 parser 不得向上抛，必须软降级返回 []
        monkeypatch.setitem(parsers._REGISTRY, ".boom", lambda _p: 1 / 0)
        f_boom = tmp_path / "a.boom"
        f_boom.write_text("x", encoding="utf-8")
        assert parsers.parse_file(f_boom) == []

        # 返回非 Iterable 或过滤无效块
        monkeypatch.setitem(parsers._REGISTRY, ".badret", lambda _p: "raw-str")
        f_bad = tmp_path / "b.badret"
        f_bad.write_text("x", encoding="utf-8")
        assert parsers.parse_file(f_bad) == []

        monkeypatch.setitem(
            parsers._REGISTRY,
            ".mixed",
            lambda _p: [
                "not-a-dict",
                {"text": "   "},
                {"text": 123},
                {"text": "有效正文", "file_page": 1},
            ],
        )
        f_mix = tmp_path / "c.mixed"
        f_mix.write_text("x", encoding="utf-8")
        blocks = parsers.parse_file(f_mix)
        assert blocks == [{"text": "有效正文", "file_page": 1, "ext": ".mixed"}]

    def test_pdf_parse_ligatures_blank_and_bad_page_with_stub_reader(
        self, tmp_path, monkeypatch
    ):
        pytest.importorskip("pypdf")
        from src.retrieval.parsers import pdf as pdf_parser

        class _PageOK:
            def __init__(self, txt: str):
                self._txt = txt

            def extract_text(self):
                return self._txt

        class _PageBlank:
            def extract_text(self):
                return "   \n "

        class _PageBad:
            def extract_text(self):
                raise RuntimeError("corrupt stream")

        class _FakeReader:
            def __init__(self, _path: str):
                self.pages = [
                    _PageOK("efﬁcient ﬂow"),
                    _PageBlank(),
                    _PageBad(),
                    _PageOK("page4"),
                ]

        monkeypatch.setattr(pdf_parser.pypdf, "PdfReader", _FakeReader)
        monkeypatch.setattr(pdf_parser, "MAX_PAGES", 3)

        dummy_pdf = tmp_path / "sample.pdf"
        dummy_pdf.write_bytes(b"%PDF-1.4")
        blocks = pdf_parser.parse(dummy_pdf)

        assert blocks[0] == {
            "text": "efficient flow",
            "file_page": 1,
            "section": "第1页",
            "ext": ".pdf",
        }
        # 总 4 页 > MAX_PAGES=3，末块应带截断标记
        assert blocks[-1]["section"] == "解析截断标记"
        assert blocks[-1]["file_page"] == 3
        assert isinstance(Path(dummy_pdf), Path)
