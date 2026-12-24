"""第三波纯离线 L1 覆盖率补测与源码风险回归测试。

覆盖靶点：
1. src/tools/mcp_server.py（run_stdio reconfigure 与 detach 防关 buffer 回归 + 异常兜底）
2. src/retrieval/hallucination_aware_retriever.py（显式字段分流、Cosine 钳位与异常兜底）
3. src/agents/generator.py（系统提示词降级、压缩/缓存/ollama/reasoning/expect_json/直答与流式直答）
4. src/config.py（auto_smart/pool/failover/路由/llm_fallback_chain/set_runtime_llm/get_llm_with_fallback/env 解析）
5. src/pipeline/build.py（node_retrieve Qdrant/Chroma/HyDE/Reranker/ImportError/agentic/hybrid 与 node_generate 冲突重生/引用校验）
6. src/agents/citation_extractor.py（边界、元数据透传、zhconv、filename/fallback 模式与异常兜底）
7. src/pipeline/run.py（_maybe_record_error、_precision_re_search、precision_query 与 query_stream dialog_turns）
8. src/rag/react.py（无 LLM/LLM 异常路由与 Qdrant/Chroma/Reranker 分支）
9. src/ui/vector_db_manager.py（Chroma 回退、写保护/schema_v 降级与双后端失败）
10. src/agents/fact_checker.py（_normalize_result 与结构化校验降级全链路）
11. src/security/web_auth.py（全量 tmp_path 离线账号与签名 token 测试）
12. src/retrieval/qdrant_indexer.py（分块/指纹异常、并发错误计数、增量空变化与 prune 开关）
13. src/retrieval/agentic_tools.py（GraphSearchTool 过滤/异常与 KBStatsTool 统计降级）
"""

from __future__ import annotations

import builtins
import io
import json
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.L1


# ============================================================
# 1. src/tools/mcp_server.py（含 run_stdio 防关 buffer 回归）
# ============================================================


class TestMCPServerWave3L1:
    def test_run_stdio_reconfigure_preferred_and_keeps_streams(self, monkeypatch):
        import src.tools.mcp_server as ms

        calls = []

        class _ReconfigurableStream:
            def __init__(self, lines):
                self._lines = lines
                self.closed = False

            def reconfigure(self, **kwargs):
                calls.append(kwargs)

            def __iter__(self):
                return iter(self._lines)

            def write(self, data):
                calls.append(("write", data))
                return len(data)

            def flush(self):
                calls.append(("flush", True))

        in_stream = _ReconfigurableStream(
            ['{"jsonrpc":"2.0","id":7,"method":"ping","params":{}}\n', "\n"]
        )
        out_stream = _ReconfigurableStream([])
        monkeypatch.setattr(sys, "stdin", in_stream)
        monkeypatch.setattr(sys, "stdout", out_stream)

        ms.run_stdio()
        assert sys.stdin is in_stream
        assert sys.stdout is out_stream
        assert in_stream.closed is False
        assert out_stream.closed is False
        assert any(c == {"encoding": "utf-8", "errors": "replace"} for c in calls)
        written = "".join(
            c[1] for c in calls if isinstance(c, tuple) and c[0] == "write"
        )
        assert '"id": 7' in written

    def test_run_stdio_fallback_wrapper_detaches_without_closing_buffers(
        self, monkeypatch
    ):
        import src.tools.mcp_server as ms

        raw_in = (
            '{"jsonrpc":"2.0","id":11,"method":"ping","params":{}}\n'
            '{"jsonrpc":"2.0","id":12,"method":"boom","params":{}}\n'
            "{not json\n"
            "\n"
        ).encode("utf-8")
        in_buf = io.BytesIO(raw_in)
        out_buf = io.BytesIO()
        fake_in = SimpleNamespace(buffer=in_buf)
        fake_out = SimpleNamespace(buffer=out_buf)
        monkeypatch.setattr(sys, "stdin", fake_in)
        monkeypatch.setattr(sys, "stdout", fake_out)

        orig_handle = ms.MCPServer.handle_request

        def _flaky_handle(self, req):
            if req.get("method") == "boom":
                raise RuntimeError("boom_in_stdio")
            return orig_handle(self, req)

        monkeypatch.setattr(ms.MCPServer, "handle_request", _flaky_handle)

        ms.run_stdio()
        assert in_buf.closed is False
        assert out_buf.closed is False
        assert sys.stdin is fake_in
        assert sys.stdout is fake_out

        lines = [
            json.loads(line)
            for line in out_buf.getvalue().decode("utf-8").splitlines()
            if line.strip()
        ]
        assert len(lines) == 2
        assert lines[0]["id"] == 11 and lines[0]["result"] == {}
        assert lines[1]["error"]["code"] == -32700

    def test_mcp_error_paths(self, monkeypatch):
        import src.tools.mcp_server as ms

        rp = ms.ResourceProvider()
        monkeypatch.setattr(
            rp,
            "_get_collections",
            lambda: (_ for _ in ()).throw(RuntimeError("col err")),
        )
        assert "col err" in json.loads(rp.read("deeprag://collections"))["error"]

        import src.config as cfg

        monkeypatch.delattr(cfg, "ENABLE_WEB_FALLBACK", raising=False)
        res = json.loads(rp._get_config())
        assert "error" in res

        exec_obj = ms.ToolExecutor()
        import os.path as osp

        monkeypatch.setattr(
            osp, "abspath", lambda _p: (_ for _ in ()).throw(RuntimeError("path fail"))
        )
        exec_obj._initialized = False
        exec_obj._ensure_init()
        assert exec_obj._initialized is False


# ============================================================
# 2. src/retrieval/hallucination_aware_retriever.py
# ============================================================


class TestHallucinationAwareRetrieverWave3L1:
    def _make(self, monkeypatch, backend="qdrant", qdrant=None, chroma_client=None):
        import src.retrieval.hallucination_aware_retriever as har

        fake_model = SimpleNamespace(
            encode=lambda texts, **_k: [SimpleNamespace(tolist=lambda: [0.1, 0.2])]
        )
        fake_mc = types.ModuleType("src.ui.model_cache")
        fake_mc.get_embedding_model = lambda *_a, **_k: fake_model
        monkeypatch.setitem(sys.modules, "src.ui.model_cache", fake_mc)
        monkeypatch.setattr(har, "VECTOR_DB", backend)

        if backend == "qdrant":
            import src.retrieval.qdrant_retriever as qr

            monkeypatch.setattr(qr, "get_qdrant_retriever", lambda _name: qdrant)
        else:
            import src.config as cfg

            monkeypatch.setattr(cfg, "get_chroma_client", lambda: chroma_client)
        return har.HallucinationAwareRetriever("kb", similarity_threshold=0.5)

    def test_qdrant_explicit_fields_clamping_and_errors(self, monkeypatch):
        q = SimpleNamespace(
            search=lambda emb, top_k=10: [
                {"content": "sim_over", "source": "s1", "page": 1, "similarity": 1.25},
                {"content": "cos_eps", "source": "s2", "page": 2, "_score": 1.0000004},
                {"content": "dist_hit", "source": "s3", "page": 3, "distance": 0.25},
                {
                    "content": "vdist_hit",
                    "source": "s4",
                    "page": 4,
                    "_vector_distance": 0.2,
                },
                {"content": "bare_eps", "source": "s5", "page": 5, "score": 1.0005},
                {"content": "bare_over", "source": "s6", "page": 6, "score": 1.2},
            ]
        )
        r = self._make(monkeypatch, backend="qdrant", qdrant=q)
        results, conf = r.retrieve("q", top_k=10)
        by_src = {item["source"]: item["similarity"] for item in results}
        assert by_src["s1"] == 1.0
        assert by_src["s2"] == 1.0
        assert by_src["s3"] == pytest.approx(0.8)
        assert by_src["s4"] == pytest.approx(0.8)
        assert by_src["s5"] == 1.0
        assert "s6" not in by_src  # 裸 score=1.2 -> 1/2.2 < 0.5 保持兼容
        assert conf == "high"

        # 全部低于阈值时仍按原逻辑兜底返回前 top_k
        q.search = lambda emb, top_k=10: [
            {"content": "low", "source": "l1", "page": 1, "similarity": 0.2}
        ]
        res_low, conf_low = r.retrieve("q", top_k=1)
        assert len(res_low) == 1 and conf_low == "very_low"

        # Qdrant search 异常
        def _boom(_emb, top_k=10):
            raise RuntimeError("qdrant down")

        q.search = _boom
        assert r.retrieve("q") == ([], "no_results")

    def test_qdrant_and_chroma_init_errors_and_empty_results(self, monkeypatch):
        import src.config as cfg
        import src.retrieval.hallucination_aware_retriever as har
        import src.retrieval.qdrant_retriever as qr

        fake_mc = types.ModuleType("src.ui.model_cache")
        fake_mc.get_embedding_model = lambda *_a, **_k: SimpleNamespace(
            encode=lambda texts, **_k: [SimpleNamespace(tolist=lambda: [0.1])]
        )
        monkeypatch.setitem(sys.modules, "src.ui.model_cache", fake_mc)

        # Qdrant 构造失败
        monkeypatch.setattr(har, "VECTOR_DB", "qdrant")
        monkeypatch.setattr(
            qr,
            "get_qdrant_retriever",
            lambda _n: (_ for _ in ()).throw(RuntimeError("no q")),
        )
        r_q_err = har.HallucinationAwareRetriever("kb")
        assert r_q_err._qdrant is None and r_q_err.retrieve("q") == ([], "no_data")

        # Chroma get_collection 失败
        monkeypatch.setattr(har, "VECTOR_DB", "chromadb")
        bad_client = SimpleNamespace(
            get_collection=lambda _n: (_ for _ in ()).throw(RuntimeError("missing col"))
        )
        monkeypatch.setattr(cfg, "get_chroma_client", lambda: bad_client)
        r_c1 = har.HallucinationAwareRetriever("kb")
        assert r_c1.collection is None

        # Chroma get_chroma_client 失败
        monkeypatch.setattr(
            cfg,
            "get_chroma_client",
            lambda: (_ for _ in ()).throw(RuntimeError("client fail")),
        )
        r_c2 = har.HallucinationAwareRetriever("kb")
        assert r_c2.collection is None

        # Chroma 空结果与置信度档位全覆盖
        empty_col = SimpleNamespace(
            query=lambda **_k: {"documents": [[]], "metadatas": [[]], "distances": [[]]}
        )
        monkeypatch.setattr(
            cfg,
            "get_chroma_client",
            lambda: SimpleNamespace(get_collection=lambda _n: empty_col),
        )
        r_c3 = har.HallucinationAwareRetriever("kb")
        assert r_c3.retrieve("q") == ([], "no_results")

        assert r_c3._classify_confidence(0.85) == "very_high"
        assert r_c3._classify_confidence(0.75) == "high"
        assert r_c3._classify_confidence(0.65) == "medium"
        assert r_c3._classify_confidence(0.55) == "low"
        assert r_c3._classify_confidence(0.30) == "very_low"
        assert r_c3._compute_overall_confidence([]) == "no_results"
        assert r_c3._compute_overall_confidence([{"similarity": 0.65}]) == "medium"
        assert r_c3._compute_overall_confidence([{"similarity": 0.55}]) == "low"
        assert r_c3._compute_overall_confidence([{"similarity": 0.30}]) == "very_low"


# ============================================================
# 3. src/agents/generator.py
# ============================================================


class TestGeneratorWave3L1:
    def test_prompt_builders_and_cfg_fallback(self, monkeypatch):
        import src.agents.generator as gen

        # _cfg 异常处理
        real_import = builtins.__import__

        def _deny_cfg(name, *args, **kwargs):
            if name == "src.config":
                raise RuntimeError("cfg boom")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _deny_cfg)
        assert gen._cfg("ANY", 99) == 99
        monkeypatch.setattr(builtins, "__import__", real_import)

        # _prompt_templates_available=False + PromptManager 成功与失败
        monkeypatch.setattr(gen, "_prompt_templates_available", False)
        assert gen._build_system_prompt_with_templates() == gen._FALLBACK_SYSTEM_PROMPT

        fake_pm = types.ModuleType("src.tools.modules.prompt_manager")
        fake_pm.get_pipeline_prompt = lambda _k: "自定义模板"
        monkeypatch.setitem(sys.modules, "src.tools.modules.prompt_manager", fake_pm)
        assert "自定义模板" in gen._get_system_prompt()

        fake_pm.get_pipeline_prompt = lambda _k: (_ for _ in ()).throw(
            RuntimeError("pm err")
        )
        assert "知识库问答专家" in gen._get_system_prompt()

        # PromptBuilder 抛错回落
        monkeypatch.setattr(gen, "_prompt_templates_available", True)
        monkeypatch.setattr(
            gen,
            "PromptBuilder",
            lambda _name: (_ for _ in ()).throw(RuntimeError("builder err")),
        )
        assert gen._build_system_prompt_with_templates() == gen._FALLBACK_SYSTEM_PROMPT

    def test_generate_answer_online_ollama_cache_json_and_degrade(self, monkeypatch):
        import src.agents.generator as gen

        docs = [
            {
                "doc_id": "1",
                "source": "a.md",
                "page": 1,
                "content": "DeepRAG 向量检索。",
                "relevance_score": 0.9,
            }
        ]
        monkeypatch.setattr(gen, "get_cached_llm_response", lambda _k: None)
        monkeypatch.setattr(gen, "set_cached_llm_response", lambda _k, _v: None)

        # 压缩器无标记 + prompt_cache 返回含 assistant 消息
        fake_comp = types.ModuleType("src.llm.prompt_compressor")
        fake_comp.get_compressor = lambda: SimpleNamespace(
            compress=lambda q, d, max_tokens=400: "没有文档标记的文本"
        )
        monkeypatch.setitem(sys.modules, "src.llm.prompt_compressor", fake_comp)
        monkeypatch.setattr(gen, "_prompt_cache_available", True)
        monkeypatch.setattr(
            gen,
            "get_prompt_cache_manager",
            lambda: SimpleNamespace(
                build_messages=lambda **_k: [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "usr"},
                    {"role": "assistant", "content": "ast"},
                ]
            ),
        )
        fake_llm = SimpleNamespace(
            current_provider="zhipu",
            invoke=lambda _m: SimpleNamespace(
                content='{"ok": true}', additional_kwargs={}
            ),
        )
        monkeypatch.setattr(gen, "get_llm", lambda **_k: fake_llm)
        import src.config as cfg

        monkeypatch.setattr(cfg, "LLM_BACKEND", "zhipu")
        auto_sel = types.ModuleType("src.llm.auto_selector")
        auto_sel.set_last_used_model = lambda *_a, **_k: (_ for _ in ()).throw(
            RuntimeError("stat err")
        )
        monkeypatch.setitem(sys.modules, "src.llm.auto_selector", auto_sel)

        res_json = gen.generate_answer("问题", docs, expect_json=True)
        assert res_json["answer"] == {"ok": True}

        # 非 JSON 触发 json_parse_failed
        fake_llm.invoke = lambda _m: SimpleNamespace(
            content="不是合法JSON内容", additional_kwargs={}
        )
        res_bad_json = gen.generate_answer("问题", docs, expect_json=True)
        assert (
            res_bad_json["error"] is True
            and "json_parse_failed" in res_bad_json["reason"]
        )

        # 压缩器抛错 + _prompt_cache_available=False + reasoning_content 兜底
        fake_comp.get_compressor = lambda: SimpleNamespace(
            compress=lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("comp err"))
        )
        monkeypatch.setattr(gen, "_prompt_cache_available", False)
        fake_llm.invoke = lambda _m: SimpleNamespace(
            content="",
            additional_kwargs={"reasoning_content": "第一行\n第二行\n最终结论在这里"},
        )
        res_rc = gen.generate_answer("问题", docs, prior_context="前轮上下文")
        assert "最终结论在这里" in res_rc["answer"]

        # 空 LLM 输出触发重试并离线降级
        fake_llm.invoke = lambda _m: SimpleNamespace(content=" ", additional_kwargs={})
        monkeypatch.setattr(gen, "retry_with_backoff", lambda **_k: (lambda fn: fn))
        # 直接测已装饰分支：覆盖函数内部 time.sleep 加快执行
        import time as _time

        monkeypatch.setattr(_time, "sleep", lambda _s: None)
        res_deg = gen.generate_answer("问题", docs)
        assert res_deg.get("degraded") is True and res_deg.get("error") is True

        # Ollama 分支：正文 / thinking / 空
        monkeypatch.setattr(cfg, "LLM_BACKEND", "ollama")
        monkeypatch.setattr(cfg, "LLM_MODEL", "qwen3:2b")
        fake_ol = types.ModuleType("src.llm.ollama_helper")
        monkeypatch.setitem(sys.modules, "src.llm.ollama_helper", fake_ol)

        fake_ol.ollama_chat = lambda *_a, **_k: ("足够长的Ollama正文回答", "")
        assert "Ollama正文" in gen.generate_answer("问题", docs)["answer"]

        fake_ol.ollama_chat = lambda *_a, **_k: ("", "思考过程1\n思考结论2")
        assert "思考结论2" in gen.generate_answer("问题", docs)["answer"]

        fake_ol.ollama_chat = lambda *_a, **_k: ("", "")
        assert "未返回有效内容" in gen.generate_answer("问题", docs)["answer"]

    def test_generate_stream_and_direct_answers(self, monkeypatch):
        import src.agents.generator as gen
        import src.config as cfg

        docs = [
            {
                "doc_id": "1",
                "source": "d.md",
                "page": 1,
                "content": "DeepRAG 流式输出。",
                "relevance_score": 0.8,
            }
        ]

        # generate_answer_stream: 空文档、TypeError、llm is None
        assert "未找到可靠依据" in "".join(gen.generate_answer_stream("q", []))

        def _get_llm_old(temperature=0.0):
            return None

        monkeypatch.setattr(gen, "get_llm", _get_llm_old)
        assert "d.md" in "".join(gen.generate_answer_stream("q", docs))

        # 正常流式 + record_latency 异常吞掉
        auto_sel = types.ModuleType("src.llm.auto_selector")
        auto_sel.record_latency = lambda *_a, **_k: (_ for _ in ()).throw(
            RuntimeError("lat err")
        )
        auto_sel.set_last_used_model = lambda *_a, **_k: (_ for _ in ()).throw(
            RuntimeError("stat err")
        )
        monkeypatch.setitem(sys.modules, "src.llm.auto_selector", auto_sel)

        class _StreamLLM:
            current_provider = "zhipu"

            def __init__(
                self, chunks, invoke_res=None, fail_stream=False, fail_invoke=False
            ):
                self._chunks = chunks
                self._invoke_res = invoke_res
                self._fail_stream = fail_stream
                self._fail_invoke = fail_invoke

            def stream(self, _messages):
                if self._fail_stream:
                    raise RuntimeError("stream boom")
                return iter(self._chunks)

            def invoke(self, _messages):
                if self._fail_invoke:
                    raise RuntimeError("invoke boom")
                return self._invoke_res

        llm_ok = _StreamLLM([SimpleNamespace(content="你好", additional_kwargs={})])
        monkeypatch.setattr(gen, "get_llm", lambda **_k: llm_ok)
        assert (
            "".join(gen.generate_answer_stream("q", docs, prior_context="p")) == "你好"
        )

        # 仅 reasoning_content
        llm_rc = _StreamLLM(
            [
                SimpleNamespace(
                    content="",
                    additional_kwargs={"reasoning_content": "推理行1\n结论行2"},
                )
            ]
        )
        monkeypatch.setattr(gen, "get_llm", lambda **_k: llm_rc)
        assert "结论行2" in "".join(gen.generate_answer_stream("q", docs))

        # 空流 -> 离线兜底
        llm_empty = _StreamLLM([])
        monkeypatch.setattr(gen, "get_llm", lambda **_k: llm_empty)
        assert "d.md" in "".join(gen.generate_answer_stream("q", docs))

        # 流式抛错 -> 离线兜底
        llm_fail = _StreamLLM([], fail_stream=True)
        monkeypatch.setattr(gen, "get_llm", lambda **_k: llm_fail)
        assert "d.md" in "".join(gen.generate_answer_stream("q", docs))

        # generate_direct_answer: ollama / none / normal / exception
        monkeypatch.setattr(cfg, "LLM_BACKEND", "ollama")
        monkeypatch.setattr(cfg, "LLM_MODEL", "qwen3:2b")
        fake_ol = types.ModuleType("src.llm.ollama_helper")
        fake_ol.ollama_chat = lambda *_a, **_k: ("直接回答OK", "")
        monkeypatch.setitem(sys.modules, "src.llm.ollama_helper", fake_ol)
        assert gen.generate_direct_answer("嗨") == "直接回答OK"

        fake_ol.ollama_chat = lambda *_a, **_k: ("", "")
        assert "没有理解" in gen.generate_direct_answer("嗨")

        monkeypatch.setattr(cfg, "LLM_BACKEND", "zhipu")
        monkeypatch.setattr(gen, "get_llm", lambda **_k: None)
        assert "没有可用的LLM" in gen.generate_direct_answer("嗨")

        monkeypatch.setattr(
            gen,
            "get_llm",
            lambda **_k: _StreamLLM([], invoke_res=SimpleNamespace(content="云端直答")),
        )
        assert gen.generate_direct_answer("嗨") == "云端直答"

        monkeypatch.setattr(
            gen,
            "get_llm",
            lambda **_k: (_ for _ in ()).throw(RuntimeError("direct err")),
        )
        assert "暂时不可用" in gen.generate_direct_answer("嗨")

        # generate_direct_answer_stream: none / ok / stream fail->invoke ok / both fail
        monkeypatch.setattr(gen, "get_llm", lambda **_k: None)
        assert "没有可用的LLM" in "".join(gen.generate_direct_answer_stream("嗨"))

        monkeypatch.setattr(
            gen,
            "get_llm",
            lambda **_k: _StreamLLM([SimpleNamespace(content="流式直答")]),
        )
        assert "".join(gen.generate_direct_answer_stream("嗨")) == "流式直答"

        monkeypatch.setattr(
            gen,
            "get_llm",
            lambda **_k: _StreamLLM(
                [], invoke_res=SimpleNamespace(content="非流式兜底"), fail_stream=True
            ),
        )
        assert "".join(gen.generate_direct_answer_stream("嗨")) == "非流式兜底"

        monkeypatch.setattr(
            gen,
            "get_llm",
            lambda **_k: _StreamLLM([], fail_stream=True, fail_invoke=True),
        )
        assert "未返回有效回答" in "".join(gen.generate_direct_answer_stream("嗨"))


# ============================================================
# 4. src/config.py
# ============================================================


class TestConfigWave3L1:
    def test_builders_routing_failover_and_env_helpers(self, monkeypatch, tmp_path):
        import urllib.request

        import src.config as cfg
        import src.llm.auto_selector as auto_sel
        import src.llm.key_pool as kp

        orig_backend, orig_model = cfg.LLM_BACKEND, cfg.LLM_MODEL
        orig_runtime = dict(cfg._RUNTIME_LLM)
        try:
            # _env_* 解析
            monkeypatch.setenv("_TEST_INT", "bad")
            monkeypatch.setenv("_TEST_FLT", "bad")
            monkeypatch.setenv("_TEST_BOOL", "YES")
            assert cfg._env_int("_TEST_INT", 7) == 7
            assert cfg._env_float("_TEST_FLT", 1.5) == 1.5
            assert cfg._env_bool("_TEST_BOOL", False) is True
            monkeypatch.delenv("_TEST_BOOL", raising=False)
            assert cfg._env_bool("_TEST_BOOL", True) is True

            # get_embedding_dim（隔离 sentence_transformers，防止向 huggingface.co 建连）
            assert cfg.get_embedding_dim("BAAI/bge-base-zh-v1.5") == 768
            monkeypatch.setitem(
                sys.modules,
                "sentence_transformers",
                SimpleNamespace(
                    SentenceTransformer=lambda _name: (_ for _ in ()).throw(
                        OSError("offline test")
                    )
                ),
            )
            with pytest.raises(ValueError):
                cfg.get_embedding_dim("nonexistent/embed-model-xyz")

            # _build_openai_compatible mock
            fake_llm = SimpleNamespace(tag="ok")
            monkeypatch.setattr(
                cfg, "_build_openai_compatible", lambda *a, **k: fake_llm
            )

            # _build_pool_only / _build_pool_chain / _build_amd / _build_modelscope / _build_openrouter / _build_openai / _build_none
            entry_z = SimpleNamespace(
                provider="zhipu",
                model="glm-4",
                api_key="k1",
                base_url="http://x",
                slot_id="s1",
            )
            entry_o = SimpleNamespace(
                provider="openrouter",
                model="org/m",
                api_key="k2",
                base_url="http://y",
                slot_id="s2",
            )
            monkeypatch.setattr(kp, "get_env_key_pool", lambda provider=None: [])
            monkeypatch.setattr(kp, "is_slot_available", lambda sid: sid != "s_cool")
            assert cfg._build_pool_only(0.1) is None

            monkeypatch.setattr(
                kp, "get_env_key_pool", lambda provider=None: [entry_z, entry_o]
            )
            assert cfg._build_pool_only(0.1) is not None
            chain = cfg._build_pool_chain(
                0.1, primary_provider="openrouter", primary_model="org/p"
            )
            assert chain[0][0].startswith("s2|org/p")
            assert cfg._build_amd(0.1) is fake_llm
            assert cfg._build_modelscope(0.1) is fake_llm
            monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "or-key")
            monkeypatch.setattr(cfg, "LLM_MODEL", "bare-name")
            assert cfg._build_openrouter(0.1) is fake_llm
            assert cfg._build_openai(0.1) is fake_llm
            assert cfg._build_none(0.1) is None

            # _build_auto_smart
            monkeypatch.setattr(auto_sel, "rank_candidates", lambda **_k: [])
            assert cfg._build_auto_smart(0.1) is None
            cand = SimpleNamespace(
                label="z:glm",
                provider="zhipu",
                model="glm-4-flash",
                api_key="k",
                base_url="http://z",
            )
            monkeypatch.setattr(auto_sel, "rank_candidates", lambda **_k: [cand])
            assert cfg._build_auto_smart(0.1) is not None

            # _build_runtime_failover
            monkeypatch.setattr(cfg, "ZHIPU_API_KEY", "zk")
            monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "ok")
            fo = cfg._build_runtime_failover(0.1, fake_llm)
            assert fo is not None

            # _resolve_backend 覆盖 pool / unknown pool / openai / lmstudio / ollama 200 / error
            monkeypatch.setattr(cfg, "ANTHROPIC_API_KEY", "")
            monkeypatch.setattr(cfg, "ZHIPU_API_KEY", "")
            monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "")
            monkeypatch.setattr(cfg, "OPENAI_API_KEY", "")
            monkeypatch.setattr(
                kp,
                "get_env_key_pool",
                lambda provider=None: [SimpleNamespace(provider="custom_unknown")],
            )
            assert cfg._resolve_backend("auto") == "pool"

            monkeypatch.setattr(kp, "get_env_key_pool", lambda provider=None: [])
            monkeypatch.setattr(cfg, "OPENAI_API_KEY", "oa-key")
            assert cfg._resolve_backend("auto") == "openai"

            monkeypatch.setattr(cfg, "OPENAI_API_KEY", "")
            monkeypatch.setattr(cfg, "LLM_MODEL", "google/gemma-test")
            assert cfg._resolve_backend("auto") == "lmstudio"

            monkeypatch.setattr(cfg, "LLM_MODEL", "plain-model")

            class _FakeResp:
                status = 200

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    pass

            monkeypatch.setattr(
                urllib.request, "urlopen", lambda req, timeout=1: _FakeResp()
            )
            assert cfg._resolve_backend("auto") == "ollama"

            monkeypatch.setattr(
                urllib.request,
                "urlopen",
                lambda req, timeout=1: (_ for _ in ()).throw(OSError("no ollama")),
            )
            assert cfg._resolve_backend("auto") == "none"

            # llm_fallback_chain 四分支
            monkeypatch.setattr(kp, "get_env_key_pool", lambda provider=None: [entry_o])
            monkeypatch.setattr(cfg, "LLM_BACKEND", "auto_smart")
            assert cfg.llm_fallback_chain() == ["zhipu/glm-4-flash"]
            monkeypatch.setattr(cfg, "LLM_BACKEND", "pool")
            assert cfg.llm_fallback_chain() == ["openrouter/org/m"]
            monkeypatch.setattr(cfg, "LLM_BACKEND", "zhipu")
            monkeypatch.setattr(cfg, "LLM_MODEL", "glm-4.5-flash")
            fc = cfg.llm_fallback_chain()
            assert "glm-4.5-flash" in fc and "openrouter/org/m" in fc
            monkeypatch.setattr(cfg, "LLM_BACKEND", "openai")
            monkeypatch.setattr(
                kp,
                "get_env_key_pool",
                lambda provider=None: (_ for _ in ()).throw(RuntimeError("e")),
            )
            assert cfg.llm_fallback_chain() == ["glm-4.5-flash"]

            # set_runtime_llm
            monkeypatch.setattr(
                auto_sel,
                "clear_last_choice",
                lambda: (_ for _ in ()).throw(RuntimeError("clr err")),
            )
            assert cfg.set_runtime_llm("no_such_backend")[0] is False
            assert cfg.set_runtime_llm("zhipu", "glm-4-flash") == (True, "")
            assert cfg.LLM_MODEL == "glm-4-flash"
            assert cfg.set_runtime_llm("zhipu", "") == (True, "")
            assert cfg.LLM_MODEL == ""

            # get_llm: auto_smart / unknown / cerebras / zhipu / other+pool
            monkeypatch.setattr(cfg, "LLM_BACKEND", "auto_smart")
            assert cfg.get_llm(0.1) is not None
            monkeypatch.setattr(cfg, "LLM_BACKEND", "unknown_xyz")
            with pytest.raises(ValueError):
                cfg.get_llm(0.1)
            monkeypatch.setitem(cfg.LLM_REGISTRY, "cerebras", lambda t: fake_llm)
            monkeypatch.setattr(cfg, "LLM_BACKEND", "cerebras")
            assert cfg.get_llm(0.1) is not None
            monkeypatch.setitem(cfg.LLM_REGISTRY, "zhipu", lambda t: fake_llm)
            monkeypatch.setattr(cfg, "ZHIPU_API_KEY", "zk")
            monkeypatch.setattr(kp, "get_env_key_pool", lambda provider=None: [entry_o])
            monkeypatch.setattr(cfg, "LLM_BACKEND", "zhipu")
            assert cfg.get_llm(0.1) is not None
            monkeypatch.setitem(cfg.LLM_REGISTRY, "openai", lambda t: fake_llm)
            monkeypatch.setattr(cfg, "LLM_BACKEND", "openai")
            assert cfg.get_llm(0.1) is not None

            # get_llm_with_fallback: 主后端失败 -> zhipu/openrouter -> ChatOllama -> None
            monkeypatch.setattr(
                cfg,
                "get_llm",
                lambda t=None: (_ for _ in ()).throw(RuntimeError("primary err")),
            )
            monkeypatch.setattr(cfg, "LLM_BACKEND", "none")
            monkeypatch.setattr(cfg, "ZHIPU_API_KEY", "zk")
            monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "ok")
            fake_lc_oa = types.ModuleType("langchain_openai")
            fake_lc_oa.ChatOpenAI = lambda **k: SimpleNamespace(k=k)
            monkeypatch.setitem(sys.modules, "langchain_openai", fake_lc_oa)
            assert cfg.get_llm_with_fallback(0.2) is not None

            # 强制 zhipu/openrouter 抛错 -> ChatOllama -> None
            monkeypatch.setattr(
                fake_lc_oa,
                "ChatOpenAI",
                lambda **k: (_ for _ in ()).throw(RuntimeError("oa fail")),
            )
            fake_lc_ol = types.ModuleType("langchain_ollama")
            fake_lc_ol.ChatOllama = lambda **k: SimpleNamespace(ollama=k)
            monkeypatch.setitem(sys.modules, "langchain_ollama", fake_lc_ol)
            assert hasattr(cfg.get_llm_with_fallback(0.2), "ollama")

            monkeypatch.setattr(
                fake_lc_ol,
                "ChatOllama",
                lambda **k: (_ for _ in ()).throw(RuntimeError("ol fail")),
            )
            assert cfg.get_llm_with_fallback(0.2) is None
        finally:
            cfg.LLM_BACKEND = orig_backend
            cfg.LLM_MODEL = orig_model
            cfg._RUNTIME_LLM.clear()
            cfg._RUNTIME_LLM.update(orig_runtime)


# ============================================================
# 5. src/pipeline/build.py
# ============================================================


class TestPipelineBuildWave3L1:
    def test_node_retrieve_modes_hyde_rerank_and_fallbacks(self, monkeypatch):
        import src.config as cfg
        import src.graph as gr
        import src.pipeline.build as pb
        import src.retrieval.cache as rcache
        import src.retrieval.hybrid_retriever as hr
        import src.retrieval.reranker as rr

        base_state = {
            "question": "DeepRAG 检索",
            "rewritten_query": "",
            "collection_name": "kb",
            "history": [],
            "hyde_answer": "假设答案",
        }
        monkeypatch.setattr(cfg, "get_retrieval_mode", lambda: "enhanced")
        monkeypatch.setattr(rcache, "get_cached_documents", lambda col, fn: fn())
        monkeypatch.setattr(rcache, "get_cached_bm25", lambda col, fn: fn())

        # Qdrant + BM25_MAX_DOCS + HyDE + single fusion_path + reranker none/bge/error
        monkeypatch.setenv("BM25_MAX_DOCS", "1")
        monkeypatch.setattr(pb, "USE_QDRANT", True)
        fake_pt = SimpleNamespace(
            id="p1",
            payload={
                "doc_id": "d1",
                "content": "DeepRAG 文档",
                "source": "a.md",
                "page": 1,
            },
        )
        fake_indexer = SimpleNamespace(
            collection_name="kb",
            retriever=SimpleNamespace(
                client=SimpleNamespace(scroll=lambda **_k: ([fake_pt], "next"))
            ),
            get_bm25=lambda: None,
            get_all_collections=lambda: [],
        )
        monkeypatch.setattr(pb, "get_indexer", lambda _c: fake_indexer)
        monkeypatch.setattr(
            pb,
            "QdrantHybridRetriever",
            lambda *a, **k: SimpleNamespace(
                search=lambda q, top_k=10: [
                    {"doc_id": "d1", "content": "c1", "matched_paths": ["vector"]},
                    {"doc_id": "d2", "content": "c2", "matched_paths": ["vector"]},
                ],
                retrieve=lambda q, top_k=8: [{"doc_id": "d1", "content": "c1"}],
            ),
        )
        monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)

        class _FakeReranker:
            active_mode = "none"

            def rerank(self, _q, docs, top_k=5):
                return docs[:top_k]

        monkeypatch.setattr(rr, "Reranker", _FakeReranker)
        out_q = pb.node_retrieve(dict(base_state))
        assert len(out_q["retrieved_docs"]) == 2

        _FakeReranker.active_mode = "bge"
        out_bge = pb.node_retrieve(dict(base_state, hyde_answer=""))
        assert len(out_bge["retrieved_docs"]) == 2

        monkeypatch.setattr(
            rr,
            "Reranker",
            lambda: (_ for _ in ()).throw(RuntimeError("rerank fail")),
        )
        out_rr_err = pb.node_retrieve(dict(base_state, hyde_answer=""))
        assert len(out_rr_err["retrieved_docs"]) == 2

        # Qdrant scroll 异常 -> 空 bm25_docs -> enhanced fallback
        fake_indexer.retriever.client.scroll = lambda **_k: (_ for _ in ()).throw(
            RuntimeError("scroll fail")
        )
        monkeypatch.setattr(
            gr,
            "get_enhanced_retriever",
            lambda _c: SimpleNamespace(
                retrieve=lambda q, top_k=8, mode="enhanced": {
                    "results": [
                        {
                            "source": "e.md",
                            "page": 1,
                            "content": "enh",
                            "similarity": 0.7,
                        }
                    ]
                }
            ),
        )
        out_empty = pb.node_retrieve(dict(base_state))
        assert out_empty["retrieved_docs"][0]["source"] == "e.md"

        # ChromaDB 分支（含一个正常集合和一个抛错集合）
        monkeypatch.setattr(pb, "USE_QDRANT", False)
        good_col = SimpleNamespace(name="ok")
        bad_col = SimpleNamespace(name="bad")
        fake_indexer.get_all_collections = lambda: [good_col, bad_col]
        monkeypatch.setattr(
            pb,
            "_batch_get_all",
            lambda col: (
                {
                    "documents": ["doc text"],
                    "metadatas": [{"source": "c.md", "page": 2}],
                    "ids": ["i1"],
                }
                if col.name == "ok"
                else (_ for _ in ()).throw(RuntimeError("col boom"))
            ),
        )
        monkeypatch.setattr(
            hr,
            "ParallelHybridRetriever",
            lambda bm25, idx: SimpleNamespace(
                search=lambda q, top_k=10: [
                    {
                        "doc_id": "i1",
                        "content": "doc text",
                        "matched_paths": ["bm25", "vector"],
                    }
                ]
            ),
        )
        monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
        out_chroma = pb.node_retrieve(dict(base_state, hyde_answer=""))
        assert out_chroma["retrieved_docs"][0]["doc_id"] == "i1"

        # ImportError 回落 Enhanced v2.2
        real_import = builtins.__import__

        def _deny_bm25(name, *args, **kwargs):
            if name == "src.retrieval.bm25_retriever":
                raise ImportError("no bm25")
            return real_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _deny_bm25)
        out_imp = pb.node_retrieve(dict(base_state))
        assert "Enhanced v2.2 fallback" in out_imp["history"][-1]
        monkeypatch.setattr(builtins, "__import__", real_import)

        # Agentic 分支
        monkeypatch.setattr(cfg, "get_retrieval_mode", lambda: "agentic")
        monkeypatch.setattr(
            pb,
            "get_agentic_retriever",
            lambda _c: SimpleNamespace(
                retrieve_with_decision=lambda q, top_k=8: {
                    "documents": [{"doc_id": "a1", "content": "ag"}],
                    "tool": "vector",
                }
            ),
        )
        out_ag = pb.node_retrieve(dict(base_state))
        assert "Agentic v2.1" in out_ag["history"][-1]

        # Hybrid v1.0 分支（Chroma）
        monkeypatch.setattr(cfg, "get_retrieval_mode", lambda: "hybrid")
        monkeypatch.setattr(pb, "ENABLE_AGENTIC_RAG", False)
        monkeypatch.setattr(pb, "USE_QDRANT", False)
        fake_hmod = types.ModuleType("src.retrieval.hybrid")
        fake_hmod.HybridRetriever = lambda idx: SimpleNamespace(
            retrieve=lambda q, top_k=8: [{"doc_id": "h1", "content": "hy"}]
        )
        monkeypatch.setitem(sys.modules, "src.retrieval.hybrid", fake_hmod)
        out_hy = pb.node_retrieve(dict(base_state))
        assert "Hybrid v1.0" in out_hy["history"][-1]

    def test_node_generate_contradiction_and_citation_validator(self, monkeypatch):
        import src.agents.citation_validator as cv
        import src.agents.dialog_context as dc
        import src.graph as gr
        import src.pipeline.build as pb

        # 无证据 + used_mock_web 提示
        monkeypatch.setattr(pb, "_collect_evidence_docs", lambda _s: ([], True))
        out_refuse = pb.node_generate({"question": "q", "history": []})
        assert (
            out_refuse["no_knowledge"] is True and "mock 占位" in out_refuse["answer"]
        )

        # 有证据 + 堆栈矛盾重生 + CitationValidator 警告追加
        docs = [
            {"doc_id": "1", "content": "INTJ: Ni-Te-Fi-Se", "source": "a.md", "page": 1}
        ]
        monkeypatch.setattr(pb, "_collect_evidence_docs", lambda _s: (docs, False))
        calls = []

        def _fake_gen(q, d, force_regenerate=False, prior_context=""):
            calls.append((force_regenerate, prior_context))
            return {"answer": "生成答案", "citations": []}

        monkeypatch.setattr(gr, "generate_answer", _fake_gen)
        monkeypatch.setattr(dc, "extract_stacks", lambda _p: {"INTJ": "Ni-Te-Fi-Se"})
        monkeypatch.setattr(
            dc,
            "find_contradiction",
            lambda ans, turns: ("INTJ", "Ni-Te-Fi-Se", "Si-Fe-Ti-Ne"),
        )
        fake_val = SimpleNamespace(
            orphan_claims=["无引断言"],
            citation_rate=0.0,
            to_dict=lambda: {"citation_rate": 0.0},
        )
        monkeypatch.setattr(
            cv,
            "get_validator",
            lambda: SimpleNamespace(
                validate=lambda ans, n: fake_val,
                format_warning=lambda _v: "\n[引用警告]",
            ),
        )
        out_gen = pb.node_generate(
            {"question": "q", "prior_context": "INTJ: Ni-Te-Fi-Se", "history": []}
        )
        assert len(calls) == 2 and calls[1][0] is True
        assert "[dialog_consistency_regen INTJ]" in out_gen["history"][-1]
        assert "[引用警告]" in out_gen["answer"]
        assert out_gen["citation_validation"] == {"citation_rate": 0.0}

        # 一致性检查与 CitationValidator 抛错均不影响主流程
        monkeypatch.setattr(
            dc,
            "extract_stacks",
            lambda _p: (_ for _ in ()).throw(RuntimeError("dc err")),
        )
        monkeypatch.setattr(
            cv, "get_validator", lambda: (_ for _ in ()).throw(RuntimeError("cv err"))
        )
        out_safe = pb.node_generate(
            {"question": "q", "prior_context": "p", "history": []}
        )
        assert out_safe["answer"] == "生成答案"


# ============================================================
# 6. src/agents/citation_extractor.py
# ============================================================


class TestCitationExtractorWave3L1:
    def test_helpers_modes_and_edge_cases(self, monkeypatch):
        import src.agents.citation_extractor as ce

        assert ce._doc_content("not-a-dict") == ""
        assert ce._doc_content({"text": "fallback"}) == "fallback"
        assert ce._doc_score(
            {"relevance_score": "bad", "score": 0.77}
        ) == pytest.approx(0.77)
        assert ce._doc_score({"relevance_score": "bad", "score": None}) == 0.0
        assert ce._opt_float(True) is None
        assert ce._opt_float("oops") is None

        # _locator 异常回落
        monkeypatch.setattr(
            ce,
            "display_locator",
            lambda _d: (_ for _ in ()).throw(RuntimeError("loc err")),
        )
        assert ce._locator({"page": 5}) == "第5块"

        # to_simp
        monkeypatch.setattr(ce, "_zhconv", None)
        assert ce.to_simp("繁體") == "繁體"
        monkeypatch.setattr(
            ce,
            "_zhconv",
            SimpleNamespace(
                convert=lambda _t, _l: (_ for _ in ()).throw(RuntimeError("zh"))
            ),
        )
        assert ce.to_simp("繁體") == "繁體"

        # locate_best_snippet
        assert ce.locate_best_snippet("c", "") == ("", 0, 0, 0.0)
        assert ce.locate_best_snippet("", "文档内容")[:3] == ("文档内容", 0, 4)
        assert ce.locate_best_snippet("完全无关xyz", "ab cd ef gh")[0] == "ab cd ef gh"

        # format_context_with_markers: 空、content_fn 异常
        assert ce.format_context_with_markers([]) == ("", [])
        ctx, nd = ce.format_context_with_markers(
            [{"content": "原正文", "source": "f.md", "page": 1}],
            content_fn=lambda _d, _i: (_ for _ in ()).throw(RuntimeError("fn err")),
        )
        assert "原正文" in ctx and len(nd) == 1

        # split_compressed_by_marker & extract_markers
        assert ce.split_compressed_by_marker("") == {}
        assert ce.split_compressed_by_marker("噪声\n[文档1] 句一\n[文档1] 句二") == {
            1: "句一 句二"
        }
        assert ce.extract_markers("") == []
        assert ce.extract_markers(
            "`arr[0]` ```\n[1]\n``` [^1] [2](http://x) [0] [3,4]"
        ) == [3, 4]

        # extract_citations: filename / hybrid fallback / 透明分数透传
        docs = [
            {
                "content": "低分文档内容在这里。",
                "source": "low.md",
                "page": 1,
                "score": 0.2,
            },
            {
                "content": "高分文档内容包含 DeepRAG 核心设计。",
                "source": "high.md",
                "page": 2,
                "relevance_score": 0.9,
                "vector_score": 0.85,
                "bm25_score": 1.2,
                "rrf_score": 0.03,
                "heading_path": "架构/检索",
                "file_page": 3,
                "source_collapsed_count": 2,
                "bib_penalized": True,
                "matched_paths": ["vector", "bm25"],
            },
        ]
        assert ce.extract_citations("a", []) == []
        assert ce.extract_citations("a", ["bad"]) == []
        by_file = ce.extract_citations("参考 high.md", docs, mode="filename")
        assert len(by_file) == 1 and by_file[0]["method"] == "filename"
        assert by_file[0]["vector_score"] == 0.85
        assert by_file[0]["bm25_score"] == 1.2
        assert by_file[0]["rrf_score"] == 0.03
        assert by_file[0]["heading_path"] == "架构/检索"
        assert by_file[0]["file_page"] == 3
        assert by_file[0]["source_collapsed_count"] == 2
        assert by_file[0]["bib_penalized"] is True
        assert by_file[0]["matched_paths"] == ["vector", "bm25"]

        # 非法 mode 回退 hybrid -> 无标记无文件名 -> fallback 选高分 doc
        by_fb = ce.extract_citations("无标记无文件名", docs, mode="invalid_mode")
        assert (
            len(by_fb) == 1
            and by_fb[0]["method"] == "fallback"
            and by_fb[0]["source"] == "high.md"
        )
        assert ce._citations_fallback([]) == []


# ============================================================
# 7. src/pipeline/run.py
# ============================================================


class TestPipelineRunWave3L1:
    def test_maybe_record_error_and_precision_paths(self, monkeypatch):
        import src.agents.conflict_resolver as cr
        import src.agents.doc_grader as dg
        import src.agents.dual_agent as da
        import src.agents.error_book as eb
        import src.agents.fact_checker as fc
        import src.agents.generator as gen
        import src.agents.query_analyzer as qa
        import src.config as cfg
        import src.pipeline.run as pr
        import src.retrieval.cache as rcache
        import src.retrieval.hybrid_retriever as hr
        import src.retrieval.reranker as rr
        import src.retrieval.web_fallback as wf

        # _maybe_record_error 正常跳过 / 异常吞掉
        pr._maybe_record_error("q", {"fact_check_passed": True})
        monkeypatch.setattr(
            eb, "ErrorBook", lambda: (_ for _ in ()).throw(RuntimeError("eb err"))
        )
        pr._maybe_record_error("q", {"no_knowledge": True})

        # _precision_re_search: Qdrant scroll error -> [] ; Chroma + Reranker error
        monkeypatch.setattr(rcache, "get_cached_documents", lambda col, fn: fn())
        monkeypatch.setattr(rcache, "get_cached_bm25", lambda col, fn: fn())
        monkeypatch.setattr(pr, "USE_QDRANT", True)
        monkeypatch.setattr(
            pr,
            "get_indexer",
            lambda _c: SimpleNamespace(
                collection_name="kb",
                retriever=SimpleNamespace(
                    client=SimpleNamespace(
                        scroll=lambda **_k: (_ for _ in ()).throw(
                            RuntimeError("sc err")
                        )
                    )
                ),
                get_all_collections=lambda: [],
            ),
        )
        assert pr._precision_re_search("q", ["c1"], "kb") == []

        monkeypatch.setattr(pr, "USE_QDRANT", False)
        ok_col = SimpleNamespace(name="c1")
        bad_col = SimpleNamespace(name="c2")
        monkeypatch.setattr(
            pr,
            "get_indexer",
            lambda _c: SimpleNamespace(get_all_collections=lambda: [ok_col, bad_col]),
        )
        monkeypatch.setattr(
            pr,
            "_batch_get_all",
            lambda col: (
                {
                    "documents": ["d"],
                    "metadatas": [{"source": "s", "page": 1}],
                    "ids": ["id1"],
                }
                if col.name == "c1"
                else (_ for _ in ()).throw(RuntimeError("col err"))
            ),
        )
        monkeypatch.setattr(
            hr,
            "ParallelHybridRetriever",
            lambda bm25, idx: SimpleNamespace(
                search=lambda q, top_k=8: [{"content": "d"}]
            ),
        )
        monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
        monkeypatch.setattr(
            rr, "Reranker", lambda: (_ for _ in ()).throw(RuntimeError("rr err"))
        )
        assert len(pr._precision_re_search("q", ["c1"], "kb")) == 1

        # precision_query: skip RAG 分支
        monkeypatch.setattr(qa, "needs_rag", lambda _q: (False, "闲聊"))
        monkeypatch.setattr(gen, "generate_direct_answer", lambda _q: "直答")
        skip_out = pr.precision_query("你好", "kb")
        assert skip_out["verdict"] == "skipped" and skip_out["answer"] == "直答"

        # precision_query: 完整 Chroma + web 兜底分支
        monkeypatch.setattr(qa, "needs_rag", lambda _q: (True, ""))
        monkeypatch.setattr(
            qa,
            "analyze_query_offline",
            lambda _q: {"rewritten_query": "q", "question_type": "f"},
        )
        monkeypatch.setattr(dg, "grade_documents_offline", lambda _q, _d: [])
        monkeypatch.setattr(wf, "web_search_fallback", lambda _q: [])
        monkeypatch.setattr(
            da,
            "precision_generate",
            lambda *a, **k: {
                "answer": "双答",
                "citations": [],
                "verdict": "agree",
                "conflict_points": [],
                "recommendation": "a",
                "re_searched": False,
                "history": [],
                "answer_a": "a",
                "answer_b": "b",
            },
        )
        monkeypatch.setattr(
            fc,
            "check_facts_offline",
            lambda _a, _d: {
                "hallucination_score": 0.0,
                "passed": True,
                "unsupported_claims": [],
            },
        )
        monkeypatch.setattr(cr, "resolve_conflicts_offline", lambda _q, _d: [])
        p_out = pr.precision_query("DeepRAG 是什么", "kb")
        assert (
            p_out["current_step"] == "precision_completed" and p_out["answer"] == "双答"
        )

    def test_query_stream_dialog_turns_and_error(self, monkeypatch):
        import src.agents.dialog_context as dc
        import src.agents.query_analyzer as qa
        import src.pipeline.run as pr

        monkeypatch.setattr(qa, "is_realtime_query", lambda _q: (False, ""))
        monkeypatch.setattr(qa, "needs_rag", lambda _q: (False, "不可答: test"))
        monkeypatch.setattr(qa, "make_refuse_answer", lambda r: f"拒答:{r}")
        monkeypatch.setattr(dc, "build_prior_context", lambda q, t: "prior ")
        monkeypatch.setattr(dc, "consistency_hint", lambda q, t: "hint")
        events = list(pr.stream_query("q", dialog_turns=[{"q": "a", "a": "b"}]))
        assert events[-1]["type"] == "metadata"

        monkeypatch.setattr(
            dc,
            "build_prior_context",
            lambda q, t: (_ for _ in ()).throw(RuntimeError("dc")),
        )
        events2 = list(pr.stream_query("q", dialog_turns=[{"q": "a", "a": "b"}]))
        assert events2[-1]["type"] == "metadata"


# ============================================================
# 8. src/rag/react.py
# ============================================================


class TestReactWave3L1:
    def test_react_agent_fallbacks_and_vector_search(self, monkeypatch):
        import src.config as cfg
        import src.rag.react as rc
        import src.retrieval.cache as rcache
        import src.retrieval.hybrid_retriever as hr
        import src.retrieval.reranker as rr

        # 无 LLM 且无文档（已用过 vector_search 和 web_search，绕开强制联网早退）-> web_search
        monkeypatch.setattr(cfg, "get_llm_with_fallback", lambda: None)
        out1 = rc.node_agent_decision(
            {
                "question": "q",
                "retrieved_docs": [],
                "used_tools": ["vector_search", "web_search"],
                "retrieval_round": 1,
            }
        )
        assert (
            out1["next_action"] == "web_search"
            and out1["agent_reason"] == "no_llm_no_docs"
        )

        # LLM 调用异常：无文档已搜过 vector+web -> generate；有文档 -> generate
        monkeypatch.setattr(
            cfg,
            "get_llm_with_fallback",
            lambda: SimpleNamespace(
                invoke=lambda _m: (_ for _ in ()).throw(RuntimeError("llm fail"))
            ),
        )
        out3 = rc.node_agent_decision(
            {
                "question": "q",
                "retrieved_docs": [],
                "used_tools": ["vector_search", "web_search"],
                "retrieval_round": 1,
            }
        )
        assert out3["next_action"] == "generate"
        out4 = rc.node_agent_decision(
            {
                "question": "q",
                "retrieved_docs": [{"content": "doc", "source": "a"}],
                "used_tools": [],
                "retrieval_round": 0,
            }
        )
        assert out4["next_action"] == "generate"

        # node_react_vector_search: Qdrant scroll error -> empty docs
        monkeypatch.setattr(rcache, "get_cached_documents", lambda col, fn: fn())
        monkeypatch.setattr(rcache, "get_cached_bm25", lambda col, fn: fn())
        monkeypatch.setattr(rc, "USE_QDRANT", True)
        monkeypatch.setattr(
            rc,
            "get_indexer",
            lambda _c: SimpleNamespace(
                collection_name="kb",
                retriever=SimpleNamespace(
                    client=SimpleNamespace(
                        scroll=lambda **_k: (_ for _ in ()).throw(
                            RuntimeError("sc err")
                        )
                    )
                ),
            ),
        )
        assert (
            rc.node_react_vector_search({"question": "q", "collection_name": "kb"})[
                "retrieved_docs"
            ]
            == []
        )

        # Chroma + Reranker 异常
        monkeypatch.setattr(rc, "USE_QDRANT", False)
        ok_col = SimpleNamespace(name="c1")
        bad_col = SimpleNamespace(name="c2")
        monkeypatch.setattr(
            rc,
            "get_indexer",
            lambda _c: SimpleNamespace(get_all_collections=lambda: [ok_col, bad_col]),
        )
        monkeypatch.setattr(
            rc,
            "_batch_get_all",
            lambda col: (
                {
                    "documents": ["d"],
                    "metadatas": [{"source": "s", "page": 1}],
                    "ids": ["i1"],
                }
                if col.name == "c1"
                else (_ for _ in ()).throw(RuntimeError("col err"))
            ),
        )
        monkeypatch.setattr(
            hr,
            "ParallelHybridRetriever",
            lambda bm25, idx: SimpleNamespace(
                search=lambda q, top_k=10: [{"content": "d"}]
            ),
        )
        monkeypatch.setattr(cfg, "ENABLE_RERANKER", True)
        monkeypatch.setattr(
            rr, "Reranker", lambda: (_ for _ in ()).throw(RuntimeError("rr err"))
        )
        v_out = rc.node_react_vector_search({"question": "q", "collection_name": "kb"})
        assert len(v_out["retrieved_docs"]) == 1


# ============================================================
# 9. src/ui/vector_db_manager.py
# ============================================================


class TestVectorDBManagerWave3L1:
    def test_chroma_fallbacks_and_helpers(self, monkeypatch, tmp_path):
        import src.config as cfg
        import src.ui.vector_db_manager as vdb

        monkeypatch.setattr(
            vdb,
            "_get_qdrant_client",
            lambda: (_ for _ in ()).throw(RuntimeError("no q")),
        )

        # get_db_info: Chroma 回退（含 col.count() 异常 + 磁盘体积）
        (tmp_path / "dummy.bin").write_bytes(b"x" * 1024)
        monkeypatch.setattr(cfg, "CHROMA_DB_PATH", str(tmp_path))
        bad_col = SimpleNamespace(
            name="c1",
            count=lambda: (_ for _ in ()).throw(RuntimeError("cnt err")),
            get=lambda **_k: {
                "documents": ["x" * 250],
                "metadatas": [{"source": "s"}],
                "ids": ["1"],
            },
        )
        monkeypatch.setattr(
            vdb,
            "_get_chroma_client",
            lambda: SimpleNamespace(
                list_collections=lambda: [bad_col],
                get_collection=lambda _n: bad_col,
            ),
        )
        info = vdb.get_db_info()
        assert info["total_collections"] == 1 and info["db_path"] == str(tmp_path)

        cols = vdb.list_collections()
        assert cols[0]["name"] == "c1" and "error" in cols[0]

        docs = vdb.get_collection_docs("c1", limit=1)
        assert len(docs) == 1 and docs[0]["id"] == "1"

        # collection_stats: Chroma 回退（含 col.count() 异常）
        st = vdb.collection_stats("c1", sample_limit=5)
        assert st["backend"] == "chroma" and st["points"] == 0 and st["sampled"] == 1

        # _tally_payloads 非法 schema_v
        tally = vdb._tally_payloads(
            [{"schema_v": "oops", "source": "a.md"}, {"schema_v": 2, "source": "b.md"}],
            2,
            5,
        )
        assert tally["current"] == 1 and tally["legacy"] == 1

        # _payload_schema_version & _is_write_protected 降级
        monkeypatch.setitem(sys.modules, "src.retrieval.chunk_schema", None)
        monkeypatch.setitem(sys.modules, "src.retrieval.incremental", None)
        assert vdb._payload_schema_version() == 2
        assert vdb._is_write_protected("proj_demo") is True

        # 双后端均失败
        monkeypatch.setattr(
            vdb,
            "_get_chroma_client",
            lambda: (_ for _ in ()).throw(RuntimeError("no c")),
        )
        assert vdb.get_db_info()["db_path"] == "N/A"
        assert vdb.list_collections() == []
        assert "chroma:" in vdb.collection_stats("c1")["error"]


# ============================================================
# 10. src/agents/fact_checker.py
# ============================================================


class TestFactCheckerWave3L1:
    def test_normalize_and_check_facts_paths(self, monkeypatch):
        import src.agents.fact_checker as fc
        import src.llm.constrained_decoder as cd

        # _normalize_result 异常分数 & 非 list claims
        norm = fc._normalize_result(
            {"hallucination_score": "bad", "unsupported_claims": "single"},
            confidence=0.5,
        )
        assert isinstance(norm["unsupported_claims"], list)

        # 空输入 / 无 LLM
        assert fc.check_facts("", [])["passed"] is True
        monkeypatch.setattr(fc, "get_llm", lambda **_k: None)
        assert isinstance(
            fc.check_facts("答案", [{"source": "s", "content": "c"}]), dict
        )

        fake_llm = SimpleNamespace(
            invoke=lambda _m: SimpleNamespace(content="not json")
        )
        monkeypatch.setattr(fc, "get_llm", lambda **_k: fake_llm)
        docs = [{"source": "s.md", "content": "文档正文"}]

        # 结构化输出返回 dict
        monkeypatch.setattr(
            cd,
            "get_structured_llm",
            lambda _l, _s: SimpleNamespace(
                invoke=lambda _m: {"hallucination_score": 0.1, "unsupported_claims": []}
            ),
        )
        assert fc.check_facts("答案", docs)["passed"] is True

        # 结构化输出返回非法 JSON 字符串
        monkeypatch.setattr(
            cd,
            "get_structured_llm",
            lambda _l, _s: SimpleNamespace(invoke=lambda _m: "not json"),
        )
        r_bad_str = fc.check_facts("答案", docs)
        assert r_bad_str["confidence"] == fc.CONFIDENCE_UNAVAILABLE

        # 结构化输出返回合法 JSON 字符串
        monkeypatch.setattr(
            cd,
            "get_structured_llm",
            lambda _l, _s: SimpleNamespace(
                invoke=lambda _m: '{"hallucination_score": 0.05, "unsupported_claims": []}'
            ),
        )
        assert fc.check_facts("答案", docs)["hallucination_score"] == pytest.approx(
            0.05
        )

        # 结构化输出返回对象（含 .dict()）
        monkeypatch.setattr(
            cd,
            "get_structured_llm",
            lambda _l, _s: SimpleNamespace(
                invoke=lambda _m: SimpleNamespace(
                    dict=lambda: {"hallucination_score": 0.0, "unsupported_claims": []}
                )
            ),
        )
        assert fc.check_facts("答案", docs)["passed"] is True

        # 结构化输出抛错 -> 手动 JSON 成功 / 失败 / 二次抛错
        monkeypatch.setattr(
            cd,
            "get_structured_llm",
            lambda _l, _s: (_ for _ in ()).throw(RuntimeError("struct err")),
        )
        fake_llm.invoke = lambda _m: SimpleNamespace(
            content='{"hallucination_score": 0.2, "unsupported_claims": []}'
        )
        assert fc.check_facts("答案", docs)["hallucination_score"] == pytest.approx(0.2)

        fake_llm.invoke = lambda _m: SimpleNamespace(content="bad json")
        assert fc.check_facts("答案", docs)["confidence"] == fc.CONFIDENCE_UNAVAILABLE

        fake_llm.invoke = lambda _m: (_ for _ in ()).throw(RuntimeError("invoke err"))
        assert fc.check_facts("答案", docs)["confidence"] == fc.CONFIDENCE_UNAVAILABLE


# ============================================================
# 11. src/security/web_auth.py
# ============================================================


class TestWebAuthWave3L1:
    def test_web_auth_users_and_tokens_offline(self, monkeypatch, tmp_path):
        import src.security.web_auth as wa

        monkeypatch.setattr(wa, "DATA_DIR", tmp_path)
        monkeypatch.setattr(wa, "USERS_FILE", tmp_path / "users.json")
        monkeypatch.setattr(wa, "SECRET_FILE", tmp_path / ".session_secret")
        monkeypatch.delenv("DEEP_RAG_SESSION_SECRET", raising=False)

        # 密钥生成与读取（固定首尾非空白字节，避免命中 web_auth.py:59 .strip() 截断已知缺陷）
        monkeypatch.setattr(wa.secrets, "token_bytes", lambda n: b"\xaa" * n)
        k1 = wa._secret()
        k2 = wa._secret()
        assert k1 == k2 and len(k1) == 32

        # 损坏 users.json 回退空字典
        wa.USERS_FILE.write_text("{bad json", encoding="utf-8")
        assert wa._load_users() == {}

        # 非法凭据 / 创建 / 重复 / 保存异常
        assert wa.create_user("ab", "12345678")[0] is False
        assert wa.create_user("alice", "123")[0] is False
        assert wa.create_user("alice", "SecretPass123!") == (True, "")
        assert wa.create_user("alice", "SecretPass123!")[0] is False
        assert wa.authenticate("alice", "SecretPass123!") is True
        assert wa.authenticate("ghost", "SecretPass123!") is False
        assert wa.verify_password("x", "md5$1$aa$bb") is False
        assert wa.verify_password("x", "broken") is False

        monkeypatch.setattr(
            wa, "_save_users", lambda _u: (_ for _ in ()).throw(OSError("disk full"))
        )
        assert "不可写" in wa.create_user("bob_user", "SecretPass123!")[1]

        # token 签发与各种无效态
        tok = wa.issue_token("alice")
        assert wa.verify_token(tok) == "alice"
        assert wa.verify_token("no-dot") is None
        assert wa.verify_token(tok + "x") is None

        # 伪造签名但 payload 无效 json / 过期 / 非法用户名
        import hashlib
        import hmac

        for bad_payload in (
            b"{not-json",
            json.dumps({"u": "alice", "exp": 1}).encode(),
            json.dumps({"u": "!", "exp": 9999999999}).encode(),
        ):
            p = wa._b64(bad_payload)
            s = wa._b64(hmac.new(wa._secret(), p.encode(), hashlib.sha256).digest())
            assert wa.verify_token(f"{p}.{s}") is None


# ============================================================
# 12. src/retrieval/qdrant_indexer.py
# ============================================================


class TestQdrantIndexerWave3L1:
    def test_qdrant_indexer_error_and_prune_branches(self, monkeypatch, tmp_path):
        import src.retrieval.qdrant_indexer as qi

        idx = qi.QdrantIndexer.__new__(qi.QdrantIndexer)
        idx.collection_name = "kb"
        idx.retriever = SimpleNamespace(
            client=SimpleNamespace(delete=lambda **_k: None),
            count=lambda: (_ for _ in ()).throw(RuntimeError("cnt err")),
        )
        idx._splitter = SimpleNamespace(split_text=lambda t: [t] if t else [])
        assert idx._collection_had_data() is False

        empty_f = tmp_path / "empty.txt"
        empty_f.write_text("   ", encoding="utf-8")
        short_f = tmp_path / "short.txt"
        short_f.write_text("hi", encoding="utf-8")
        good_f = tmp_path / "good.txt"
        good_f.write_text(
            "这是一段足够长的文本内容用于测试 QdrantIndexer。", encoding="utf-8"
        )

        assert idx._parse_blocks(empty_f) == []
        assert idx._read_file_chunks_ex(empty_f, tmp_path) == ([], True)
        assert idx._read_file_chunks_ex(short_f, tmp_path) == ([], True)

        monkeypatch.setattr(
            qi,
            "file_fingerprint",
            lambda _p: (_ for _ in ()).throw(RuntimeError("fp err")),
        )
        chunks, ok = idx._read_file_chunks_ex(good_f, tmp_path)
        assert ok is True and chunks[0]["content_hash"] == ""

        # _collect_chunks_ex 错误计数（串行 & 并发）
        monkeypatch.setattr(idx, "_read_file_chunks_ex", lambda _fp, _bp: ([], False))
        assert idx._collect_chunks_ex([good_f], tmp_path, 1) == ([], 1)
        assert idx._collect_chunks_ex([good_f], tmp_path, 2) == ([], 1)

        # _run_prune 写保护跳过 & 无残留
        stats = qi.IndexStats()
        monkeypatch.setattr(
            qi, "_cfg", lambda k, d=False: True if k == "INDEX_PRUNE_DELETED" else d
        )
        monkeypatch.setattr(qi, "is_write_protected", lambda _c: True)
        assert idx._run_prune(tmp_path, stats) is stats

        monkeypatch.setattr(qi, "is_write_protected", lambda _c: False)
        monkeypatch.setattr(qi, "scan_existing", lambda _cl, _c: {})
        assert idx._run_prune(tmp_path, stats) is stats

        # _delete_points 老客户端兼容回退
        monkeypatch.setitem(sys.modules, "qdrant_client.models", None)
        assert idx._delete_points([1, 2]) == 2


# ============================================================
# 13. src/retrieval/agentic_tools.py
# ============================================================


class TestAgenticToolsWave3L1:
    def test_graph_search_and_kb_stats_fallbacks(self, monkeypatch):
        import src.config as cfg
        import src.retrieval.agentic_tools as at
        import src.retrieval.cache as rcache

        # GraphSearchTool 关系过滤与反向异常
        class _FakeGraph:
            nodes = ["INTJ", "Ni", "Te"]

            def __contains__(self, item):
                return item == "INTJ"

            def successors(self, _e):
                return ["Ni", "Te"]

            def predecessors(self, _e):
                raise RuntimeError("pred boom")

            def get_edge_data(self, _a, b):
                return {"relation": "主导" if b == "Ni" else "辅助"}

        gs = at.GraphSearchTool.__new__(at.GraphSearchTool)
        gs.graph = _FakeGraph()
        gs.graph_path = ""
        res = gs.search("INTJ", relation="主导")
        assert len(res) == 1 and res[0]["metadata"]["target"] == "Ni"

        # KBStatsTool._collect_stats 异常分支
        bad_col = SimpleNamespace(
            name="c1", count=lambda: (_ for _ in ()).throw(RuntimeError("cnt"))
        )
        monkeypatch.setattr(
            cfg,
            "get_chroma_client",
            lambda: SimpleNamespace(list_collections=lambda: [bad_col]),
        )
        monkeypatch.setattr(
            rcache,
            "get_cache_stats",
            lambda: (_ for _ in ()).throw(RuntimeError("cache")),
        )
        kb_tool = at.KBStatsTool()
        text = kb_tool._collect_stats()
        assert "读取失败" in text

        monkeypatch.setattr(
            cfg,
            "get_chroma_client",
            lambda: (_ for _ in ()).throw(RuntimeError("chroma down")),
        )
        assert "连接失败" in kb_tool._collect_stats()
