# -*- coding: utf-8 -*-
"""第四波纯离线 L1 覆盖率补测与 web_auth 密钥截断缺陷回归测试。

覆盖靶点：
0. src/security/web_auth.py（首尾空白字节 32 字节二进制密钥无截断回归 + chmod OSError）
1. src/retrieval/web_fallback.py
2. src/retrieval/qdrant_indexer.py
3. src/tools/mcp_server.py
4. src/tools/modules/prompt_manager.py
5. src/observability/tracer.py
6. src/intent/intent_classifier_v2.py
7. src/retrieval/enhanced_knowledge_retrieval.py
8. src/retrieval/agentic_tools.py
9. src/evaluation/intent_evaluator.py
10. src/graph.py
11. src/observability/cost_tracker.py
12. src/llm/key_pool.py
13. src/retrieval/qdrant_hybrid.py / src/evaluation/llm_judge.py / src/retrieval/bm25_retriever.py
    / src/llm/failover.py / src/llm/ollama_helper.py / src/llm/model_catalog.py
"""

from __future__ import annotations

import importlib
import importlib.util
import io
import json
import logging
import os
import pickle
import runpy
import sys
import time
import types
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.L1


# ============================================================
# 0. src/security/web_auth.py 最小修复回归
# ============================================================


class TestWebAuthSecretRegressionWave4L1:
    def test_binary_secret_with_leading_trailing_whitespace_preserved(
        self, monkeypatch, tmp_path
    ):
        import src.security.web_auth as wa

        monkeypatch.setattr(wa, "DATA_DIR", tmp_path)
        monkeypatch.setattr(wa, "USERS_FILE", tmp_path / "users.json")
        secret_file = tmp_path / ".session_secret"
        monkeypatch.setattr(wa, "SECRET_FILE", secret_file)
        monkeypatch.delenv("DEEP_RAG_SESSION_SECRET", raising=False)

        raw_key = b"\x20" + (b"\x5a" * 30) + b"\x0a"
        assert len(raw_key) == 32
        secret_file.write_bytes(raw_key)

        k1 = wa._secret()
        k2 = wa._secret()
        assert len(k1) == 32
        assert k1 == raw_key
        assert k2 == raw_key

        tok = wa.issue_token("alice_01")
        assert wa.verify_token(tok) == "alice_01"

    def test_empty_secret_file_regenerates_and_chmod_error_ignored(
        self, monkeypatch, tmp_path
    ):
        import src.security.web_auth as wa

        monkeypatch.setattr(wa, "DATA_DIR", tmp_path)
        secret_file = tmp_path / ".session_secret"
        monkeypatch.setattr(wa, "SECRET_FILE", secret_file)
        monkeypatch.delenv("DEEP_RAG_SESSION_SECRET", raising=False)

        secret_file.write_bytes(b"")
        monkeypatch.setattr(
            wa.os,
            "chmod",
            lambda *_a, **_k: (_ for _ in ()).throw(OSError("chmod unsupported")),
        )
        regen = wa._secret()
        assert len(regen) == 32
        assert secret_file.read_bytes() == regen


# ============================================================
# 1. src/retrieval/web_fallback.py
# ============================================================


class TestWebFallbackWave4L1:
    def test_import_fallback_branches_and_main_entry(self, monkeypatch):
        import src.retrieval.web_fallback as wf

        def _load_isolated(mod_name: str):
            spec = importlib.util.spec_from_file_location(mod_name, wf.__file__)
            assert spec is not None and spec.loader is not None
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod

        # 在隔离模块副本中覆盖 ddgs / duckduckgo_search / requests 存在与缺失分支，不污染全局模块对象
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "ddgs", None)
            m.setitem(sys.modules, "duckduckgo_search", None)
            m.setitem(sys.modules, "requests", None)
            wf_none = _load_isolated("_wf_cov_none")
            assert wf_none.DDGS_AVAILABLE is False
            assert wf_none.REQUESTS_AVAILABLE is False
            assert wf_none._search_tavily("q", 3) == []
            assert wf_none._search_serper("q", 3) == []

            fake_old = types.ModuleType("duckduckgo_search")
            fake_old.DDGS = object
            m.setitem(sys.modules, "duckduckgo_search", fake_old)
            wf_old = _load_isolated("_wf_cov_old")
            assert wf_old.DDGS_AVAILABLE is True

            fake_new = types.ModuleType("ddgs")
            fake_new.DDGS = object
            m.setitem(sys.modules, "ddgs", fake_new)
            wf_new = _load_isolated("_wf_cov_new")
            assert wf_new.DDGS_AVAILABLE is True

        # __main__ 离线 mock 入口
        monkeypatch.setenv("WEB_FALLBACK_MOCK", "true")
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.delenv("SERPER_API_KEY", raising=False)
        monkeypatch.setattr(sys, "argv", ["web_fallback.py", "测试查询"])
        runpy.run_path(wf.__file__, run_name="__main__")

    def test_parse_date_today_only_rss_and_error_paths(self, monkeypatch):
        import src.retrieval.web_fallback as wf

        # naive RFC2822 日期补 UTC 时区
        dt = wf.parse_pub_datetime("Sat, 18 Jul 2026 12:00:00")
        assert dt is not None and dt.tzinfo == timezone.utc

        # env 覆盖 auto 引擎 + today_only 未命中新闻分支 -> []
        monkeypatch.delenv("WEB_FALLBACK_MOCK", raising=False)
        monkeypatch.setenv("ENABLE_WEB_FALLBACK", "true")
        monkeypatch.setenv("WEB_FALLBACK_ENGINE", "rss")
        monkeypatch.setattr(
            wf,
            "_search_public_rss",
            lambda _q, _n: [
                {
                    "doc_id": "1",
                    "content": "old news body",
                    "source": "https://example.com/old",
                    "metadata": {"date": "2020-01-01", "title": "old"},
                }
            ],
        )
        assert (
            wf.web_search_fallback("python release", engine="auto", today_only=True)
            == []
        )

        # today_only 命中新闻意图 -> 走 web_search_today_news（开启 mock 覆盖 324-325）
        monkeypatch.setenv("WEB_FALLBACK_MOCK", "true")
        mock_today = wf.web_search_today_news("今日新闻", max_results=2)
        assert len(mock_today) == 2 and mock_today[0]["metadata"]["is_mock"] is True
        monkeypatch.delenv("WEB_FALLBACK_MOCK", raising=False)

        monkeypatch.setattr(
            wf,
            "web_search_today_news",
            lambda _q, max_results=3: [{"doc_id": "t1", "content": "today"}],
        )
        assert wf.web_search_fallback("今日新闻", engine="auto", today_only=True) == [
            {"doc_id": "t1", "content": "today"}
        ]

    def test_today_news_feeds_auto_cascade_junk_ddg_http_rss(self, monkeypatch):
        import src.retrieval.web_fallback as wf

        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.delenv("SERPER_API_KEY", raising=False)

        # web_search_today_news 异常兜底（覆盖非泛词插队 + _http_get 异常 + ddg news 异常）
        monkeypatch.delenv("WEB_FALLBACK_MOCK", raising=False)
        with monkeypatch.context() as m:
            m.setattr(
                wf,
                "_http_get",
                lambda _u, timeout=12.0: (_ for _ in ()).throw(OSError("net")),
            )
            m.setattr(
                wf,
                "_search_duckduckgo_news",
                lambda _q, max_results=8: (_ for _ in ()).throw(RuntimeError("ddg")),
            )
            assert wf.web_search_today_news("AI发布", max_results=2) == []

        # _search_auto 异常引擎 + mock/junk 过滤 + 全部空返回
        with monkeypatch.context() as m:
            m.setattr(
                wf,
                "_search_duckduckgo",
                lambda _q, _n: (_ for _ in ()).throw(RuntimeError("boom")),
            )
            m.setattr(
                wf,
                "_search_google_news_rss",
                lambda _q, _n: [
                    {
                        "content": "placeholder",
                        "source": "mock://x",
                        "metadata": {"is_mock": True, "title": "m"},
                    }
                ],
            )
            m.setattr(wf, "_search_public_rss", lambda _q, _n: [])
            assert wf._search_auto("RAG 原理", 3) == []

        # _is_junk_item 非法 URL 触发 urlparse 异常分支
        assert (
            wf._is_junk_item(
                {
                    "content": "ok content here",
                    "source": "http://[bad",
                    "metadata": {"title": "normal title"},
                }
            )
            is False
        )

        # _search_duckduckgo & _search_duckduckgo_news 变体异常与整体异常
        class _BadVariantDDGS:
            def text(self, *_a, **_k):
                raise RuntimeError("variant fail")

            def news(self, *_a, **_k):
                raise RuntimeError("news fail")

        monkeypatch.setattr(wf, "DDGS_AVAILABLE", True)
        monkeypatch.setattr(wf, "DDGS", lambda: _BadVariantDDGS(), raising=False)
        assert wf._search_duckduckgo("q", 2) == []
        assert wf._search_duckduckgo_news("q", 2) == []

        monkeypatch.setattr(
            wf,
            "DDGS",
            lambda: (_ for _ in ()).throw(RuntimeError("init fail")),
            raising=False,
        )
        assert wf._search_duckduckgo("q", 2) == []
        assert wf._search_duckduckgo_news("q", 2) == []

        # _http_get requests 分支
        fake_req = SimpleNamespace(
            get=lambda _u, headers=None, timeout=None: SimpleNamespace(
                content=b"<rss/>", raise_for_status=lambda: None
            )
        )
        monkeypatch.setattr(wf, "REQUESTS_AVAILABLE", True)
        monkeypatch.setattr(wf, "requests", fake_req, raising=False)
        assert wf._http_get("https://example.com/rss.xml") == b"<rss/>"

        # _parse_rss_items 跳过空条目 & defusedxml 缺失分支
        xml_bytes = (
            b"<rss><channel>"
            b"<item><title></title><description></description></item>"
            b"<item><title>Valid</title><link>https://x</link><description>Body text</description></item>"
            b"</channel></rss>"
        )
        try:
            import defusedxml  # noqa: F401

            parsed = wf._parse_rss_items(xml_bytes, limit=5)
            assert len(parsed) == 1 and parsed[0]["title"] == "Valid"
        except ImportError:
            pass

        monkeypatch.setitem(sys.modules, "defusedxml", None)
        assert wf._parse_rss_items(xml_bytes) == []

        # _search_google_news_rss / _search_public_rss 过滤与异常分支
        monkeypatch.setattr(
            wf,
            "_parse_rss_items",
            lambda _raw, limit=30: [
                {
                    "title": "无关新闻",
                    "link": "https://a",
                    "description": "无关内容",
                    "pubDate": "",
                }
            ],
        )
        assert wf._search_public_rss("DeepRAG vector index query", 2) == []

        monkeypatch.setattr(
            wf,
            "_http_get",
            lambda _u, timeout=12.0: (_ for _ in ()).throw(OSError("down")),
        )
        assert wf._search_google_news_rss("RAG", 2) == []
        assert wf._search_public_rss("RAG", 2) == []

        # _search_tavily / _search_serper 无 key / 无 requests
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)
        monkeypatch.delenv("SERPER_API_KEY", raising=False)
        assert wf._search_tavily("q", 2) == []
        assert wf._search_serper("q", 2) == []
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-123")
        monkeypatch.setenv("SERPER_API_KEY", "serp-123")
        monkeypatch.setattr(wf, "REQUESTS_AVAILABLE", False)
        assert wf._search_tavily("q", 2) == []
        assert wf._search_serper("q", 2) == []


# ============================================================
# 2. src/retrieval/qdrant_indexer.py
# ============================================================


class TestQdrantIndexerWave4L1:
    def test_qdrant_indexer_uncovered_branches(self, monkeypatch, tmp_path):
        import src.retrieval.qdrant_indexer as qi

        idx = qi.QdrantIndexer.__new__(qi.QdrantIndexer)
        idx.collection_name = "test_kb"
        idx._embedder = SimpleNamespace(
            encode=lambda texts: SimpleNamespace(
                tolist=lambda: [[0.1, 0.2] for _ in texts]
            )
        )
        idx._splitter = SimpleNamespace(split_text=lambda t: [t] if t else [])
        idx.retriever = SimpleNamespace(
            collection_name="test_kb",
            client=SimpleNamespace(delete=lambda **_k: None),
            count=lambda: 0,
            add_documents=lambda **_k: (_ for _ in ()).throw(
                RuntimeError("upsert err")
            ),
        )

        # 1. 空块跳过 (285)
        f1 = tmp_path / "mixed.txt"
        f1.write_text("x" * 30, encoding="utf-8")
        monkeypatch.setattr(
            idx,
            "_parse_blocks",
            lambda _fp: [
                {"text": "x" * 25, "file_page": 1, "section": "s1", "ext": ".txt"},
                {"text": "   ", "file_page": 2, "section": "s2", "ext": ".txt"},
            ],
        )
        chunks, ok = idx._read_file_chunks_ex(f1, tmp_path)
        assert ok is True and len(chunks) == 1

        # 2. _collect_chunks (354-357)
        monkeypatch.setattr(idx, "_list_files", lambda _p: [f1])
        collected = idx._collect_chunks(tmp_path, max_workers=1)
        assert len(collected) == 1

        # 3. _add_chunks 重试耗尽抛异常 (424-427)
        monkeypatch.setattr(qi.time, "sleep", lambda _s: None)
        monkeypatch.setenv("INDEX_PII_REDACT", "false")
        with pytest.raises(RuntimeError, match="upsert err"):
            idx._add_chunks(collected, batch_size=10)

        # 4. _add_chunks 正常写入 + 自适应限速延迟分支 (442-446)
        idx.retriever.add_documents = lambda **_k: None
        fake_throttle = types.ModuleType("src.utils.adaptive_throttle")
        fake_throttle.throttle_delay = lambda: (0.05, "cpu_warm")
        monkeypatch.setitem(sys.modules, "src.utils.adaptive_throttle", fake_throttle)
        assert idx._add_chunks(collected, batch_size=10) == 1

        fake_throttle.throttle_delay = lambda: (_ for _ in ()).throw(RuntimeError("t"))
        assert idx._add_chunks(collected, batch_size=10) == 1

        # 5. _run_full 无可用分块提前返回 (587-588)
        empty_dir = tmp_path / "empty_sub"
        empty_dir.mkdir()
        monkeypatch.setattr(idx, "_list_files", lambda _p: [])
        stats = idx._run_full(empty_dir, qi.IndexStats(), 10, 1, mode="skip")
        assert stats.files == 0 and stats.added == 0

        # 6. _run_incremental: relative_to ValueError (625-626) + 指纹异常 (630-633) + 变化文件无块 (705-706)
        outside_file = tmp_path / "outside.txt"
        outside_file.write_text("hi", encoding="utf-8")
        bad_fp_file = empty_dir / "bad_fp.txt"
        bad_fp_file.write_text("short", encoding="utf-8")
        short_file = empty_dir / "tiny.txt"
        short_file.write_text("hi", encoding="utf-8")

        monkeypatch.setattr(qi, "scan_existing", lambda _cl, _c: {})
        monkeypatch.setattr(
            idx, "_list_files", lambda _p: [outside_file, bad_fp_file, short_file]
        )

        def _flaky_fp(fp):
            if fp == bad_fp_file:
                raise OSError("stat err")
            return "hash123", 1.0

        monkeypatch.setattr(qi, "file_fingerprint", _flaky_fp)
        monkeypatch.setattr(idx, "_parse_blocks", lambda _fp: [])
        inc_stats = idx._run_incremental(empty_dir, qi.IndexStats(), 10, 1)
        assert inc_stats.errors == 1 and inc_stats.added == 0


# ============================================================
# 3. src/tools/mcp_server.py
# ============================================================


class TestMCPServerWave4L1:
    def test_stdio_detach_errors_http_security_import_fail_and_main(
        self, monkeypatch, tmp_path
    ):
        import src.tools.mcp_server as ms

        # 1. flush/detach 抛异常兜底 (754-755, 758-759)
        class _BadWrapper:
            def __init__(self, *_a, **_k):
                pass

            def __iter__(self):
                return iter([])

            def flush(self):
                raise OSError("flush fail")

            def detach(self):
                raise OSError("detach fail")

        in_buf = io.BytesIO(b"")
        out_buf = io.BytesIO()
        orig_in = SimpleNamespace(buffer=in_buf)
        orig_out = SimpleNamespace(buffer=out_buf)
        monkeypatch.setattr(sys, "stdin", orig_in)
        monkeypatch.setattr(sys, "stdout", orig_out)
        monkeypatch.setattr(io, "TextIOWrapper", _BadWrapper)
        ms.run_stdio()
        assert sys.stdin is orig_in
        assert sys.stdout is orig_out
        assert in_buf.closed is False
        assert out_buf.closed is False

        # 2. run_streamable_http 当 src.security 不可导入时 (812-813, 830-831)
        created_apps = []

        class _DummyFlask:
            def __init__(self, _name):
                self.routes = {}
                self.run_kwargs = None
                created_apps.append(self)

            def route(self, path, methods=None):
                def _dec(fn):
                    self.routes[(path, tuple(methods or ["GET"]))] = fn
                    return fn

                return _dec

            def run(self, **kw):
                self.run_kwargs = kw

        fake_flask = types.ModuleType("flask")
        fake_flask.Flask = _DummyFlask
        fake_flask.Response = lambda body, **kw: SimpleNamespace(body=body, **kw)
        fake_flask.request = SimpleNamespace(
            headers={},
            get_json=lambda force=True: {"jsonrpc": "2.0", "id": 1, "method": "ping"},
        )
        monkeypatch.setitem(sys.modules, "flask", fake_flask)
        monkeypatch.setitem(sys.modules, "src.security", None)
        ms.run_streamable_http()
        assert len(created_apps) == 1
        assert created_apps[0].run_kwargs is not None
        assert ("/mcp", ("POST",)) in created_apps[0].routes

        # 3. __main__ 入口 (stdio 与 http 两条分支)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "stdin", io.StringIO(""))
        monkeypatch.setattr(sys, "stdout", io.StringIO())
        monkeypatch.setattr(sys, "argv", ["mcp_server.py", "--transport", "stdio"])
        root_logger = logging.getLogger()
        before_handlers = list(root_logger.handlers)
        try:
            runpy.run_path(ms.__file__, run_name="__main__")
        finally:
            for h in list(root_logger.handlers):
                if h not in before_handlers:
                    root_logger.removeHandler(h)
                    try:
                        h.close()
                    except Exception:
                        pass

        monkeypatch.setattr(
            sys, "argv", ["mcp_server.py", "--transport", "http", "--port", "18080"]
        )
        runpy.run_path(ms.__file__, run_name="__main__")


# ============================================================
# 4. src/tools/modules/prompt_manager.py
# ============================================================


class TestPromptManagerWave4L1:
    def test_prompt_manager_cache_eviction_and_main(self, monkeypatch, tmp_path):
        import src.tools.modules.prompt_manager as pm_mod

        pm = pm_mod.PromptManager(prompts_dir=str(tmp_path / "p_dir"))
        pm.save_prompt("sys", "v1", "hello {{x}}")
        # 触发缓存命中写入，再覆盖同版本以触发 cache 清除 (82, 156)
        loaded = pm.load_prompt("sys", version="latest", variables={"x": "world"})
        assert loaded == "hello world"
        pm.save_prompt("sys", "v1", "updated {{x}}")
        assert (
            pm.load_prompt("sys", version="v1", variables={"x": "ok"}) == "updated ok"
        )

        # __main__ -> demo_prompt_manager (357-386)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(sys, "argv", ["prompt_manager.py"])
        runpy.run_path(pm_mod.__file__, run_name="__main__")
        assert (tmp_path / "prompts" / "system_prompt_v1.txt").is_file()


# ============================================================
# 5. src/observability/tracer.py
# ============================================================


class TestTracerWave4L1:
    def test_tracer_langfuse_edge_cases_and_main(self, monkeypatch):
        tr = importlib.import_module("src.observability.tracer")
        tr = sys.modules["src.observability.tracer"]

        # 1. _init_langfuse 密钥缺失 (130-131)
        monkeypatch.setattr(
            tr, "_load_langfuse", lambda: {"Langfuse": lambda **_k: None}
        )
        monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
        monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
        t_no_key = tr.Tracer(backend="langfuse")
        assert t_no_key.backend == "console"

        # 2. _init_langfuse Langfuse 初始化抛异常 (141-144)
        monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
        monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
        monkeypatch.setattr(
            tr,
            "_load_langfuse",
            lambda: {
                "Langfuse": lambda **_k: (_ for _ in ()).throw(RuntimeError("lf init"))
            },
        )
        t_fail = tr.Tracer(backend="langfuse")
        assert t_fail.backend == "console"

        # 3. trace_llm_call 有 span + token_usage (293)
        updates = []

        class _FakeSpan:
            def update(self, metadata=None):
                updates.append(metadata)

        class _SpanTracer:
            def span(self, _name):
                from contextlib import contextmanager

                @contextmanager
                def _cm():
                    yield _FakeSpan()

                return _cm()

        monkeypatch.setattr(tr, "tracer", _SpanTracer())

        @tr.trace_llm_call(model="gpt-4")
        def _call():
            return SimpleNamespace(
                response_metadata={
                    "token_usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": 4,
                        "total_tokens": 7,
                    }
                }
            )

        _call()
        assert len(updates) == 1 and updates[0]["total_tokens"] == 7

        # 4. __main__ 入口 (455-475)
        monkeypatch.setattr(time, "sleep", lambda _s: None)
        runpy.run_path(tr.__file__, run_name="__main__")


# ============================================================
# 6. src/intent/intent_classifier_v2.py
# ============================================================


class TestIntentClassifierV2Wave4L1:
    def test_llm_errors_default_l2_and_main(self, monkeypatch):
        import src.intent.intent_classifier_v2 as ic

        clf = ic.IntentClassifier(use_llm=True, llm_threshold=0.9)

        # 空内容报错 (282)
        class _EmptyRespClient:
            def __init__(self, timeout=30.0):
                pass

            def post(self, *_a, **_k):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "choices": [
                            {"message": {"content": "", "reasoning_content": ""}}
                        ]
                    },
                )

        monkeypatch.setattr(ic.httpx, "Client", _EmptyRespClient)
        with pytest.raises(Exception, match="LLM返回空内容"):
            clf._llm_classify("测试")

        # 无法解析 JSON (290)
        class _BadJsonClient:
            def __init__(self, timeout=30.0):
                pass

            def post(self, *_a, **_k):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "choices": [{"message": {"content": "纯文本无JSON"}}]
                    },
                )

        monkeypatch.setattr(ic.httpx, "Client", _BadJsonClient)
        with pytest.raises(Exception, match="无法解析 LLM 输出"):
            clf._llm_classify("测试")

        # _rule_based_l2 默认"如何/怎么"与"是什么/什么是"分支 (409, 411)
        l2_how, _, _ = clf._rule_based_l2("如何继续", ic.IntentL1.KNOWLEDGE_QUERY)
        assert l2_how == ic.IntentL2.API_USAGE
        l2_what, _, _ = clf._rule_based_l2("什么是X", ic.IntentL1.KNOWLEDGE_QUERY)
        assert l2_what == ic.IntentL2.CONCEPT

        # __main__ (429-450)
        class _OkClient:
            def __init__(self, timeout=30.0):
                pass

            def post(self, *_a, **_k):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"intent_l1":"知识查询","intent_l2":"API用法","confidence":0.9}'
                                }
                            }
                        ]
                    },
                )

        monkeypatch.setattr(ic.httpx, "Client", _OkClient)
        runpy.run_path(ic.__file__, run_name="__main__")


# ============================================================
# 7. src/retrieval/enhanced_knowledge_retrieval.py
# ============================================================


class TestEnhancedKnowledgeRetrievalWave4L1:
    def test_rerank_config_import_fallback_and_main(self, monkeypatch):
        import src.retrieval.enhanced_knowledge_retrieval as ekr

        obj = ekr.EnhancedKnowledgeRetrieval(base_retriever=SimpleNamespace())
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "src.config", None)
            docs = [{"content": "doc1", "similarity": 0.9}]
            assert obj._rerank("q", docs, top_k=1) == docs

        # __main__ (644-670)
        fake_ur = types.ModuleType("src.retrieval.unified_retriever")

        class _FakeUnified:
            def __init__(self, **_k):
                pass

            def search(self, query, top_k=5, mode="simple"):
                return {
                    "results": [
                        {
                            "source": "a.md",
                            "page": 1,
                            "content": "LangChain LCEL",
                            "similarity": 0.85,
                        }
                    ],
                    "confidence": "high",
                    "optimized_query": query,
                }

        fake_ur.UnifiedRetriever = _FakeUnified
        monkeypatch.setitem(sys.modules, "src.retrieval.unified_retriever", fake_ur)
        monkeypatch.setenv("ENABLE_WEB_FALLBACK", "false")
        runpy.run_path(ekr.__file__, run_name="__main__")


# ============================================================
# 8. src/retrieval/agentic_tools.py
# ============================================================


class TestAgenticToolsWave4L1:
    def test_base_class_graph_edge_none_web_import_and_kb_stats(
        self, monkeypatch, tmp_path
    ):
        import src.retrieval.agentic_tools as at

        # 1. RetrievalTool 抽象基类方法体 (36, 41)
        class _DummyTool(at.RetrievalTool):
            def search(self, query: str, **kwargs):
                return super().search(query, **kwargs)

            def get_description(self) -> str:
                return super().get_description()

        dt = _DummyTool()
        assert dt.search("q") is None
        assert dt.get_description() is None

        # 2. GraphSearchTool 加载已存在的 JSON 图文件（已移除不安全的 pickle）+ edge_data 空分支 (241, 262)
        import json as _json
        from networkx.readwrite import json_graph

        nx = pytest.importorskip("networkx")

        g = nx.DiGraph()
        g.add_edge("A", "B", relation="依赖")
        jpath = tmp_path / "g.json"
        jpath.write_text(
            _json.dumps(json_graph.node_link_data(g), ensure_ascii=False),
            encoding="utf-8",
        )
        gs = at.GraphSearchTool(graph_path=str(jpath))
        assert "A" in gs.graph

        class _EmptyGraph:
            nodes = ["A"]

            def __contains__(self, x):
                return x == "A"

            def successors(self, _e):
                return ["B"]

            def predecessors(self, _e):
                return ["C"]

            def get_edge_data(self, _u, _v):
                return None

        gs.graph = _EmptyGraph()
        assert gs.search("A") == []

        # 3. WebSearchTool 缺 duckduckgo_search (336)
        monkeypatch.setitem(sys.modules, "duckduckgo_search", None)
        assert at.WebSearchTool().search("q") == []

        # 4. KBStatsTool 异常与 CPU 分支 (386-387, 394-395, 409, 412-413, 426-427)
        with monkeypatch.context() as m:
            fake_cfg = types.ModuleType("src.config")
            fake_cfg.get_chroma_client = lambda: SimpleNamespace(
                list_collections=lambda: []
            )
            fake_cfg.DOCS_DIR = (
                object()
            )  # os.path.isdir(object()) -> TypeError -> 426-427
            m.setitem(sys.modules, "src.config", fake_cfg)

            fake_torch = types.ModuleType("torch")
            fake_torch.__version__ = "2.0.0"
            fake_torch.cuda = SimpleNamespace(is_available=lambda: False)
            m.setitem(sys.modules, "torch", fake_torch)
            stats_cpu = at.KBStatsTool()._collect_stats()
            assert "CPU模式" in stats_cpu and "未配置" in stats_cpu

            m.setitem(sys.modules, "torch", None)
            stats_no_torch = at.KBStatsTool()._collect_stats()
            assert "PyTorch 未安装" in stats_no_torch


# ============================================================
# 9. src/evaluation/intent_evaluator.py
# ============================================================


class TestIntentEvaluatorWave4L1:
    def test_expected_route_report_fail_and_main(self, monkeypatch, tmp_path):
        import src.evaluation.intent_evaluator as ie
        import src.intent.intent_classifier_v2 as ic

        ev = ie.IntentEvaluator(classifier=SimpleNamespace())  # type: ignore[arg-type]
        assert (
            ev._get_expected_route(need_tool=True, should_refuse=False) == "kb_and_tool"
        )

        # l1_accuracy < 0.90 分支 (161)
        ev.print_report(
            {
                "total": 2,
                "l1_correct": 1,
                "l2_correct": 1,
                "route_correct": 1,
                "l1_accuracy": 0.5,
                "l2_accuracy": 0.5,
                "route_accuracy": 0.5,
                "low_confidence_cases": [],
                "error_cases": [],
            }
        )

        # __main__ (190-225)
        monkeypatch.chdir(tmp_path)
        eval_dir = tmp_path / "data" / "evaluation"
        eval_dir.mkdir(parents=True)
        (eval_dir / "evaluation_dataset_150_v3_real.json").write_text(
            json.dumps(
                [
                    {
                        "query": "LangChain 是什么？",
                        "intent_l1": "知识查询",
                        "intent_l2": "概念解释",
                        "need_tool_call": False,
                        "should_refuse": False,
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        class _OkClient:
            def __init__(self, timeout=30.0):
                pass

            def post(self, *_a, **_k):
                return SimpleNamespace(
                    status_code=200,
                    json=lambda: {
                        "choices": [
                            {
                                "message": {
                                    "content": '{"intent_l1":"知识查询","intent_l2":"概念解释","confidence":0.9}'
                                }
                            }
                        ]
                    },
                )

        monkeypatch.setattr(ic.httpx, "Client", _OkClient)
        runpy.run_path(ie.__file__, run_name="__main__")
        assert (eval_dir / "intent_eval_results.json").is_file()


# ============================================================
# 10. src/graph.py
# ============================================================


class TestGraphMainWave4L1:
    def test_graph_main_usage_exit_and_run(self, monkeypatch, tmp_path):
        import src.graph as g
        import src.pipeline.caches as caches
        import src.pipeline.run as prun

        # 参数不足退出 (210-213)
        monkeypatch.setattr(sys, "argv", ["graph.py"])
        with pytest.raises(SystemExit) as exc:
            runpy.run_path(g.__file__, run_name="__main__")
        assert exc.value.code == 1

        # 正常执行路径 (215-230)
        monkeypatch.setattr(
            caches,
            "get_indexer",
            lambda _c: SimpleNamespace(index_directory=lambda _d: 3),
        )
        monkeypatch.setattr(
            prun,
            "query",
            lambda q, collection_name="cli_kb": {
                "answer": f"ans:{q}",
                "hallucination_score": 0.1,
                "citations": [{"source": "a"}],
                "conflicts": [],
                "history": ["step1"],
            },
        )
        monkeypatch.setattr(sys, "argv", ["graph.py", str(tmp_path), "什么是RAG"])
        runpy.run_path(g.__file__, run_name="__main__")


# ============================================================
# 11. src/observability/cost_tracker.py
# ============================================================


class TestCostTrackerWave4L1:
    def test_tiktoken_fallback_tenant_fallback_and_main(self, monkeypatch):
        importlib.import_module("src.observability.cost_tracker")
        ct = sys.modules["src.observability.cost_tracker"]

        # _resolve_tenant(None) 降级分支 (132-133)
        monkeypatch.setitem(sys.modules, "src.multitenant.context", None)
        assert ct._resolve_tenant(None) == "default"

        # tiktoken 缺失降级分支 (54-56, 177)，使用隔离模块避免重定义全局 TokenUsage/BudgetExceededError 类对象
        with monkeypatch.context() as m:
            m.setitem(sys.modules, "tiktoken", None)
            spec = importlib.util.spec_from_file_location("_ct_cov_no_tk", ct.__file__)
            assert spec is not None and spec.loader is not None
            ct_iso = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ct_iso)
            assert ct_iso.TIKTOKEN_AVAILABLE is False
            tracker = ct_iso.CostTracker()
            assert tracker.count_tokens("hello") == int(5 * 1.3)

        # __main__ (630-655)：隔离 tiktoken，避免无缓存时联网拉取 BPE 词表
        with monkeypatch.context() as m:
            m.setitem(
                sys.modules,
                "tiktoken",
                SimpleNamespace(
                    encoding_for_model=lambda _m: SimpleNamespace(
                        encode=lambda text: list(text)
                    )
                ),
            )
            runpy.run_path(ct.__file__, run_name="__main__")


# ============================================================
# 12. src/llm/key_pool.py
# ============================================================


class TestKeyPoolWave4L1:
    def test_key_pool_prefixes_json_filters_and_cooldown_expiry(self, monkeypatch):
        import src.llm.key_pool as kp

        kp.reset_pool_health()

        # masked_key 短密钥 (91)
        short_e = kp.KeyPoolEntry("groq", "https://x", "12345", "m", "groq:x#0")
        assert short_e.masked_key == "***"

        # 前缀探测 (104, 110, 112, 114, 116)
        assert kp.detect_provider_from_key("") is None
        assert kp.detect_provider_from_key("csk-123") == "cerebras"
        assert kp.detect_provider_from_key("ms-123") == "modelscope"
        assert kp.detect_provider_from_key("AIzaSyTest") == "gemini"
        assert kp.detect_provider_from_key("sk-ant-test") == "anthropic"

        # _make_entry 边界 (132, 137)
        assert kp._make_entry("", "abc") is None
        assert kp._make_entry("unknown_vendor", "abc") is None

        # JSON 数组 + 去重 + 字典无 provider 自动识别 (159, 173-175, 180)
        payload = json.dumps(
            [
                "gsk_testkey1234",
                "gsk_testkey1234",  # duplicate
                {"key": "csk-testkey5678"},
            ]
        )
        entries = kp.parse_key_pool(payload)
        assert len(entries) == 2
        assert entries[0].provider == "groq"
        assert entries[1].provider == "cerebras"

        # 空 slot_id 安全放行 (240, 286)
        kp.mark_slot_result("", False, "429")
        assert kp.is_slot_available("") is True

        # get_env_key_pool 按 provider 过滤 (307-308)
        monkeypatch.setenv("LLM_KEY_POOL", payload)
        filtered = kp.get_env_key_pool(provider_filter="groq")
        assert len(filtered) == 1 and filtered[0].provider == "groq"

        # 冷却已过期自动回到 ready (326)
        slot_id = filtered[0].slot_id
        with kp._health_lock:
            kp._slot_state[slot_id] = {
                "status": "cooldown",
                "cooldown_until": time.time() - 5.0,
                "reason": "429",
            }
        status_rows = kp.get_pool_status()
        groq_row = next(r for r in status_rows if r["slot_id"] == slot_id)
        assert groq_row["status"] == "ready"
        kp.reset_pool_health()


# ============================================================
# 13. 高收益补充模块（qdrant_hybrid / llm_judge / bm25_retriever / failover / ollama_helper / model_catalog）
# ============================================================


class TestExtraHighRoiWave4L1:
    def test_qdrant_hybrid_fallbacks(self, monkeypatch):
        import src.retrieval.qdrant_hybrid as qh

        # _cfg 异常回退 (34-35)：需同时移除 src 包属性与 sys.modules 项，避免读到真实 config.RRF_K
        with monkeypatch.context() as m:
            import src as src_pkg

            m.setitem(sys.modules, "src.config", None)
            m.delattr(src_pkg, "config", raising=False)
            assert qh._cfg("RRF_K", 60) == 60

        # _resolve_bm25 走 indexer.get_bm25() 成功与异常 (194-198)
        idx = SimpleNamespace(
            get_bm25=lambda: (
                SimpleNamespace(get_scores=lambda _t: [1.0]),
                [{"doc_id": "d1", "content": "c", "source": "s", "page": 1}],
            ),
            _get_embedder=lambda: SimpleNamespace(
                encode=lambda _q, convert_to_numpy=True: SimpleNamespace(
                    tolist=lambda: [[0.1, 0.2]]
                )
            ),
            retriever=SimpleNamespace(search=lambda **_k: []),
        )
        ret = qh.QdrantHybridRetriever(idx)
        kind, _obj, docs = ret._resolve_bm25()
        assert kind == "raw" and len(docs) == 1

        # source_filter 异常回退 (163-164)
        monkeypatch.setitem(sys.modules, "src.retrieval.source_filter", None)
        out = ret.retrieve("c", top_k=1)
        assert len(out) == 1

        # indexer.get_bm25() 抛异常 (194-196)
        idx_err = SimpleNamespace(
            get_bm25=lambda: (_ for _ in ()).throw(RuntimeError("e"))
        )
        assert qh.QdrantHybridRetriever(idx_err)._resolve_bm25() == (None, None, None)

        # BM25Retriever.search 异常 / 非 dict / 非法分数 (220-232)
        bad_bm25 = SimpleNamespace(
            search=lambda _q, top_k=16: (_ for _ in ()).throw(RuntimeError("s"))
        )
        assert qh.QdrantHybridRetriever(idx_err, bm25=bad_bm25)._bm25_search("q") == []

        weird_bm25 = SimpleNamespace(
            search=lambda _q, top_k=16: [
                "not-dict",
                {"doc_id": "1", "similarity": "bad"},
            ]
        )
        res_w = qh.QdrantHybridRetriever(idx_err, bm25=weird_bm25)._bm25_search("q")
        assert len(res_w) == 1 and res_w[0]["_bm25_score"] == 0.0

        # jieba / get_scores 异常 (240-242)
        bad_raw = SimpleNamespace(
            get_scores=lambda _t: (_ for _ in ()).throw(RuntimeError("score err"))
        )
        assert (
            qh.QdrantHybridRetriever(
                idx_err, bm25=(bad_raw, [{"doc_id": "1"}])
            )._bm25_search("q")
            == []
        )

    def test_llm_judge_and_feedback_io_errors(self, monkeypatch, tmp_path):
        import src.config as cfg
        import src.evaluation.llm_judge as lj

        judge = lj.LLMJudge()
        # _get_llm 走 src.config.get_llm (56-61)
        monkeypatch.setattr(cfg, "get_llm", lambda temperature=0: None)
        assert judge._get_llm() is None
        assert judge._score("p") == 5.0

        # 非数字回复 & invoke 异常 (89, 90-92)
        judge._llm = SimpleNamespace(
            invoke=lambda _m: SimpleNamespace(content="no digits")
        )
        assert judge._score("p") == 5.0
        judge._llm = SimpleNamespace(
            invoke=lambda _m: (_ for _ in ()).throw(RuntimeError("llm boom"))
        )
        assert judge._score("p") == 5.0

        # _eval_citations 无引用但上下文长 (174)
        assert judge._eval_citations("无引用回答", "x" * 60) == 3.0

        # feedback 读写异常分支 (339-340, 350-351, 357, 362-363)
        fb = tmp_path / "fb.json"
        monkeypatch.setattr(lj, "FEEDBACK_LOG_PATH", fb)
        assert lj.get_feedback_stats() == {
            "total": 0,
            "up": 0,
            "down": 0,
            "satisfaction_rate": 0,
        }
        fb.write_text("{bad json", encoding="utf-8")
        assert lj.get_feedback_stats()["total"] == 0
        lj.record_feedback("q", "a", "up")
        assert lj.get_feedback_stats()["total"] == 1

        # 写入失败 (350-351)
        monkeypatch.setattr(
            "builtins.open",
            lambda *_a, **_k: (_ for _ in ()).throw(OSError("ro fs")),
        )
        lj.record_feedback("q", "a", "down")

    def test_bm25_retriever_empty_and_error_branches(self, monkeypatch, tmp_path):
        from src.retrieval.bm25_retriever import BM25Retriever

        bm = BM25Retriever([])
        bm._build_index()
        assert bm.bm25 is None

        bm.update(
            [
                {
                    "doc_id": "1",
                    "content": "DeepRAG 向量检索",
                    "source": "a",
                    "page": 1,
                },
                {"doc_id": "2", "content": "普通文档内容", "source": "b", "page": 2},
                {
                    "doc_id": "3",
                    "content": "DeepRAG 向量检索 混合索引",
                    "source": "c",
                    "page": 3,
                },
            ]
        )
        hits = bm.search("DeepRAG 向量检索", top_k=3)
        assert len(hits) >= 2

        # 异常分支 (159-161, 185-186, 201-202, 224-225, 243-244)
        monkeypatch.setattr(
            bm, "_tokenize", lambda _t: (_ for _ in ()).throw(RuntimeError("tok"))
        )
        assert bm.search("q") == []
        bm.update([{"doc_id": "4", "content": "x"}])
        monkeypatch.setattr(
            bm, "_build_index", lambda: (_ for _ in ()).throw(RuntimeError("rm"))
        )
        bm.remove(["1"])
        bm.save(str(tmp_path / "no_dir" / "bm.pkl"))
        bm.load(str(tmp_path / "missing.pkl"))

    def test_failover_bound_stream_and_exhausted(self, monkeypatch):
        import src.llm.failover as fo

        # _NON_FAILOVER_TYPES 命中 (81)
        monkeypatch.setattr(fo, "_NON_FAILOVER_TYPES", (ValueError,))
        assert fo._is_failover_error(ValueError("429")) is False
        monkeypatch.setattr(fo, "_NON_FAILOVER_TYPES", ())

        class _MockModel:
            def __init__(self, fail_mode=None):
                self.fail_mode = fail_mode

            def bind(self, **_k):
                return self

            def invoke(self, _m, **_k):
                if self.fail_mode == "non_fo":
                    raise RuntimeError("logic bug")
                raise RuntimeError("429 rate_limit")

            def stream(self, _m, **_k):
                if self.fail_mode == "mid_yield":
                    yield "part1"
                    raise RuntimeError("429 mid stream")
                raise RuntimeError("429 rate_limit")

        # _BoundFailover invoke 非 failover 直接上抛 (118) & 耗尽上抛 (119)
        llm_non = fo.RuntimeFailoverLLM([("a", lambda: _MockModel("non_fo"))])
        with pytest.raises(RuntimeError, match="logic bug"):
            llm_non.bind(x=1).invoke("hi")

        llm_ex = fo.RuntimeFailoverLLM([("a", lambda: _MockModel())])
        with pytest.raises(RuntimeError, match="429"):
            llm_ex.bind().invoke("hi")
        with pytest.raises(RuntimeError, match="429"):
            list(llm_ex.bind().stream("hi"))

        # _BoundFailover stream 已 yield 后失败不再切换 (131-135)
        llm_mid = fo.RuntimeFailoverLLM(
            [("a", lambda: _MockModel("mid_yield")), ("b", lambda: _MockModel())]
        )
        with pytest.raises(RuntimeError, match="mid stream"):
            list(llm_mid.bind().stream("hi"))

        # RuntimeFailoverLLM.invoke / stream 耗尽 (221, 239)
        with pytest.raises(RuntimeError, match="429"):
            llm_ex.invoke("hi")
        with pytest.raises(RuntimeError, match="429"):
            list(llm_ex.stream("hi"))

        # key_pool 不可导入时的 _failover / _mark_ok (184-185, 197-198)
        monkeypatch.setitem(sys.modules, "src.llm.key_pool", None)
        llm_switch = fo.RuntimeFailoverLLM(
            [("a|1", lambda: _MockModel()), ("b|2", lambda: _MockModel())]
        )
        assert llm_switch._failover(RuntimeError("429")) is True
        llm_switch._mark_ok("b|2")

    def test_ollama_helper_and_model_catalog(self, monkeypatch):
        import src.config as cfg
        import src.llm.model_catalog as mc
        import src.llm.ollama_helper as oh

        # ollama_helper think=None + ollama 后端各分支 (56, 109-129)
        class _FakeHTTPResp:
            def __init__(self, raw: bytes):
                self._raw = raw

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

            def read(self):
                return self._raw

        monkeypatch.setattr(oh, "_think_enabled", False)
        monkeypatch.setattr(
            oh.urllib.request,
            "urlopen",
            lambda _req, timeout=60: _FakeHTTPResp(
                b'{"message":{"content":"ollama_ok_reply","thinking":""}}'
            ),
        )
        c, _ = oh.ollama_chat(
            [{"role": "user", "content": "hi"}], "qwen3:4b", think=None
        )
        assert c == "ollama_ok_reply"

        monkeypatch.setattr(cfg, "LLM_BACKEND", "ollama")
        monkeypatch.setattr(cfg, "LLM_MODEL", "qwen3:4b")
        assert (
            oh.ollama_chat_or_fallback(
                [{"role": "user", "content": "hi"}], "qwen3:4b", llm=None
            )
            == "ollama_ok_reply"
        )

        # content 短但有 thinking 回落 (123-125)
        monkeypatch.setattr(oh, "ollama_chat", lambda *_a, **_k: ("", "step1\nstep2"))
        assert "step2" in oh.ollama_chat_or_fallback(
            [{"role": "user", "content": "hi"}], "qwen3:4b", llm=None
        )

        # 空输出 / 异常回退 langchain (127-129)
        monkeypatch.setattr(oh, "ollama_chat", lambda *_a, **_k: ("", ""))
        fake_llm = SimpleNamespace(invoke=lambda _m: SimpleNamespace(content="lc_ok"))
        assert (
            oh.ollama_chat_or_fallback(
                [{"role": "user", "content": "hi"}], "qwen3:4b", llm=fake_llm
            )
            == "lc_ok"
        )
        monkeypatch.setattr(
            oh, "ollama_chat", lambda *_a, **_k: (_ for _ in ()).throw(OSError("down"))
        )
        assert (
            oh.ollama_chat_or_fallback(
                [{"role": "user", "content": "hi"}], "qwen3:4b", llm=fake_llm
            )
            == "lc_ok"
        )

        # model_catalog _parse_size / _fetch_ids / list_models (36-70, 136)
        assert mc._parse_size("35B") == 35.0
        assert mc._parse_size("500m") == 0.5
        monkeypatch.setattr(
            urllib.request,
            "urlopen",
            lambda req, timeout=25: _FakeHTTPResp(
                b'{"models":[{"name":"qwen3:32b"}]}'
                if "11434" in req.full_url
                else b'{"data":[{"id":""},{"id":"vendor/model-70b:free"}]}'
            ),
        )
        assert mc._fetch_ids("ollama") == ["qwen3:32b"]
        assert mc._fetch_ids("cerebras") == ["", "vendor/model-70b:free"]
        assert mc._fetch_ids("siliconcloud") == ["", "vendor/model-70b:free"]
        assert mc._fetch_ids("openrouter") == ["", "vendor/model-70b:free"]
        mc._CACHE.clear()
        res_mc = mc.list_models("openrouter")
        assert res_mc["models"][0]["id"] == "vendor/model-70b:free"
