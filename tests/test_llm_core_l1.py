# -*- coding: utf-8 -*-
"""L1 离线单元测试 — LLM 核心门面与解码模块（无外网、零真实 API 调用）。

覆盖模块：
- src/llm/failover.py（RuntimeFailoverLLM / _BoundFailover / _is_failover_error）
- src/llm/constrained_decoder.py（StructuredOllamaWrapper / get_structured_llm / safe_parse_json）
- src/llm/model_catalog.py（_parse_size / list_models / 过滤与缓存）
"""
from __future__ import annotations

import logging
import pytest

pytestmark = pytest.mark.L1


# ---------------------------------------------------------------------------
# 1. RuntimeFailoverLLM
# ---------------------------------------------------------------------------
class _StubLLM:
    def __init__(self, name: str, reply="ok", exc: Exception | None = None, chunks=None, stream_fail_after: int | None = None):
        self.name = name
        self._llm_type = f"stub-{name}"
        self.reply = reply
        self.exc = exc
        self.chunks = chunks if chunks is not None else ["a", "b"]
        self.stream_fail_after = stream_fail_after
        self.calls = 0
        self.bound_calls = []

    def invoke(self, messages, **kwargs):
        self.calls += 1
        if self.exc is not None:
            raise self.exc
        return f"{self.name}:{self.reply}:{messages}"

    def stream(self, messages, **kwargs):
        self.calls += 1
        for i, ch in enumerate(self.chunks):
            if self.stream_fail_after is not None and i == self.stream_fail_after and self.exc:
                raise self.exc
            yield f"{self.name}:{ch}"
        if self.exc is not None and self.stream_fail_after is None:
            raise self.exc

    def bind(self, **kwargs):
        self.bound_calls.append(("bind", kwargs))
        return self

    def bind_tools(self, tools, **kwargs):
        self.bound_calls.append(("bind_tools", tools, kwargs))
        return self

    def with_structured_output(self, schema, **kwargs):
        self.bound_calls.append(("structured", schema, kwargs))
        return self


class TestRuntimeFailoverLLM:
    def test_empty_chain_raises(self):
        from src.llm.failover import RuntimeFailoverLLM

        with pytest.raises(ValueError, match="不能为空"):
            RuntimeFailoverLLM([])

    def test_failover_markers(self):
        from src.llm.failover import _is_failover_error

        assert _is_failover_error(RuntimeError("HTTP 1009 country_banned")) is True
        assert _is_failover_error(RuntimeError("403 Forbidden")) is True
        assert _is_failover_error(RuntimeError("Read timed out")) is True
        assert _is_failover_error(RuntimeError("insufficient_quota")) is True
        assert _is_failover_error(ValueError("bad prompt template")) is False

    def test_invoke_switches_on_failover_error_and_sticks(self, caplog):
        from src.llm.failover import build_failover_llm

        first = _StubLLM("cerebras", exc=RuntimeError("1009 country_banned"))
        second = _StubLLM("siliconcloud", reply="alive")
        llm = build_failover_llm([("cerebras", lambda: first), ("siliconcloud", lambda: second)])

        with caplog.at_level(logging.WARNING, logger="src.llm.failover"):
            out1 = llm.invoke("hi")
            out2 = llm.invoke("again")

        assert out1 == "siliconcloud:alive:hi"
        assert out2 == "siliconcloud:alive:again"
        assert llm.current_provider == "siliconcloud"
        assert first.calls == 1
        assert second.calls == 2
        assert "cerebras 失败" in caplog.text and "→ siliconcloud" in caplog.text

    def test_invoke_reraises_non_failover_error(self):
        from src.llm.failover import RuntimeFailoverLLM

        first = _StubLLM("a", exc=ValueError("invalid json schema"))
        second = _StubLLM("b")
        llm = RuntimeFailoverLLM([("a", lambda: first), ("b", lambda: second)])

        with pytest.raises(ValueError, match="invalid json schema"):
            llm.invoke("hi")
        assert llm.current_provider == "a"
        assert second.calls == 0

    def test_invoke_reraises_last_error_when_chain_exhausted(self):
        from src.llm.failover import RuntimeFailoverLLM

        first = _StubLLM("a", exc=RuntimeError("503 Service Unavailable"))
        second = _StubLLM("b", exc=RuntimeError("504 Gateway Timeout"))
        llm = RuntimeFailoverLLM([("a", lambda: first), ("b", lambda: second)])

        with pytest.raises(RuntimeError, match="504 Gateway Timeout"):
            llm.invoke("q")

    def test_stream_failover_before_yield_and_no_failover_after_yield(self):
        from src.llm.failover import RuntimeFailoverLLM

        first = _StubLLM("a", exc=RuntimeError("403 forbidden"), chunks=[])
        second = _StubLLM("b", chunks=["x", "y"])
        llm = RuntimeFailoverLLM([("a", lambda: first), ("b", lambda: second)])
        assert list(llm.stream("q")) == ["b:x", "b:y"]

        # 已产出首块后抛错：不得切换后端重试，避免前端内容拼接错乱
        partial = _StubLLM("p", exc=RuntimeError("502 bad gateway"), chunks=["first", "second"], stream_fail_after=1)
        backup = _StubLLM("bk")
        llm2 = RuntimeFailoverLLM([("p", lambda: partial), ("bk", lambda: backup)])
        gen = llm2.stream("q")
        assert next(gen) == "p:first"
        with pytest.raises(RuntimeError, match="502"):
            next(gen)
        assert backup.calls == 0

    def test_bind_variants_and_getattr_passthrough(self):
        from src.llm.failover import RuntimeFailoverLLM

        a = _StubLLM("a", exc=RuntimeError("timeout"))
        b = _StubLLM("b", reply="ok")
        llm = RuntimeFailoverLLM([("a", lambda: a), ("b", lambda: b)])

        assert llm._llm_type == "stub-a"
        with pytest.raises(AttributeError):
            _ = getattr(llm, "__nonexistent_dunder__")

        assert llm.bind(stop=["\n"]).invoke("m") == "b:ok:m"
        assert llm.bind_tools(["t1"]).invoke("m2") == "b:ok:m2"
        assert list(llm.with_structured_output({"type": "object"}).stream("s")) == ["b:a", "b:b"]
        assert ("bind", {"stop": ["\n"]}) in b.bound_calls
        assert any(c[0] == "bind_tools" for c in b.bound_calls)
        assert any(c[0] == "structured" for c in b.bound_calls)


# ---------------------------------------------------------------------------
# 2. Constrained Decoder
# ---------------------------------------------------------------------------
class _Msg:
    def __init__(self, content: str):
        self.content = content


class _OllamaLike:
    def __init__(self, reply: str, reject_format: bool = False):
        self._llm_type = "chat-ollama"
        self.base_url = "http://localhost:11434"
        self.reply = reply
        self.reject_format = reject_format
        self.formats_seen = []

    def invoke(self, messages, **kwargs):
        if self.reject_format and "format" in kwargs:
            raise TypeError("unexpected keyword argument 'format'")
        self.formats_seen.append(kwargs.get("format"))
        return _Msg(self.reply)


class _ApiLike:
    def __init__(self, fail_structured: bool = False):
        self._llm_type = "chat-openai"
        self.base_url = "https://example.invalid/v1"
        self.fail_structured = fail_structured

    def with_structured_output(self, schema):
        if self.fail_structured:
            raise NotImplementedError("no structured output")
        return {"wrapped": True, "schema": schema}

    def invoke(self, messages, **kwargs):
        return _Msg('{"score": 0.9, "reasoning": "ok"}')


class TestConstrainedDecoder:
    def test_safe_parse_json_variants(self):
        from src.llm.constrained_decoder import safe_parse_json

        assert safe_parse_json('{"a": 1}') == {"a": 1}
        assert safe_parse_json('说明：\n```json\n{"b": 2}\n```\n结束') == {"b": 2}
        assert safe_parse_json('```\n{"c": 3}\n```') == {"c": 3}
        assert safe_parse_json('prefix {"d": 4} suffix') == {"d": 4}
        assert safe_parse_json("completely invalid text") is None

    def test_structured_ollama_wrapper_valid_fallback_and_non_dict(self):
        from src.llm.constrained_decoder import (
            COMPARE_SCHEMA,
            DOC_GRADE_SCHEMA,
            StructuredOllamaWrapper,
        )

        # format 参数被支持 + 正常 JSON
        o1 = _OllamaLike('{"score": 0.8}')
        out1 = StructuredOllamaWrapper(o1, DOC_GRADE_SCHEMA).invoke("m")
        assert o1.formats_seen == ["json"]
        assert out1 == {"score": 0.8, "reasoning": ""}

        # format 参数抛 TypeError -> 回退普通调用 + markdown 围栏提取
        o2 = _OllamaLike('结果：\n```json\n{"verdict": "agree"}\n```', reject_format=True)
        out2 = StructuredOllamaWrapper(o2, COMPARE_SCHEMA).invoke("m")
        assert out2 == {"verdict": "agree", "conflict_points": [], "recommendation": "merge"}

        # 完全无法解析 / JSON 根为数组 -> 不崩溃，返回 schema 默认值
        o3 = _OllamaLike("not json at all")
        assert StructuredOllamaWrapper(o3, DOC_GRADE_SCHEMA).invoke("m") == {"score": 0.0, "reasoning": ""}

        o4 = _OllamaLike("[1, 2, 3]")
        assert StructuredOllamaWrapper(o4, DOC_GRADE_SCHEMA).invoke("m") == {"score": 0.0, "reasoning": ""}

    def test_get_structured_llm_routing(self):
        from src.llm.constrained_decoder import (
            DOC_GRADE_SCHEMA,
            StructuredOllamaWrapper,
            get_structured_llm,
        )

        w1 = get_structured_llm(_OllamaLike("{}"), DOC_GRADE_SCHEMA, backend="auto")
        assert isinstance(w1, StructuredOllamaWrapper)

        w2 = get_structured_llm(_ApiLike(fail_structured=False), DOC_GRADE_SCHEMA, backend="auto")
        assert w2 == {"wrapped": True, "schema": DOC_GRADE_SCHEMA}

        w3 = get_structured_llm(_ApiLike(fail_structured=True), DOC_GRADE_SCHEMA, backend="api")
        assert isinstance(w3, StructuredOllamaWrapper)
        assert w3.invoke("q") == {"score": 0.9, "reasoning": "ok"}


# ---------------------------------------------------------------------------
# 3. Model Catalog
# ---------------------------------------------------------------------------
class TestModelCatalog:
    def test_parse_size(self):
        from src.llm.model_catalog import _parse_size

        assert _parse_size("qwen-35b-instruct") == 35.0
        assert _parse_size("openai/gpt-oss-120b") == 120.0
        assert _parse_size("smolvlm2-500m") == pytest.approx(0.5)
        assert _parse_size("glm-4.5-flash") is None
        assert _parse_size("") is None

    def test_list_models_filters_small_and_caches(self, monkeypatch):
        import src.llm.model_catalog as mc

        mc._CACHE.clear()
        calls = []

        def fake_fetch(backend: str):
            calls.append(backend)
            return [
                "vendor/tiny-7b",
                "vendor/big-70b",
                "vendor/free-32b:free",
                "vendor/unlabeled",
            ]

        monkeypatch.setattr(mc, "_fetch_ids", fake_fetch)

        res = mc.list_models("TestBackend", include_small=False)
        ids = [m["id"] for m in res["models"]]
        assert "vendor/tiny-7b" not in ids
        # 免费模型排最前，其次按参数量降序
        assert ids[0] == "vendor/free-32b:free"
        assert ids[1] == "vendor/big-70b"
        assert "vendor/unlabeled" in ids

        # 第二次命中缓存不再调用 _fetch_ids
        res2 = mc.list_models("testbackend", include_small=True)
        assert len(calls) == 1
        assert "vendor/tiny-7b" in [m["id"] for m in res2["models"]]

    def test_list_models_fallback_on_error_and_empty_unknown(self, monkeypatch):
        import src.llm.model_catalog as mc

        mc._CACHE.clear()

        def boom(_backend: str):
            raise RuntimeError("offline")

        monkeypatch.setattr(mc, "_fetch_ids", boom)
        res_or = mc.list_models("openrouter")
        assert any(":free" in m["id"] for m in res_or["models"])

        res_unknown = mc.list_models("no_such_backend")
        assert res_unknown["models"] == []
        assert "no_such_backend" not in mc._CACHE
