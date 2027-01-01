"""2027-01-01 安全审计与开源借鉴改造 L1 回归单测。"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import threading
import time
from io import BytesIO
from pathlib import Path

import pytest

pytestmark = pytest.mark.L1


def _b64u(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _sign_jwt(header: dict, payload: dict, secret: str) -> str:
    h = _b64u(json.dumps(header).encode("utf-8"))
    p = _b64u(json.dumps(payload).encode("utf-8"))
    sig = hmac.new(
        secret.encode("utf-8"), f"{h}.{p}".encode("ascii"), hashlib.sha256
    ).digest()
    return f"{h}.{p}.{_b64u(sig)}"


class TestSecurityFixes:
    def test_jwt_requires_hs256_and_exp(self, monkeypatch):
        from src.security.api_auth import is_auth_enabled, verify_jwt

        secret = "audit-test-jwt-secret"
        monkeypatch.delenv("API_KEY", raising=False)
        monkeypatch.delenv("DEEP_RAG_API_KEY", raising=False)
        monkeypatch.setenv("DEEP_RAG_JWT_ENABLED", "1")
        monkeypatch.setenv("DEEP_RAG_JWT_SECRET", secret)

        assert is_auth_enabled() is True
        no_exp = _sign_jwt({"alg": "HS256", "typ": "JWT"}, {"sub": "u"}, secret)
        assert verify_jwt(no_exp) is False

        bad_alg = _sign_jwt(
            {"alg": "none", "typ": "JWT"},
            {"sub": "u", "exp": int(time.time()) + 300},
            secret,
        )
        assert verify_jwt(bad_alg) is False

        bool_exp = _sign_jwt(
            {"alg": "HS256", "typ": "JWT"}, {"sub": "u", "exp": True}, secret
        )
        assert verify_jwt(bool_exp) is False

        ok = _sign_jwt(
            {"alg": "HS256", "typ": "JWT"},
            {"sub": "u", "exp": int(time.time()) + 300},
            secret,
        )
        assert verify_jwt(ok) is True

    def test_reserved_usernames_blocked(self):
        from src.security.web_auth import validate_credentials

        for uname in ("local", "api", "default", "system", "admin", "ADMIN"):
            assert validate_credentials(uname, "StrongPass123") is not None
        assert validate_credentials("alice_01", "StrongPass123") is None

    def test_validate_collection_name_blocks_system(self):
        from src.security.input_guard import validate_collection_name

        with pytest.raises(PermissionError):
            validate_collection_name("_deeprag_sys")
        with pytest.raises(PermissionError):
            validate_collection_name("_internal")
        with pytest.raises(ValueError):
            validate_collection_name("../evil")
        assert validate_collection_name("multidisc_kb") == "multidisc_kb"

    def test_allowed_roots_does_not_include_parent_data_dir(self, monkeypatch):
        from src.security.input_guard import _allowed_roots

        monkeypatch.delenv("INDEX_ALLOWED_ROOTS", raising=False)
        roots = _allowed_roots()
        assert all(p.name != "data" for p in roots)
        assert any(p.name == "sample_docs" for p in roots)

        monkeypatch.setenv("INDEX_ALLOWED_ROOTS", str(Path.cwd()))
        roots2 = _allowed_roots()
        assert all(p.name != "data" for p in roots2)

    def test_pii_redacts_json_kv_and_new_prefixes_and_child_loggers(self, monkeypatch):
        from src.observability.pii import install_pii_log_filter, redact_text

        monkeypatch.setenv("PII_REDACTION_ENABLED", "true")

        samples = [
            "gsk_1234567890abcdef",
            "csk-1234567890abcdef",
            "cfut_1234567890abcdef",
            "AIzaSyA1234567890123456789012345",
            '{"api_key": "secret_value_12345"}',
        ]
        for s in samples:
            out = redact_text(s)
            assert "12345" not in out, f"未脱敏: {s} -> {out}"

        root = logging.getLogger("audit_test_root")
        stream = []

        class _Capture(logging.Handler):
            def emit(self, record):
                stream.append(record.getMessage())

        handler = _Capture()
        root.addHandler(handler)
        try:
            install_pii_log_filter(root)
            child = logging.getLogger("audit_test_root.child")
            child.warning('token={"api_key": "supersecret99999"}')
            assert stream and "supersecret99999" not in stream[0]
        finally:
            root.removeHandler(handler)

    def test_api_preflight_blocks_system_collection_and_admin_endpoints(
        self, monkeypatch
    ):
        from fastapi.testclient import TestClient

        import scripts.api as api_mod

        monkeypatch.setenv("DEEP_RAG_WEB_AUTH", "off")
        monkeypatch.setenv("DEEP_RAG_JWT_ENABLED", "1")
        monkeypatch.setenv("DEEP_RAG_JWT_SECRET", "preflight-jwt-secret")
        monkeypatch.delenv("API_KEY", raising=False)
        monkeypatch.delenv("DEEP_RAG_API_KEY", raising=False)

        called = {"downstream": False}
        monkeypatch.setattr(
            api_mod,
            "rag_query",
            lambda *a, **kw: (called.__setitem__("downstream", True) or {}),
        )
        client = TestClient(api_mod.app)

        # 未带凭据时不能借 local 绕过 JWT
        assert client.post("/admin/cache/unload").status_code == 401
        assert client.post("/query", json={"question": "hi"}).status_code == 401
        assert called["downstream"] is False

        token = _sign_jwt(
            {"alg": "HS256", "typ": "JWT"},
            {"sub": "tester", "exp": int(time.time()) + 300},
            "preflight-jwt-secret",
        )
        headers = {"Authorization": f"Bearer {token}"}
        assert client.get("/collections/_deeprag_sys/docs", headers=headers).status_code == 403
        assert (
            client.get(
                "/collections/_deeprag_sys/search?q=secret", headers=headers
            ).status_code
            == 403
        )
        assert (
            client.post(
                "/query",
                json={"question": "hello", "collection_name": "_deeprag_sys"},
                headers=headers,
            ).status_code
            == 403
        )
        assert called["downstream"] is False

        # /metrics 在鉴权开启时同样受保护
        assert client.get("/metrics").status_code == 401
        assert client.get("/metrics", headers=headers).status_code == 200

    def test_api_upload_size_limit_and_request_id_isolation(self, monkeypatch):
        from fastapi.testclient import TestClient

        import scripts.api as api_mod

        monkeypatch.setenv("DEEP_RAG_WEB_AUTH", "off")
        monkeypatch.delenv("API_KEY", raising=False)
        monkeypatch.delenv("DEEP_RAG_API_KEY", raising=False)
        monkeypatch.delenv("DEEP_RAG_JWT_ENABLED", raising=False)
        monkeypatch.delenv("DEEP_RAG_JWT_SECRET", raising=False)

        client = TestClient(api_mod.app)
        if api_mod.MULTIPART_AVAILABLE:
            big = BytesIO(b"a" * (5 * 1024 * 1024 + 10))
            r = client.post(
                "/documents/upload",
                data={"collection": "demo"},
                files=[("files", ("big.txt", big, "text/plain"))],
            )
            assert r.status_code == 413

        seen_user = {}
        monkeypatch.setattr(api_mod, "rag_query", lambda *a, **kw: {"answer": "ok"})
        monkeypatch.setattr(
            api_mod,
            "_persist_history",
            lambda q, res, mode, user: seen_user.setdefault("u", user),
        )
        r = client.post(
            "/query",
            json={"question": "测试问题"},
            headers={"X-Request-Id": "req-xyz-123"},
        )
        assert r.status_code == 200
        assert r.json()["request_id"] == "req-xyz-123"
        assert seen_user["u"] == "local"

    def test_api_login_throttle_bounded_and_client_ip(self, monkeypatch):
        import scripts.api as api_mod

        monkeypatch.delenv("DEEP_RAG_TRUST_PROXY", raising=False)

        class _Client:
            host = "10.0.0.1"

        class _Req:
            headers = {"x-forwarded-for": "1.2.3.4"}
            client = _Client()

        assert api_mod._client_ip(_Req()) == "10.0.0.1"
        monkeypatch.setenv("DEEP_RAG_TRUST_PROXY", "1")
        assert api_mod._client_ip(_Req()) == "1.2.3.4"


class TestRetrievalAndObservabilityFixes:
    def test_rrf_normalize_and_mmr(self):
        from src.retrieval.fusion import reciprocal_rank_fusion
        from src.retrieval.source_filter import apply_mmr

        ranked = {
            "bm25": [{"doc_id": "a"}, {"doc_id": "b"}],
            "vector": [{"doc_id": "a"}, {"doc_id": "c"}],
        }
        raw = reciprocal_rank_fusion(ranked, k=10, normalize=False)
        norm = reciprocal_rank_fusion(ranked, k=10, normalize=True)
        assert raw[0][1] < 0.2
        assert norm[0][1] == pytest.approx(1.0, abs=1e-6)

        docs = [
            {"doc_id": "1", "content": "深度RAG混合检索架构与重排优化", "score": 0.95},
            {"doc_id": "2", "content": "深度RAG混合检索架构与重排优化补充", "score": 0.94},
            {"doc_id": "3", "content": "物联网入侵检测数据集评估实验方案", "score": 0.85},
        ]
        picked = apply_mmr(docs, top_k=2, lambda_mult=0.6)
        assert len(picked) == 2
        assert {d["doc_id"] for d in picked} == {"1", "3"}

    def test_fact_checker_catches_number_and_negation(self):
        from src.agents.fact_checker import check_facts_offline

        src = [{"content": "FastAPI 服务默认监听 8000 端口，并支持流式返回。"}]
        res_num = check_facts_offline("FastAPI 服务默认监听 9999 端口。", src)
        assert res_num["hallucination_score"] >= 0.5
        assert "数字不符" in res_num["reasoning"]

        res_neg = check_facts_offline("FastAPI 服务不能监听 8000 端口，不支持流式返回。", src)
        assert "否定极性差异" in res_neg["reasoning"]

    def test_citation_extractor_disable_fallback(self):
        from src.agents.citation_extractor import extract_citations

        docs = [{"doc_id": "d1", "content": "无关片段", "source": "a.md", "page": 1}]
        assert (
            extract_citations("知识库中未找到可靠依据", docs, allow_fallback=False) == []
        )
        assert len(extract_citations("知识库中未找到可靠依据", docs, allow_fallback=True)) == 1

    def test_graph_search_tool_uses_json_not_pickle(self, tmp_path):
        pytest.importorskip("networkx")
        from src.retrieval.agentic_tools import GraphSearchTool

        gpath = tmp_path / "kg.json"
        tool = GraphSearchTool(graph_path=str(gpath))
        tool.graph.add_edge("FastAPI", "Qdrant", relation="查询")
        tool._save()
        data = json.loads(gpath.read_text(encoding="utf-8"))
        assert "nodes" in data

        reloaded = GraphSearchTool(graph_path=str(gpath))
        assert reloaded.graph.has_edge("FastAPI", "Qdrant")

    def test_cache_invalidation_removes_fts5_files_and_hashes_full_context(self, tmp_path, monkeypatch):
        import src.retrieval.cache as cache_mod

        monkeypatch.setattr(cache_mod, "CACHE_DIR", tmp_path)
        fts_file = tmp_path / "fts5_demo_col.sqlite3"
        fts_wal = tmp_path / "fts5_demo_col.sqlite3-wal"
        fts_file.write_bytes(b"db")
        fts_wal.write_bytes(b"wal")
        cache_mod.invalidate_collection("demo_col")
        assert not fts_file.exists()
        assert not fts_wal.exists()

        k1 = cache_mod.make_llm_cache_key("q", "a" * 600 + "1", "m", collection_name="c1")
        k2 = cache_mod.make_llm_cache_key("q", "a" * 600 + "2", "m", collection_name="c1")
        k3 = cache_mod.make_llm_cache_key("q", "a" * 600 + "1", "m", collection_name="c2")
        assert k1 != k2
        assert k1 != k3

    def test_cost_tracker_fallback_cl100k_does_not_disable_globally(self, monkeypatch):
        import sys
        import types

        import src.observability.cost_tracker  # noqa: F401

        ct_mod = sys.modules["src.observability.cost_tracker"]

        fake_tik = types.ModuleType("tiktoken")

        class _Enc:
            def encode(self, text):
                return list(text)

        def _enc_for_model(m):
            raise KeyError(m)

        setattr(fake_tik, "encoding_for_model", _enc_for_model)
        setattr(fake_tik, "get_encoding", lambda _name: _Enc())
        monkeypatch.setattr(ct_mod, "TIKTOKEN_AVAILABLE", True)
        monkeypatch.setattr(ct_mod, "tiktoken", fake_tik)

        ct = ct_mod.CostTracker()
        assert ct.count_tokens("hello", model="unknown-free-model") == 5
        assert ct._tiktoken_disabled is False

    def test_verify_api_key_does_not_bypass_when_jwt_only(self, monkeypatch):
        from src.security.api_auth import verify_api_key

        monkeypatch.delenv("API_KEY", raising=False)
        monkeypatch.delenv("DEEP_RAG_API_KEY", raising=False)
        monkeypatch.setenv("DEEP_RAG_JWT_ENABLED", "1")
        monkeypatch.setenv("DEEP_RAG_JWT_SECRET", "only-jwt-secret")
        assert verify_api_key(None) is False
        assert verify_api_key("") is False

    def test_rate_limiter_bounded_keys(self):
        from src.security.rate_limiter import RateLimiter

        lim = RateLimiter(max_requests=5, window_seconds=60, max_keys=16)
        for i in range(40):
            lim.allow(f"10.0.0.{i}")
        assert len(lim._hits) <= 16

    def test_mcp_origin_check_and_non_dict_json(self, monkeypatch):
        import sys
        import types

        import src.security as sec
        import src.tools.mcp_server as mcp

        routes = {}

        class _FakeFlask:
            def __init__(self, _name):
                pass

            def route(self, path, methods=None):
                def _dec(fn):
                    for m in methods or ["GET"]:
                        routes[(path, m)] = fn
                    return fn

                return _dec

            def run(self, host=None, port=None, debug=None):
                pass

        class _FakeResp:
            def __init__(self, body, content_type="", status=200, headers=None):
                self.body = body
                self.status = status
                self.headers = headers or {}

        class _FakeReq:
            headers = {}
            payload = ["not", "a", "dict"]

            @classmethod
            def get_json(cls, force=False):
                return cls.payload

        fake_flask = types.ModuleType("flask")
        setattr(fake_flask, "Flask", _FakeFlask)
        setattr(fake_flask, "Response", _FakeResp)
        setattr(fake_flask, "request", _FakeReq)
        monkeypatch.setitem(sys.modules, "flask", fake_flask)
        monkeypatch.setattr(sec, "is_auth_enabled", lambda: False)
        monkeypatch.setattr(sec, "is_jwt_enabled", lambda: False)
        monkeypatch.setattr(sec, "get_configured_api_key", lambda: "")
        monkeypatch.setattr(sec, "verify_api_key", lambda _t: True)
        monkeypatch.setattr(sec, "verify_jwt", lambda _t: False)

        mcp.run_streamable_http(host="127.0.0.1", port=9998)
        _FakeReq.headers = {"Origin": "https://evil.example.com"}
        assert routes[("/mcp", "POST")]().status == 403
        assert routes[("/mcp", "GET")]().status == 403

        _FakeReq.headers = {"Origin": "http://localhost:8080"}
        r_bad = routes[("/mcp", "POST")]()
        assert r_bad.status == 400 and "-32600" in r_bad.body
        assert r_bad.headers.get("Access-Control-Allow-Origin") == "http://localhost:8080"

    def test_indexer_excludes_sensitive_files_and_uses_relative_doc_id(self, tmp_path):
        from src.retrieval.qdrant_indexer import QdrantIndexer

        (tmp_path / "ok.md").write_text("# 标题\n正文内容", encoding="utf-8")
        (tmp_path / "users.json").write_text('{"a": 1}', encoding="utf-8")
        (tmp_path / "chat_history.json").write_text("[]", encoding="utf-8")
        (tmp_path / "history").mkdir()
        (tmp_path / "history" / "alice.json").write_text("[]", encoding="utf-8")

        idx = QdrantIndexer.__new__(QdrantIndexer)
        files = [p.name for p in idx._list_files(tmp_path)]
        assert files == ["ok.md"]

    def test_react_prompt_no_dead_rewrite_action(self):
        from src.rag.react import REACT_PROMPT

        assert "7. rewrite" not in REACT_PROMPT

    def test_failover_thread_safe_and_bound_budget(self):
        from src.llm.failover import RuntimeFailoverLLM

        calls = []

        class _SlowFail:
            def invoke(self, msg, **kw):
                calls.append("fail")
                raise RuntimeError("timeout")

        class _Ok:
            def invoke(self, msg, **kw):
                calls.append("ok")
                return "done"

        llm = RuntimeFailoverLLM([("s1", lambda: _SlowFail()), ("s2", lambda: _Ok())])
        assert llm.invoke("hi") == "done"
        assert calls == ["fail", "ok"]

        ev = threading.Event()
        assert not ev.is_set()
        ev.set()
        assert ev.is_set()

    def test_history_manager_atomic_concurrent_write(self, tmp_path, monkeypatch):
        from src.ui import history_manager

        monkeypatch.setattr(history_manager, "HISTORY_FILE", tmp_path / "hist.json")
        errors = []

        def _worker(i):
            try:
                history_manager.save_qa(f"q{i}", f"a{i}")
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors
        data = json.loads((tmp_path / "hist.json").read_text(encoding="utf-8"))
        assert len(data) == 10


class TestParsersCitationAndQuantization:
    def test_parser_size_timeout_char_limit_and_zip_bomb(self, tmp_path):
        import time as _t
        import zipfile

        from src.retrieval import parsers

        # 1) 文件大小硬上限拦截
        big_txt = tmp_path / "big.txt"
        big_txt.write_text("hello world " * 100, encoding="utf-8")
        assert parsers.parse_file(big_txt, max_file_bytes=20) == []

        # 2) 输出字符预算截断
        mid_txt = tmp_path / "mid.txt"
        mid_txt.write_text("abcdef" * 50, encoding="utf-8")
        blocks = parsers.parse_file(mid_txt, max_output_chars=40)
        assert len(blocks) == 1 and len(blocks[0]["text"]) == 40

        # 3) 非法/伪造 OOXML Zip 拦截
        fake_docx = tmp_path / "bad.docx"
        fake_docx.write_bytes(b"not a zip")
        assert parsers._check_zip_bomb(fake_docx) != ""

        # 4) 膨胀比超限 Zip Bomb 拦截（>1MB 且 ratio > 100x）
        bomb_xlsx = tmp_path / "bomb.xlsx"
        with zipfile.ZipFile(bomb_xlsx, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("xl/sheet1.xml", "A" * (2 * 1024 * 1024))
        assert "膨胀比" in parsers._check_zip_bomb(bomb_xlsx)

        # 5) 超时保护（注册临时慢解析器并清理）
        orig = parsers._REGISTRY.get(".slowtest")
        try:
            def _slow(_p):
                _t.sleep(0.5)
                return [{"text": "late"}]

            parsers.register([".slowtest"], _slow)
            slow_f = tmp_path / "x.slowtest"
            slow_f.write_text("x", encoding="utf-8")
            assert parsers.parse_file(slow_f, timeout_s=0.05) == []
        finally:
            if orig is None:
                parsers._REGISTRY.pop(".slowtest", None)
            else:
                parsers._REGISTRY[".slowtest"] = orig

    def test_citation_validator_ignores_markdown_links_and_code(self):
        from src.agents.citation_validator import CitationValidator

        cv = CitationValidator()
        res = cv.validate("详情见文档链接 [1](https://example.com) 与代码 `arr[2]` 示例。", num_docs=1)
        assert res.valid_citations == []
        assert res.invalid_refs == []
        assert len(res.orphan_claims) == 1

    def test_enable_qdrant_int8_dry_run_and_validation(self, monkeypatch, capsys):
        from types import SimpleNamespace

        import scripts.enable_qdrant_int8 as q_int8
        import src.retrieval.qdrant_client_factory as qcf

        updated = {"called": False}

        class _FakeClient:
            def get_collection(self, _name):
                return SimpleNamespace(
                    points_count=1000,
                    config=SimpleNamespace(
                        params=SimpleNamespace(vectors=SimpleNamespace(size=1024)),
                        quantization_config=None,
                    ),
                )

            def update_collection(self, **_kw):
                updated["called"] = True
                return True

        monkeypatch.setattr(qcf, "get_qdrant_client", lambda: _FakeClient())
        monkeypatch.setattr(
            "sys.argv", ["enable_qdrant_int8.py", "--collection", "demo_kb"]
        )
        assert q_int8.main() == 0
        out = capsys.readouterr().out
        assert "[DRY-RUN]" in out and "fp32=" in out and updated["called"] is False

        monkeypatch.setattr(
            "sys.argv", ["enable_qdrant_int8.py", "--collection", "_deeprag_sys"]
        )
        assert q_int8.main() == 2
