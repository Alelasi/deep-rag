"""FastAPI 接口测试 — 使用根 api:app，Mock RAG 避免依赖向量库"""
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

# L1 禁网哨兵放行：FastAPI TestClient 走 httpx ASGI 内存传输，需创建 socket 对象，
# 但全部 RAG 已 mock、不连任何外网。显式放行避免哨兵误伤（见 conftest pytest_runtest_setup）。
pytestmark = [pytest.mark.L1, pytest.mark.socket_enabled]

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import os

# 单测不应污染 data/chat_history.json：持久化开关在调用时读取
os.environ.setdefault("DEEP_RAG_PERSIST_HISTORY", "false")

from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    data = r.json()
    assert data["status"] == "healthy"
    assert "version" in data
    assert "uptime_seconds" in data


def test_version():
    r = client.get("/version")
    assert r.status_code == 200
    body = r.json()
    assert "package_version" in body
    assert "capability_version" in body


def test_metrics():
    r = client.get("/metrics")
    assert r.status_code == 200
    assert "deeprag_uptime_seconds" in r.text


def test_query_endpoint_mocked():
    fake = {
        "answer": "【直接回答】测试答案",
        "citations": [{"source": "doc1", "page": 0, "text": "x"}],
        "hallucination_score": 0.1,
        "fact_check_passed": True,
        "relevant_count": 1,
        "conflicts": [],
        "history": ["ok"],
        "no_knowledge": False,
        "used_mock_web": False,
    }
    with patch("scripts.api.rag_query", return_value=fake):
        r = client.post(
            "/query",
            json={"question": "什么是测试", "collection_name": "default", "max_retries": 1},
        )
    assert r.status_code == 200
    data = r.json()
    assert data["answer"]
    assert data["request_id"]
    assert data["fact_check_passed"] is True


def test_query_empty_rejected():
    r = client.post("/query", json={"question": "  ", "collection_name": "default"})
    # pydantic min_length or sanitize
    assert r.status_code in (400, 422)


def test_index_path_denied(tmp_path, monkeypatch):
    monkeypatch.setenv("INDEX_ALLOWED_ROOTS", str(tmp_path / "allowed"))
    (tmp_path / "allowed").mkdir()
    outside = tmp_path / "hack"
    outside.mkdir()
    # reload validation uses env at call time for roots — ok
    r = client.post(
        "/index",
        json={"collection_name": "x", "docs_dir": str(outside)},
    )
    assert r.status_code in (403, 400)


def test_auth_when_key_set(monkeypatch):
    # conftest 里默认关了网页鉴权（接口用例不验登录层），这条要验鉴权必须自己打开
    monkeypatch.setenv("DEEP_RAG_WEB_AUTH", "on")
    monkeypatch.setenv("API_KEY", "prod-key-xyz")
    # force re-read
    r = client.get("/collections")
    # without key should 401 when auth enabled
    assert r.status_code == 401
    r2 = client.get("/collections", headers={"X-API-Key": "prod-key-xyz"})
    # may 200 with empty collections
    assert r2.status_code == 200


# ── 前端托管与只读端点（2026-12-07 方案 B）────────────────────────────


def test_frontend_index_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers.get("content-type", "")
    assert "DeepRAG" in r.text


def test_static_assets_served():
    css = client.get("/static/style.css")
    assert css.status_code == 200
    assert "css" in css.headers.get("content-type", "")
    js = client.get("/static/app.js")
    assert js.status_code == 200
    assert "javascript" in js.headers.get("content-type", "")


def test_query_stream_contract_matches_query():
    """SSE 的 answer 事件必须带齐 /query 的全部字段，否则前端要写两套解析。"""
    import json as _json

    fake = {
        "answer": "流式答案",
        "citations": [{"source": "doc1", "page": 3, "text": "证据"}],
        "hallucination_score": 0.25,
        "fact_check_passed": False,
        "relevant_count": 2,
        "conflicts": [{"kind": "numeric", "detail": "x"}],
        "history": ["retrieve ok", "grade ok"],
        "no_knowledge": False,
        "used_mock_web": True,
    }
    def fake_stream(*_a, **_kw):
        # 流式端点走 src.pipeline.run.stream_query，最后一个 metadata 事件带整份 state
        yield {"type": "stage", "name": "retrieve", "label": "检索", "elapsed_ms": 1}
        yield {"type": "token", "content": "流式"}
        yield {"type": "metadata", "state": fake}

    with patch("src.pipeline.run.stream_query", fake_stream):
        with client.stream(
            "POST",
            "/query/stream",
            json={"question": "流式契约测试", "collection_name": "default", "max_retries": 1},
        ) as resp:
            assert resp.status_code == 200
            body = "".join(resp.iter_text())

    events = [_json.loads(line[5:].strip()) for line in body.splitlines() if line.startswith("data:")]
    answers = [e for e in events if e.get("type") == "answer"]
    assert answers, body[:300]
    a = answers[0]
    for key in (
        "answer",
        "citations",
        "hallucination_score",
        "fact_check_passed",
        "relevant_count",
        "conflicts",
        "history",
        "mode",
        "no_knowledge",
        "used_mock_web",
        "request_id",
    ):
        assert key in a, f"answer 事件缺字段 {key}"
    assert a["citations"][0]["source"] == "doc1"
    assert a["fact_check_passed"] is False
    assert isinstance(a.get("stages"), list) and len(a["stages"]) == 1
    assert any(e.get("type") == "step" for e in events)


def test_report_detail_and_traversal(tmp_path, monkeypatch):
    import scripts.api as api_mod

    monkeypatch.setattr(api_mod, "REPORTS_DIR", tmp_path)
    (tmp_path / "ok.md").write_text("# 报告\n正文", encoding="utf-8")

    good = client.get("/evaluation/reports/ok.md")
    assert good.status_code == 200
    assert "报告" in good.json()["content"]

    for bad in ("..%2Fsecret.md", "%2E%2E%2Fsecret.md", "a%2F..%2Fb.md", ".hidden.md"):
        r = client.get(f"/evaluation/reports/{bad}")
        assert r.status_code in (400, 403, 404), (bad, r.status_code)


def test_dataset_whitelist_blocks_unknown():
    # 带 %2F 的穿越在路由层就匹配不到 {name}，拿 404；不在白名单的名字拿 400。
    assert client.get("/evaluation/datasets/..%2F..%2Fetc%2Fpasswd").status_code in (400, 404)
    assert client.get("/evaluation/datasets/not_in_whitelist.json").status_code == 400
    listing = client.get("/evaluation/datasets")
    assert listing.status_code == 200
    assert "items" in listing.json()


def test_collections_all_degrades_without_vector_db(monkeypatch):
    import src.retrieval.qdrant_retriever as qr

    def boom():
        raise RuntimeError("vector db down")

    monkeypatch.setattr(qr, "list_collection_stats", boom)
    r = client.get("/collections/all")
    assert r.status_code == 200
    body = r.json()
    assert body["degraded"] is True
    assert body["collections"] == []


def test_history_endpoint_never_500(monkeypatch, tmp_path):
    import src.ui.history_manager as hm

    monkeypatch.setattr(hm, "HISTORY_FILE", tmp_path / "chat_history.json")
    r = client.get("/history?limit=5")
    assert r.status_code == 200
    assert "items" in r.json()


def test_frontend_assets_contract():
    """校验前端页面关键修复：集合切换器、一键演示、Enter 发送提示、完成态不保留 pre-wrap。"""
    html = client.get("/").text
    assert 'id="qa-collection"' in html
    assert 'id="demo-presets"' in html
    assert "精确命中" in html and "跨概念融合" in html and "域外拒答" in html
    assert "Enter 发送" in html

    css = client.get("/static/style.css").text
    # .reply-body 本身不能带 white-space: pre-wrap，仅 .streaming 阶段保留
    import re as _re
    m = _re.search(r"\.reply-body\s*\{([^}]*)\}", css)
    assert m, "未找到 .reply-body 样式规则"
    assert "pre-wrap" not in m.group(1)
    assert ".reply-body.streaming" in css

    import shutil
    import subprocess
    node = shutil.which("node")
    if node:
        js_path = ROOT / "frontend" / "app.js"
        chk = subprocess.run(
            [node, "--check", str(js_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert chk.returncode == 0, chk.stderr
        script = (
            "const fs = require('fs'), vm = require('vm');"
            f"const code = fs.readFileSync({js_path.as_posix()!r}, 'utf8');"
            "const sb = {document:{querySelector:()=>null,querySelectorAll:()=>[],documentElement:{setAttribute:()=>{}}},"
            "window:{},localStorage:{getItem:()=>'',setItem:()=>{},removeItem:()=>{}},"
            "matchMedia:()=>({matches:false}),fetch:async()=>({ok:false,text:async()=>''}),"
            "setInterval:()=>0,setTimeout:()=>0,clearTimeout:()=>{},clearInterval:()=>{},console};"
            "vm.runInNewContext(code.slice(0, code.indexOf('(async function boot()')), sb);"
            "const h = sb.mdLite('【直接回答】结论。\\n\\n【详细解释】\\n1. 一\\n2. 二\\n\\n```py\\nx=1\\n```');"
            "if (h.includes('</p>\\n<')) throw new Error('extra newline in mdLite: ' + h);"
            "if (!h.includes('ans-direct') || !h.includes('<ol>') || !h.includes('<pre><code>x=1</code></pre>')) throw new Error('missing tags: ' + h);"
            "const q = sb.splitQueue('DNA误区？\\n，牛顿定律？\\n，周期表？');"
            "if (q.length !== 3 || q[1].startsWith('，')) throw new Error('splitQueue failed: ' + JSON.stringify(q));"
            "const b1 = sb.credibilityBanner({no_knowledge:false}, [{source:'a',text:'b'}]);"
            "if (!b1.includes('有据可查')) throw new Error('legacy banner regression: ' + b1);"
            "const b2 = sb.credibilityBanner({no_knowledge:false,relevant_count:0}, [{source:'a',text:'b'}]);"
            "if (!b2.includes('依据存疑')) throw new Error('zero relevant banner failed: ' + b2);"
            "const cHtml = sb.renderCitations([{source:'mbti.md',page:2,file_page:4,text:'Ni',vector_score:0.875,bm25_score:3.2,rrf_score:0.0156,heading_path:'认知功能 > Ni',source_collapsed_count:2,bib_penalized:true}]);"
            "for (const tok of ['vec 0.875','BM25 3.20','RRF 0.0156','第 4 页','同源折叠+2','参考文献降权','认知功能']) {"
            "  if (!cHtml.includes(tok)) throw new Error('missing citation badge ' + tok + ': ' + cHtml);"
            "}"
            "if (!code.includes('stage running') || !code.includes('setProgressStage(turn, 32, 72')) throw Error('progress stage contract missing');"
            "if (!code.includes('6 * 3600 * 1000')) throw new Error('session refresh interval missing');"
            "const dHtml = sb.renderDiagnostics({"
            "  retrieval:{mode:'enhanced',fusion_paths:['bm25','vector'],single_path_degraded:false,rerank_mode:'api',retrieved_count:2,relevant_count:1,bib_penalized_count:1,source_collapsed_total:2,top_score:0.85,confidence_low:false,"
            "    candidates:[{source:'a.md',page:1,file_page:3,grade:'relevant',relevance_score:0.85,bm25_score:3.1,vector_score:0.82,rrf_score:0.016,rerank_score:0.91,matched_paths:['bm25','vector'],bib_penalized:true,source_collapsed_count:2}]},"
            "  guardrails:{pipeline_nodes_mode:'offline_rules',rule_nodes_executed:['analyze_query','grade_documents'],llm_nodes_avoided:2,refuse_triggered:false,offline_fallback:true,offline_reason:'timeout',failover_events:[{from:'cerebras/q',to:'zhipu/glm-4-flash',reason:'429'}]},"
            "  cost:{llm_calls:1,input_tokens:120,output_tokens:45,total_tokens:165,cost_usd:0.0,token_method:'approx_1.3_per_char',ttft_ms:650,model:'zhipu/glm-4-flash'}"
            "});"
            "for (const tok of ['透明诊断台','bm25+vector','重排 api','规则节流 省 2 次模型节点','首字 0.65s','165 tok','切换 1 次 Failover','离线摘要兜底','文献-0.08','折叠+2','0.910']) {"
            "  if (!dHtml.includes(tok)) throw new Error('missing diag token ' + tok + ': ' + dHtml);"
            "}"
            "if (dHtml.includes('<script>')) throw new Error('unexpected script tag');"
        )
        run_js = subprocess.run(
            [node, "-e", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert run_js.returncode == 0, run_js.stderr or run_js.stdout


def test_web_auth_cookie_sliding_7days_and_https_proxy(monkeypatch, tmp_path):
    """启用网页登录时：支持 X-Forwarded-Proto HTTPS、7 天 cookie 续期、重启从 Qdrant 系统点恢复。"""
    import src.security.web_auth as wa

    monkeypatch.setenv("DEEP_RAG_WEB_AUTH", "on")
    monkeypatch.setattr(wa, "DATA_DIR", tmp_path)
    monkeypatch.setattr(wa, "USERS_FILE", tmp_path / "users.json")
    monkeypatch.setattr(wa, "SECRET_FILE", tmp_path / ".session_secret")
    monkeypatch.setattr(wa, "_cached_secret", None)
    monkeypatch.setattr(wa, "_qdrant_users_synced", False)
    monkeypatch.delenv("DEEP_RAG_SESSION_SECRET", raising=False)

    reg = client.post(
        "/auth/register",
        json={"username": "alice_7d", "password": "Password123!"},
        headers={"X-Forwarded-Proto": "https"},
    )
    assert reg.status_code == 200
    sc = reg.headers.get("set-cookie", "")
    assert "Max-Age=604800" in sc
    assert "Secure" in sc
    assert "HttpOnly" in sc

    # TestClient 默认走 http://testserver，Secure cookie 不会自动回传；通过 client.cookies 显式测试滑动续期
    token_val = reg.cookies.get(wa.COOKIE_NAME)
    assert token_val
    client.cookies.set(wa.COOKIE_NAME, token_val)
    try:
        me = client.get(
            "/auth/me",
            headers={"X-Forwarded-Proto": "https"},
        )
    finally:
        client.cookies.clear()
    assert me.status_code == 200
    assert me.json()["authenticated"] is True
    assert me.json()["username"] == "alice_7d"
    assert "Max-Age=604800" in me.headers.get("set-cookie", "")

    # 验证容器重启后通过 Qdrant 持久化恢复密钥和用户库
    stored_points = {}

    class _FakeSysQdrant:
        def get_collections(self):
            from types import SimpleNamespace

            return SimpleNamespace(collections=[SimpleNamespace(name="_deeprag_sys")])

        def upsert(self, collection_name, points):
            for pt in points:
                stored_points[pt.id] = pt.payload

        def retrieve(self, collection_name, ids, **_kw):
            from types import SimpleNamespace

            return [SimpleNamespace(id=i, payload=stored_points[i]) for i in ids if i in stored_points]

    monkeypatch.setenv("DEEP_RAG_AUTH_PERSIST_QDRANT", "1")
    monkeypatch.setattr(wa, "_get_sys_qdrant", lambda: _FakeSysQdrant())
    monkeypatch.setattr(wa, "_qdrant_secret_synced", False)
    # 在临时目录重新触发密钥同步与账号写入，模拟已落入 Qdrant
    old_secret = wa._secret()
    assert wa.create_user("bob_7d", "Password123!") == (True, "")
    # 清空本地文件与内存缓存，模拟 Render 容器重启丢盘
    (tmp_path / ".session_secret").unlink(missing_ok=True)
    (tmp_path / "users.json").unlink(missing_ok=True)
    monkeypatch.setattr(wa, "_cached_secret", None)
    monkeypatch.setattr(wa, "_qdrant_users_synced", False)
    monkeypatch.setattr(wa, "_qdrant_secret_synced", False)

    assert wa._secret() == old_secret
    assert wa.authenticate("bob_7d", "Password123!") is True


def test_cloud_state_upstash_rest_and_user_history_recovery(monkeypatch, tmp_path):
    """验证 Upstash Redis REST 持久化 + 个人问答历史跨重启恢复（零外网 mock）。"""
    import json as _json
    from src.security import cloud_state
    from src.ui import user_history

    kv = {}

    class _FakeResp:
        def __init__(self, status: int, body: dict):
            self.status = status
            self._body = _json.dumps(body).encode("utf-8")

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    def _fake_urlopen(req, timeout=8):
        cmd = _json.loads(req.data.decode("utf-8"))
        op = cmd[0]
        if op == "SET":
            kv[cmd[1]] = cmd[2]
            return _FakeResp(200, {"result": "OK"})
        if op == "GET":
            return _FakeResp(200, {"result": kv.get(cmd[1])})
        raise AssertionError(f"unexpected op: {op}")

    monkeypatch.setenv("DEEP_RAG_CLOUD_STATE", "1")
    monkeypatch.setenv("UPSTASH_REDIS_REST_URL", "https://demo-redis.upstash.io")
    monkeypatch.setenv("UPSTASH_REDIS_REST_TOKEN", "upstash-token-xyz")
    monkeypatch.setattr(cloud_state.urllib.request, "urlopen", _fake_urlopen)
    monkeypatch.setattr(user_history, "HISTORY_DIR", tmp_path / "history")
    user_history._SYNCED_USERS.clear()

    user_history.add("alice_7d", "为什么天是蓝的？", "瑞利散射。", mode="enhanced")
    assert "deeprag:history:alice_7d" in kv

    # 清空本地 history 目录与同步标记，模拟 Render 容器重启后本地盘被清空
    (tmp_path / "history" / "alice_7d.json").unlink()
    user_history._SYNCED_USERS.clear()
    restored = user_history.load("alice_7d", limit=10)
    assert len(restored) == 1
    assert restored[0]["question"] == "为什么天是蓝的？"
    assert restored[0]["answer"] == "瑞利散射。"

