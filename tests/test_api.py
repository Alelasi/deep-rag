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


def test_history_endpoint_never_500():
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
            "if (!code.includes('stage running') || !code.includes('setProgressStage(turn, 32, 72')) throw new Error('progress stage contract missing');"
        )
        run_js = subprocess.run(
            [node, "-e", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        assert run_js.returncode == 0, run_js.stderr or run_js.stdout

