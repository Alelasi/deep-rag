# -*- coding: utf-8 -*-
"""L1 离线单元测试 — model_cache 远程 embedding 客户端、动态维度与重建脚本护栏。"""
from __future__ import annotations

import json
import urllib.request

import pytest

pytestmark = pytest.mark.L1


def test_remote_embedding_client_encode_and_normalize(monkeypatch):
    from src.ui import model_cache as mc

    captured = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def read(self):
            # 故意打乱 index 顺序，验证客户端按 index 重排
            return json.dumps(
                {
                    "data": [
                        {"index": 1, "embedding": [0.0, 4.0]},
                        {"index": 0, "embedding": [3.0, 4.0]},
                    ]
                }
            ).encode("utf-8")

    def fake_urlopen(req, timeout=30):
        captured["url"] = req.full_url
        captured["auth"] = req.get_header("Authorization")
        captured["ua"] = req.get_header("User-agent")
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = mc._RemoteEmbeddingClient(
        "BAAI/bge-m3",
        "https://api.siliconflow.cn/v1/embeddings",
        "sk-demo",
        batch_size=2,
    )
    vecs = client.encode(["a", "b"], normalize_embeddings=True).tolist()
    assert captured["url"] == "https://api.siliconflow.cn/v1/embeddings"
    assert captured["auth"] == "Bearer sk-demo"
    assert captured["ua"] == "DeepRAG/0.2.9"
    assert captured["body"]["model"] == "BAAI/bge-m3"
    assert vecs[0] == pytest.approx([0.6, 0.8])
    assert vecs[1] == pytest.approx([0.0, 1.0])


def test_remote_embedding_client_http_error_includes_body(monkeypatch):
    import io
    import urllib.error

    from src.ui import model_cache as mc

    def fake_urlopen(req, timeout=30):
        raise urllib.error.HTTPError(
            req.full_url,
            404,
            "Not Found",
            hdrs=None,
            fp=io.BytesIO(b'{"errors":[{"message":"Model not found: baai/bge-m3"}]}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = mc._RemoteEmbeddingClient(
        "baai/bge-m3",
        "https://api.cloudflare.com/client/v4/accounts/abc/ai/v1",
        "tok",
    )
    with pytest.raises(RuntimeError, match="Model not found: baai/bge-m3"):
        client.encode(["hi"])


def test_remote_embedding_client_strips_angle_brackets_and_suffix(monkeypatch):
    from src.ui import model_cache as mc

    cli = mc._RemoteEmbeddingClient(
        "@cf/baai/bge-m3",
        "https://api.cloudflare.com/client/v4/accounts/<7a542bd6601604dbfa6a46d8fa812fac>/ai/v1/embeddings",
        " <tok-demo> ",
    )
    assert (
        cli.api_base
        == "https://api.cloudflare.com/client/v4/accounts/7a542bd6601604dbfa6a46d8fa812fac/ai/v1"
    )
    assert cli.api_key == "tok-demo"


def test_collections_all_picks_compatible_default_collection(monkeypatch):
    from scripts import api as api_mod
    from src import config as cfg
    from src.retrieval import qdrant_retriever as qr

    monkeypatch.setenv("EMBEDDING_DIM", "1024")
    monkeypatch.setattr(cfg, "QDRANT_COLLECTION", "general_kb")
    monkeypatch.setattr(
        qr,
        "list_collection_stats",
        lambda: [
            {"name": "general_kb", "points": 6146, "dim": 768},
            {"name": "general_kb_m3", "points": 6146, "dim": 1024},
            {"name": "proj_work", "points": 0, "dim": 768},
        ],
    )
    data = api_mod.collections_all(request_id="local")
    assert data["degraded"] is False
    assert data["embedding_dim"] == 1024
    assert data["default_collection"] == "general_kb_m3"
    assert data["collections"][0]["name"] == "general_kb_m3"
    assert data["collections"][0]["compatible"] is True
    by_name = {c["name"]: c for c in data["collections"]}
    assert by_name["general_kb"]["compatible"] is False


def test_get_embedding_model_api_mode_and_missing_key(monkeypatch):
    from src.ui import model_cache as mc

    mc.get_embedding_model.cache_clear()
    monkeypatch.setenv("EMBEDDING_PROVIDER", "api")
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_API_BASE", raising=False)
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("CLOUDFLARE_API_TOKEN", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="EMBEDDING_API_KEY"):
        mc.get_embedding_model("BAAI/bge-m3", "cpu")

    # 端点隔离：OpenRouter 不应误拿 SiliconFlow Key
    monkeypatch.setenv("EMBEDDING_API_BASE", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-sf-only")
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):
        mc.get_embedding_model("baai/bge-m3", "cpu")

    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("EMBEDDING_MODEL", "baai/bge-m3")
    cli = mc.get_embedding_model("ignored", "cpu")
    assert isinstance(cli, mc._RemoteEmbeddingClient)
    assert cli.model_name == "baai/bge-m3"
    assert cli.api_key == "sk-or-test"
    mc.get_embedding_model.cache_clear()

    # Cloudflare Workers AI 独立回落到 CLOUDFLARE_API_TOKEN
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setenv(
        "EMBEDDING_API_BASE",
        "https://api.cloudflare.com/client/v4/accounts/acc123/ai/v1",
    )
    monkeypatch.setenv("CLOUDFLARE_API_TOKEN", "cf-tok")
    monkeypatch.setenv("EMBEDDING_MODEL", "@cf/baai/bge-m3")
    cli_cf = mc.get_embedding_model("ignored", "cpu")
    assert cli_cf.api_key == "cf-tok"
    assert cli_cf.model_name == "@cf/baai/bge-m3"
    mc.get_embedding_model.cache_clear()


def test_qdrant_resolve_vector_size(monkeypatch):
    from src.retrieval import qdrant_retriever as qr

    monkeypatch.setenv("EMBEDDING_DIM", "1024")
    assert qr._resolve_vector_size() == 1024

    monkeypatch.setenv("EMBEDDING_DIM", "not-an-int")
    assert qr._resolve_vector_size() in (512, 768, 1024, 384)

    monkeypatch.delenv("EMBEDDING_DIM", raising=False)
    from src import config as cfg

    monkeypatch.setattr(cfg, "EMBEDDING_MODEL", "@cf/baai/bge-m3")
    assert qr._resolve_vector_size() == 1024


def test_reindex_script_guards_and_text_extract():
    from scripts import reindex_cloud_bge_m3 as rx

    rx._validate_target_name("general_kb_m3", "general_kb")
    with pytest.raises(ValueError, match="同名"):
        rx._validate_target_name("general_kb", "general_kb")
    with pytest.raises(ValueError, match="proj_"):
        rx._validate_target_name("proj_work", "general_kb")
    with pytest.raises(ValueError, match="不能为空"):
        rx._validate_target_name("  ", "general_kb")

    assert rx._extract_text({"content": "正文"}) == "正文"
    assert rx._extract_text({"content": " ", "text": "备选"}) == "备选"
    assert rx._extract_text({}) == ""


def test_pooled_embedder_auto_splits_on_400(monkeypatch):
    from scripts import reindex_cloud_bge_m3 as rx

    calls = []

    class _FakeResp:
        def __init__(self, status_code, payload=None, text=""):
            self.status_code = status_code
            self._payload = payload or {}
            self.text = text

        def json(self):
            return self._payload

    class _FakeClient:
        def post(self, url, headers=None, json=None):
            batch = json["input"]
            calls.append(len(batch))
            if len(batch) > 2:
                return _FakeResp(400, text="batch too large")
            return _FakeResp(
                200,
                {
                    "data": [
                        {"index": i, "embedding": [3.0, 4.0]}
                        for i in range(len(batch))
                    ]
                },
            )

        def close(self):
            pass

    emb = rx._PooledEmbedder(
        "@cf/baai/bge-m3",
        "https://api.cloudflare.com/client/v4/accounts/acc/ai/v1",
        "tok",
        expected_dim=2,
    )
    emb._client = _FakeClient()
    vecs = emb.encode_batch(["a", "b", "c", "d"])
    assert calls == [4, 2, 2]
    assert len(vecs) == 4
    assert vecs[0] == pytest.approx([0.6, 0.8])


def test_scroll_checkpoint_resume_and_shrink_on_timeout(tmp_path, monkeypatch):
    from scripts import reindex_cloud_bge_m3 as rx

    monkeypatch.setattr(rx, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(rx.time, "sleep", lambda _s: None)

    class _Pt:
        def __init__(self, pid, payload):
            self.id = pid
            self.payload = payload

    class _FakeQdrant:
        def __init__(self):
            self.calls = []
            self.failed_once = False

        def scroll(
            self,
            collection_name,
            limit,
            offset,
            with_payload,
            with_vectors,
            timeout=None,
        ):
            self.calls.append((offset, limit, timeout))
            if offset is None and not self.failed_once:
                self.failed_once = True
                raise TimeoutError("Deadline Exceeded")
            if offset is None:
                return ([_Pt("p1", {"content": "A"})], "off1")
            if offset == "off1":
                return ([_Pt("p2", {"content": "B"})], None)
            return ([], None)

    cli = _FakeQdrant()
    # 先模拟已有第 1 页的断点缓存，验证不会重拉 offset=None
    data_p, meta_p, _ = rx._cache_paths("general_kb")
    data_p.write_text('["p1", {"content": "A"}]\n', encoding="utf-8")
    meta_p.write_text(
        json.dumps({"complete": False, "next_offset": "off1", "pages": 1}),
        encoding="utf-8",
    )
    resumed = rx._load_or_scroll_points(cli, "general_kb", page_size=500)
    assert resumed == [("p1", {"content": "A"}), ("p2", {"content": "B"})]
    assert cli.calls == [("off1", 500, 60)]

    # 再次读取命中完整缓存，零网络调用
    cli.calls.clear()
    cached = rx._load_or_scroll_points(cli, "general_kb", page_size=500)
    assert cached == resumed
    assert cli.calls == []

    # 刷新缓存走从头拉取，遇首次超时自动缩页 500 -> 250 并完成两页
    cli.calls.clear()
    refreshed = rx._load_or_scroll_points(
        cli, "general_kb", page_size=500, refresh_cache=True
    )
    assert refreshed == resumed
    assert cli.calls[0] == (None, 500, 60)
    assert cli.calls[1] == (None, 250, 60)
    assert cli.calls[2] == ("off1", 250, 60)


def test_upsert_with_retry(monkeypatch):
    from scripts import reindex_cloud_bge_m3 as rx

    monkeypatch.setattr(rx.time, "sleep", lambda _s: None)
    attempts = {"n": 0}

    class _FakeQdrant:
        def upsert(self, collection_name, points, wait=False):
            attempts["n"] += 1
            if attempts["n"] < 2:
                raise ConnectionError("transient reset")

    rx._upsert_with_retry(_FakeQdrant(), "general_kb_m3", [1, 2])
    assert attempts["n"] == 2


def test_normalize_point_id_restores_int_and_keeps_uuid():
    from scripts import reindex_cloud_bge_m3 as rx

    assert rx._normalize_point_id("87443463") == 87443463
    assert isinstance(rx._normalize_point_id("87443463"), int)
    assert rx._normalize_point_id("0") == 0
    assert rx._normalize_point_id(9728) == 9728
    uid = "f0b57af8-74b3-45c7-bacf-d21f9347724f"
    assert rx._normalize_point_id(uid) == uid


def test_menu_validates_cf_account_id_against_token():
    from scripts import cloud_reindex_menu as m

    assert m._validate_cf_account_id("0123456789abcdef0123456789abcdef") == ""
    assert (
        m._extract_cf_account_id(
            "https://dash.cloudflare.com/0123456789abcdef0123456789abcdef/ai/workers-ai"
        )
        == "0123456789abcdef0123456789abcdef"
    )
    assert "Token" in m._validate_cf_account_id("cfut_example_fake_token_123456")
    assert "Token" in m._validate_cf_account_id("cfat_example_fake_token_123456")
    assert "32" in m._validate_cf_account_id("not-hex")

