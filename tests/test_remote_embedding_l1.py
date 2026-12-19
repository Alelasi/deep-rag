# -*- coding: utf-8 -*-
"""L1 离线单元测试 — model_cache 远程 embedding 客户端（零 torch、禁网 mock）。"""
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
        captured["body"] = json.loads(req.data.decode("utf-8"))
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = mc._RemoteEmbeddingClient(
        "BAAI/bge-m3", "https://api.siliconflow.cn/v1/", "sk-demo", batch_size=2
    )
    vecs = client.encode(["a", "b"], normalize_embeddings=True).tolist()
    assert captured["url"] == "https://api.siliconflow.cn/v1/embeddings"
    assert captured["auth"] == "Bearer sk-demo"
    assert captured["body"]["model"] == "BAAI/bge-m3"
    assert vecs[0] == pytest.approx([0.6, 0.8])
    assert vecs[1] == pytest.approx([0.0, 1.0])


def test_get_embedding_model_api_mode_and_missing_key(monkeypatch):
    from src.ui import model_cache as mc

    mc.get_embedding_model.cache_clear()
    monkeypatch.setenv("EMBEDDING_PROVIDER", "api")
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("SILICONFLOW_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="EMBEDDING_API_KEY"):
        mc.get_embedding_model("BAAI/bge-m3", "cpu")

    monkeypatch.setenv("SILICONFLOW_API_KEY", "sk-test")
    monkeypatch.setenv("EMBEDDING_MODEL", "netease-youdao/bce-embedding-base_v1")
    cli = mc.get_embedding_model("ignored", "cpu")
    assert isinstance(cli, mc._RemoteEmbeddingClient)
    assert cli.model_name == "netease-youdao/bce-embedding-base_v1"
    mc.get_embedding_model.cache_clear()
