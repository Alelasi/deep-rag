"""HTTP 嵌入后端：让 1GB 内存服务器零 torch 依赖。

服务器只跑 FastAPI + Qdrant 客户端 + SQLite FTS5 + jieba（常驻 <300MB），
把 768 维查询向量计算交给带 GPU 的嵌入服务 `scripts/embedding_server.py`。
接口兼容 SentenceTransformer.encode 的最小子集。
"""

from __future__ import annotations

import json
import os
import urllib.request
from urllib.parse import urlparse

import numpy as np


def _validate_http_url(url: str) -> str:
    """仅允许 http/https 协议，防止环境变量注入 file:// 等非预期协议。"""
    if urlparse(url).scheme not in ("http", "https"):
        raise ValueError(f"不支持的嵌入服务 URL 协议: {url}")
    return url


class HttpEmbedder:
    def __init__(self, url: str | None = None, timeout: float = 30.0):
        raw_url = url or os.getenv(
            "EMBEDDING_SERVICE_URL", "http://127.0.0.1:8011/embed"
        )
        self.url = _validate_http_url(raw_url)
        self.timeout = timeout

    def encode(self, texts, convert_to_numpy: bool = True, **kwargs):
        if isinstance(texts, str):
            texts = [texts]
        payload = json.dumps({"texts": list(texts)}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            self.url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(
                req, timeout=self.timeout
            ) as resp:  # nosec B310
                data = json.loads(resp.read().decode("utf-8"))
            vecs = np.asarray(data["embeddings"], dtype=np.float32)
            return vecs if convert_to_numpy else vecs.tolist()
        except (OSError, ValueError, KeyError):
            # 嵌入服务不可用时惰性回落到本地模型（仅此进程首次失败时加载 torch）
            from src.config import DEVICE, EMBEDDING_MODEL
            from src.ui.model_cache import get_embedding_model

            self._local = getattr(self, "_local", None) or get_embedding_model(
                EMBEDDING_MODEL, DEVICE
            )
            return self._local.encode(
                texts, convert_to_numpy=convert_to_numpy, **kwargs
            )

    def get_sentence_embedding_dimension(self) -> int:
        return int(vec) if (vec := os.getenv("EMBEDDING_DIM")) else 768
