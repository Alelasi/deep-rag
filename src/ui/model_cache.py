"""模型缓存 — 全局缓存 SentenceTransformer / 远程 API Embedding 和 LLM 实例。

低内存开关：
- `EMBEDDING_PROVIDER=api` 时返回零 torch 依赖的 `_RemoteEmbeddingClient`
  （兼容 `encode(texts, convert_to_numpy=...)`，默认直连 SiliconFlow `/v1/embeddings`），
  可将云端/低内存机器驻留内存从 ~1GB 压至 <150MB（前提：集合向量维度须与远程模型一致，
  如 768 维老库可用 `netease-youdao/bce-embedding-base_v1`，新库推荐免费 `BAAI/bge-m3` 1024 维）。
- 未设置时默认走本地 SentenceTransformer，原有 CUDA 行为完全不变。
"""

import functools
import json
import os
import urllib.request
from typing import List, Sequence


class _VectorArray(list):
    """轻量向量数组，兼容现有调用点的 `.tolist()` 与下标访问，免引入 numpy。"""

    def tolist(self) -> List[List[float]]:
        return [list(v) for v in self]


class _RemoteEmbeddingClient:
    """OpenAI 兼容 `/embeddings` 远程客户端（纯标准库，零 torch/sentence-transformers 开销）。"""

    def __init__(
        self,
        model_name: str,
        api_base: str,
        api_key: str,
        timeout: int = 30,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.api_base = api_base.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout
        self.batch_size = max(1, batch_size)

    def encode(
        self,
        texts: Sequence[str],
        convert_to_numpy: bool = False,
        normalize_embeddings: bool = False,
        **_kwargs,
    ):
        """按 batch 调用远程 `/embeddings`；返回支持 `.tolist()` 的二维向量列表。"""
        items = [str(t) for t in texts]
        if not items:
            return _VectorArray([])
        out: List[List[float]] = []
        url = f"{self.api_base}/embeddings"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        for i in range(0, len(items), self.batch_size):
            batch = items[i : i + self.batch_size]
            payload = json.dumps(
                {"model": self.model_name, "input": batch, "encoding_format": "float"}
            ).encode("utf-8")
            req = urllib.request.Request(
                url, data=payload, headers=headers, method="POST"
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            rows = sorted(data["data"], key=lambda x: x.get("index", 0))
            for r in rows:
                vec = [float(x) for x in r["embedding"]]
                if normalize_embeddings:
                    norm = sum(x * x for x in vec) ** 0.5
                    if norm > 0:
                        vec = [x / norm for x in vec]
                out.append(vec)
        if convert_to_numpy:
            try:
                import numpy as np

                return np.asarray(out, dtype="float32")
            except ImportError:
                pass
        return _VectorArray(out)


def _is_remote_embedding() -> bool:
    return os.getenv("EMBEDDING_PROVIDER", "local").strip().lower() == "api"


@functools.lru_cache(maxsize=4)
def get_embedding_model(model_name: str, device: str):
    """全局缓存 Embedding 客户端（默认本地 SentenceTransformer，可选远程 API 降内存）。"""
    if _is_remote_embedding():
        api_base = (
            os.getenv("EMBEDDING_API_BASE", "").strip()
            or "https://api.siliconflow.cn/v1"
        )
        api_key = (
            os.getenv("EMBEDDING_API_KEY", "").strip()
            or os.getenv("SILICONFLOW_API_KEY", "").strip()
            or os.getenv("OPENAI_API_KEY", "").strip()
        )
        if not api_key:
            raise RuntimeError(
                "EMBEDDING_PROVIDER=api 需要设置 EMBEDDING_API_KEY 或 SILICONFLOW_API_KEY"
            )
        remote_model = os.getenv("EMBEDDING_MODEL", "").strip() or model_name
        return _RemoteEmbeddingClient(remote_model, api_base, api_key)

    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device=device)


@functools.lru_cache(maxsize=4)
def get_llm_cached(backend: str, model: str, temperature: float):
    """全局缓存 LLM 实例

    Args:
        backend: LLM 后端（zhipu / anthropic / openai / ollama）
        model: 模型名称
        temperature: 温度参数

    Returns:
        LLM 实例
    """
    from src.config import get_llm

    return get_llm(temperature)


def clear_all_caches():
    """清除所有缓存（切换模型时调用）"""
    get_embedding_model.cache_clear()
    get_llm_cached.cache_clear()
