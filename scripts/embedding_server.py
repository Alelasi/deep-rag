"""轻量嵌入服务（供 1GB 内存服务器远程调用，零 torch 依赖在服务器侧）。

启动：
  uvicorn scripts.embedding_server:app --host 0.0.0.0 --port 8011
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="DeepRAG Embedding Service")
_model = None
_lock = threading.Lock()


class EmbedRequest(BaseModel):
    texts: list[str]


def _get_model():
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                from src.config import DEVICE, EMBEDDING_MODEL
                from src.ui.model_cache import get_embedding_model

                _model = get_embedding_model(EMBEDDING_MODEL, DEVICE)
    return _model


@app.get("/health")
def health():
    return {"status": "healthy", "loaded": _model is not None}


@app.post("/embed")
def embed(req: EmbedRequest):
    m = _get_model()
    vecs = m.encode(req.texts, convert_to_numpy=True, normalize_embeddings=True)
    return {"embeddings": vecs.tolist()}
