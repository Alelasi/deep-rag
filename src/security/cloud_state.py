"""云端轻量状态持久化（零新增依赖：Upstash Redis REST 优先，自动回退 Qdrant Cloud）。

为什么需要这层：
- Render Free Web Service 使用临时文件系统，重启/休眠唤醒会清空本地 ``data/``；
- 本地与 Docker Compose 挂载盘不走远端镜像（本地直读 ``data/`` 即可）；
- 在 Render 上按「Upstash Redis REST（若配置了 ``UPSTASH_REDIS_REST_URL`` + ``TOKEN``）→
  Qdrant Cloud 内部集合 ``_deeprag_sys``（若 ``QDRANT_MODE=cloud``）」两级自动托管，
  保证会话密钥、用户库（``users.json``）与按用户隔离的问答历史跨重启不丢。
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.request
from typing import Optional
from urllib.parse import urlparse

_log = logging.getLogger(__name__)

SYS_COLLECTION = "_deeprag_sys"


def _has_upstash() -> bool:
    return bool(
        os.getenv("UPSTASH_REDIS_REST_URL", "").strip()
        and os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
    )


def should_use_cloud_state() -> bool:
    """是否启用远端状态镜像（单测下仅显式开关才启用，避免碰网）。"""
    if os.getenv("PYTEST_CURRENT_TEST"):
        return (
            os.getenv("DEEP_RAG_AUTH_PERSIST_QDRANT", "").strip() == "1"
            or os.getenv("DEEP_RAG_CLOUD_STATE", "").strip() == "1"
        )
    flag = os.getenv("DEEP_RAG_CLOUD_STATE", "").strip().lower()
    if flag in {"0", "false", "no", "off"}:
        return False
    if flag in {"1", "true", "yes", "on"}:
        return True
    if _has_upstash():
        return True
    return os.getenv("QDRANT_MODE", "").strip().lower() == "cloud" and bool(
        os.getenv("QDRANT_CLOUD_URL", "").strip()
    )


def _upstash_get(key: str) -> Optional[dict]:
    base = os.getenv("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
    token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
    if not base or not token:
        return None
    if urlparse(base).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported Upstash URL scheme: {base}")
    body = json.dumps(["GET", f"deeprag:{key}"]).encode("utf-8")
    req = urllib.request.Request(
        base,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "deep-rag-cloud-state/1.0",
        },
        method="POST",
    )
    # 上方已校验 URL scheme 仅允许 http/https
    with urllib.request.urlopen(req, timeout=8) as resp:  # nosec B310
        raw = json.loads(resp.read().decode("utf-8"))
    val = raw.get("result") if isinstance(raw, dict) else None
    if not val:
        return None
    parsed = json.loads(val) if isinstance(val, str) else val
    return parsed if isinstance(parsed, dict) else None


def _upstash_set(key: str, payload: dict) -> bool:
    base = os.getenv("UPSTASH_REDIS_REST_URL", "").strip().rstrip("/")
    token = os.getenv("UPSTASH_REDIS_REST_TOKEN", "").strip()
    if not base or not token:
        return False
    if urlparse(base).scheme not in ("http", "https"):
        raise ValueError(f"Unsupported Upstash URL scheme: {base}")
    body = json.dumps(
        ["SET", f"deeprag:{key}", json.dumps(payload, ensure_ascii=False)]
    ).encode("utf-8")
    req = urllib.request.Request(
        base,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
            "User-Agent": "deep-rag-cloud-state/1.0",
        },
        method="POST",
    )
    # 上方已校验 URL scheme 仅允许 http/https
    with urllib.request.urlopen(req, timeout=8) as resp:  # nosec B310
        return 200 <= resp.status < 300


def _point_id(key: str) -> int:
    """把状态键稳定映射到 Qdrant 正整数 point id（兼容 1/2 历史固定槽位）。"""
    if key == "session_secret":
        return 1
    if key == "users":
        return 2
    return int(
        hashlib.md5(key.encode("utf-8"), usedforsecurity=False).hexdigest()[:14], 16
    )


def _get_sys_qdrant():
    from qdrant_client.models import Distance, VectorParams

    from src.retrieval.qdrant_client_factory import get_qdrant_client

    client = get_qdrant_client()
    names = [c.name for c in client.get_collections().collections]
    if SYS_COLLECTION not in names:
        client.create_collection(
            collection_name=SYS_COLLECTION,
            vectors_config=VectorParams(size=4, distance=Distance.COSINE),
        )
    return client


def read_state(key: str) -> Optional[dict]:
    """读取远端状态：优先 Upstash REST，其次 Qdrant Cloud `_deeprag_sys`。"""
    if not should_use_cloud_state():
        return None
    if _has_upstash():
        try:
            hit = _upstash_get(key)
            if hit is not None:
                return hit
        except Exception as exc:
            _log.warning(
                "[CloudState] Upstash 读取 %s 失败（回退 Qdrant）: %s", key, exc
            )

    if (
        os.getenv("QDRANT_MODE", "").strip().lower() == "cloud"
        or os.getenv("DEEP_RAG_AUTH_PERSIST_QDRANT", "").strip() == "1"
        or os.getenv("DEEP_RAG_CLOUD_STATE", "").strip() == "1"
    ):
        try:
            client = _get_sys_qdrant()
            pts = client.retrieve(
                collection_name=SYS_COLLECTION,
                ids=[_point_id(key)],
                with_payload=True,
                with_vectors=False,
            )
            if pts and getattr(pts[0], "payload", None):
                return dict(pts[0].payload)
        except Exception as exc:
            _log.warning("[CloudState] Qdrant 读取 %s 失败（仅用本地）: %s", key, exc)
    return None


def write_state(key: str, payload: dict) -> None:
    """异步安全写入远端状态：配置了 Upstash 优先写 Upstash，同时或兜底写 Qdrant。"""
    if not should_use_cloud_state():
        return
    if _has_upstash():
        try:
            if _upstash_set(key, payload):
                return
        except Exception as exc:
            _log.warning(
                "[CloudState] Upstash 写入 %s 失败（回退 Qdrant）: %s", key, exc
            )

    if (
        os.getenv("QDRANT_MODE", "").strip().lower() == "cloud"
        or os.getenv("DEEP_RAG_AUTH_PERSIST_QDRANT", "").strip() == "1"
        or os.getenv("DEEP_RAG_CLOUD_STATE", "").strip() == "1"
    ):
        try:
            from qdrant_client.models import PointStruct

            client = _get_sys_qdrant()
            client.upsert(
                collection_name=SYS_COLLECTION,
                points=[
                    PointStruct(
                        id=_point_id(key),
                        vector=[1.0, 0.0, 0.0, 0.0],
                        payload=payload,
                    )
                ],
            )
        except Exception as exc:
            _log.warning("[CloudState] Qdrant 写入 %s 失败（仅落本地）: %s", key, exc)
