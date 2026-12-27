"""Qdrant 客户端工厂 — local 磁盘 / server / cloud 三模式

local：数据默认落在项目根 `qdrant_storage/` 或 `data/qdrant_data/`（可用 QDRANT_PATH 覆盖）
server：127.0.0.1:6333（Docker compose / 本地服务器）
cloud：Qdrant Cloud 托管服务

注意：local 模式同一时刻只能有一个进程打开 path（构建时勿同时起检索）。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

log = logging.getLogger(__name__)

# 项目根目录（.../deep-rag），由本文件位置推导，不写死盘符
_PROJECT_ROOT = Path(__file__).resolve().parents[2]

# local 模式默认数据目录：优先项目内 qdrant_storage，其次 data/qdrant_data
_DEFAULT_QDRANT_PATH = (
    _PROJECT_ROOT / "qdrant_storage"
    if (_PROJECT_ROOT / "qdrant_storage").exists()
    else _PROJECT_ROOT / "data" / "qdrant_data"
)

# 全局缓存，避免重复打开 local path
_client = None
_client_mode: Optional[str] = None


def get_qdrant_mode() -> str:
    """读取 QDRANT_MODE：server | local | cloud，默认 server（支持多客户端）。"""
    return os.getenv("QDRANT_MODE", "server").strip().lower()


def get_qdrant_path() -> Path:
    """本地模式数据目录。"""
    return Path(os.getenv("QDRANT_PATH") or _DEFAULT_QDRANT_PATH)


def get_qdrant_client(force_new: bool = False):
    """获取共享 QdrantClient。

    force_new=True 时关闭缓存并重建（切换 mode 后使用）。
    """
    global _client, _client_mode
    from qdrant_client import QdrantClient

    mode = get_qdrant_mode()
    if _client is not None and _client_mode == mode and not force_new:
        return _client

    if mode == "server":
        # 端口以 config 为准：那里先读 .env，工厂再用 os.getenv 兜底。
        # 只读 os.getenv 有个坑：调用方没先 import config 时 dotenv 还没加载，
        # 端口会悄悄退回 6333，而本机 Qdrant 跑在 6335，报出来是一句莫名其妙的连接被拒。
        from ..config import QDRANT_HOST as _CFG_HOST
        from ..config import QDRANT_PORT as _CFG_PORT

        host = os.getenv("QDRANT_HOST") or _CFG_HOST
        port = int(os.getenv("QDRANT_PORT") or _CFG_PORT)
        api_key = os.getenv("QDRANT_API_KEY")
        kwargs: dict[str, Any] = {"host": host, "port": port, "timeout": 30}
        if api_key:
            kwargs["api_key"] = api_key
            kwargs["https"] = True
        log.info("[Qdrant] server client %s:%s (api_key=%s)", host, port, bool(api_key))
        _client = QdrantClient(**kwargs)
    elif mode == "cloud":
        cloud_url = os.getenv("QDRANT_CLOUD_URL", "")
        cloud_key = os.getenv("QDRANT_CLOUD_KEY", "")
        if not cloud_url:
            raise ValueError("QDRANT_MODE=cloud 但未设置 QDRANT_CLOUD_URL")
        kwargs: dict[str, Any] = {"url": cloud_url, "timeout": 60}
        if cloud_key:
            kwargs["api_key"] = cloud_key
        log.info("[Qdrant] cloud client %s (api_key=%s)", cloud_url, bool(cloud_key))
        _client = QdrantClient(**kwargs)
    else:
        path = get_qdrant_path()
        path.mkdir(parents=True, exist_ok=True)
        log.info("[Qdrant] local path client %s", path)
        _client = QdrantClient(path=str(path))
    _client_mode = mode
    return _client
