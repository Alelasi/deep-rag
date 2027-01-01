"""按用户隔离的问答历史（JSON 文件，一人一份）。

与 src/ui/history_manager.py 的分工：
- history_manager 是 Streamlit 单机版用的全局历史，保持原样不动；
- 本模块服务 HTTP 端，路径 data/history/<username>.json，username 已在
  web_auth 里用正则校验过，不存在路径穿越。

写入走临时文件 + 原子替换；读写失败只记 warning，不影响查询本身。
"""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List

log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
HISTORY_DIR = _ROOT / "data" / "history"
MAX_PER_USER = 500
_SYNCED_USERS: set[str] = set()
_USER_LOCKS: Dict[str, threading.Lock] = {}
_USER_LOCKS_GUARD = threading.Lock()


def _user_lock(user: str) -> threading.Lock:
    with _USER_LOCKS_GUARD:
        lock = _USER_LOCKS.get(user)
        if lock is None:
            lock = threading.Lock()
            _USER_LOCKS[user] = lock
        return lock


def _file(user: str) -> Path:
    return HISTORY_DIR / f"{user}.json"


def _read(user: str) -> List[Dict]:
    fp = _file(user)
    if fp.is_file():
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
        except Exception as e:
            log.warning("读取历史失败 user=%s: %s", user, e)
            return []
    if user not in _SYNCED_USERS:
        _SYNCED_USERS.add(user)
        try:
            from src.security.cloud_state import read_state

            remote = read_state(f"history:{user}")
            if remote and isinstance(remote.get("items"), list):
                items = list(remote["items"])[-MAX_PER_USER:]
                try:
                    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
                    tmp = fp.with_suffix(".tmp")
                    tmp.write_text(
                        json.dumps(items, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                    tmp.replace(fp)
                except OSError:
                    pass
                return items
        except Exception as e:
            log.debug("读取云端历史失败 user=%s: %s", user, e)
    return []


def _write(user: str, items: List[Dict]) -> None:
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    fp = _file(user)
    trimmed = items[-MAX_PER_USER:]
    tmp = fp.with_suffix(".tmp")
    tmp.write_text(json.dumps(trimmed, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(fp)
    try:
        os.chmod(fp, 0o600)
    except OSError:
        pass
    try:
        from src.security.cloud_state import write_state

        write_state(f"history:{user}", {"items": trimmed})
    except Exception as e:
        log.debug("写入云端历史失败 user=%s: %s", user, e)


def add(
    user: str,
    question: str,
    answer: str,
    mode: str = "",
    metrics: Dict | None = None,
    citations: List | None = None,
    agent_trace: List | None = None,
    timestamp: str = "",
) -> None:
    with _user_lock(user):
        items = _read(user)
        items.append(
            {
                "timestamp": timestamp or datetime.now().isoformat(),
                "question": question,
                "answer": answer,
                "mode": mode,
                "metrics": metrics or {},
                "citations": citations or [],
                "agent_trace": agent_trace or [],
            }
        )
        _write(user, items[-MAX_PER_USER:])


def load(user: str, limit: int = 100) -> List[Dict]:
    return list(reversed(_read(user)))[: max(1, int(limit))]


def search(user: str, keyword: str, limit: int = 100) -> List[Dict]:
    kw = (keyword or "").strip().lower()
    if not kw:
        return load(user, limit)
    hits = [
        it
        for it in reversed(_read(user))
        if kw in str(it.get("question", "")).lower()
        or kw in str(it.get("answer", "")).lower()
    ]
    return hits[: max(1, int(limit))]


def stats(user: str) -> Dict:
    items = _read(user)
    return {"total": len(items), "user": user}
