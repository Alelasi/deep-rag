"""Web 账号与会话（零第三方依赖）。

设计取舍：
- 密码用 PBKDF2-HMAC-SHA256（20 万轮）+ 每用户随机盐，不存明文。
- 会话用 HMAC 签名的无状态 cookie，服务重启不掉登录；密钥落 data/.session_secret，
  可用 DEEP_RAG_SESSION_SECRET 覆盖。
- cookie 一律 HttpOnly + SameSite=Lax；HTTPS 下自动加 Secure。
- 用户库是 JSON 文件，写入走临时文件 + 原子替换，避免半截文件把所有人锁在门外。

边界：这是单实例演示级账号系统，不做邮箱验证、找回密码、多设备会话管理；
要上多副本需要把用户库与会话密钥换成外部存储。
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

_log = logging.getLogger(__name__)

_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = _ROOT / "data"
USERS_FILE = DATA_DIR / "users.json"
SECRET_FILE = DATA_DIR / ".session_secret"

COOKIE_NAME = "deeprag_session"
SESSION_TTL = 7 * 24 * 3600
PBKDF2_ITERS = 200_000

USERNAME_RE = re.compile(r"^[A-Za-z0-9_\-]{3,32}$")
RESERVED_USERNAMES = frozenset({"local", "api", "default", "system", "admin"})
_users_lock = threading.Lock()

_SYS_COLLECTION = "_deeprag_sys"
_SYS_SECRET_POINT_ID = 1
_SYS_USERS_POINT_ID = 2
_qdrant_users_synced = False
_qdrant_secret_synced = False
_cached_secret: Optional[Tuple[str, bytes]] = None


def _should_use_qdrant_auth_store() -> bool:
    """兼容旧单测钩子：委托给 cloud_state.should_use_cloud_state()。"""
    from src.security.cloud_state import should_use_cloud_state

    return should_use_cloud_state()


def _get_sys_qdrant():
    """兼容旧单测打桩点：获取或初始化 Qdrant 系统持久化集合。"""
    from src.security.cloud_state import _get_sys_qdrant as _cloud_qdrant

    return _cloud_qdrant()


def _qdrant_read_payload(point_id: int) -> Optional[dict]:
    from src.security import cloud_state

    key = "session_secret" if point_id == _SYS_SECRET_POINT_ID else "users"
    # 若测试桩直接替换了 web_auth._get_sys_qdrant，同步透传到 cloud_state
    orig = cloud_state._get_sys_qdrant
    cloud_state._get_sys_qdrant = _get_sys_qdrant
    try:
        return cloud_state.read_state(key)
    finally:
        cloud_state._get_sys_qdrant = orig


def _qdrant_write_payload(point_id: int, payload: dict) -> None:
    from src.security import cloud_state

    key = "session_secret" if point_id == _SYS_SECRET_POINT_ID else "users"
    orig = cloud_state._get_sys_qdrant
    cloud_state._get_sys_qdrant = _get_sys_qdrant
    try:
        cloud_state.write_state(key, payload)
    finally:
        cloud_state._get_sys_qdrant = orig


def is_web_auth_enabled() -> bool:
    """DEEP_RAG_WEB_AUTH=off 时退回单用户本地模式（测试与内网演示用）。"""
    return os.getenv("DEEP_RAG_WEB_AUTH", "on").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }


def _ensure_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def _secret() -> bytes:
    global _cached_secret, _qdrant_secret_synced
    env = os.getenv("DEEP_RAG_SESSION_SECRET", "").strip()
    if env:
        return env.encode("utf-8")
    secret_key_id = str(SECRET_FILE)
    if SECRET_FILE.is_file():
        raw = SECRET_FILE.read_bytes()
        if raw:
            _cached_secret = (secret_key_id, raw)
            if not _qdrant_secret_synced and _should_use_qdrant_auth_store():
                _qdrant_secret_synced = True
                if not _qdrant_read_payload(_SYS_SECRET_POINT_ID):
                    _qdrant_write_payload(
                        _SYS_SECRET_POINT_ID,
                        {
                            "secret_b64": base64.urlsafe_b64encode(raw).decode("ascii"),
                            "updated_at": int(time.time()),
                        },
                    )
            return raw
    if _cached_secret and _cached_secret[0] == secret_key_id:
        return _cached_secret[1]

    # 容器重启后本地临时盘清空时，优先从 Qdrant 系统点恢复上次的 32 字节密钥，确保 7 天登录 cookie 仍有效
    remote = _qdrant_read_payload(_SYS_SECRET_POINT_ID)
    if remote and isinstance(remote.get("secret_b64"), str):
        try:
            restored = base64.urlsafe_b64decode(remote["secret_b64"].encode("ascii"))
            if restored:
                try:
                    _ensure_dir()
                    SECRET_FILE.write_bytes(restored)
                except OSError:
                    pass
                _cached_secret = (secret_key_id, restored)
                _qdrant_secret_synced = True
                return restored
        except Exception as exc:
            _log.warning("[WebAuth] 恢复 Qdrant 会话密钥失败: %s", exc)

    key = secrets.token_bytes(32)
    try:
        _ensure_dir()
        SECRET_FILE.write_bytes(key)
        os.chmod(SECRET_FILE, 0o600)
    except OSError:
        pass
    _cached_secret = (secret_key_id, key)
    _qdrant_secret_synced = True
    _qdrant_write_payload(
        _SYS_SECRET_POINT_ID,
        {
            "secret_b64": base64.urlsafe_b64encode(key).decode("ascii"),
            "updated_at": int(time.time()),
        },
    )
    return key


def _load_users() -> Dict[str, dict]:
    global _qdrant_users_synced
    if USERS_FILE.is_file():
        try:
            data = json.loads(USERS_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict) and data:
                return data
        except Exception:
            return {}
    if not _qdrant_users_synced:
        _qdrant_users_synced = True
        remote = _qdrant_read_payload(_SYS_USERS_POINT_ID)
        if remote and isinstance(remote.get("users"), dict) and remote["users"]:
            users = dict(remote["users"])
            try:
                _ensure_dir()
                tmp = USERS_FILE.with_suffix(".tmp")
                tmp.write_text(
                    json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                tmp.replace(USERS_FILE)
            except OSError:
                pass
            return users
    return {}


def _save_users(users: Dict[str, dict]) -> None:
    _ensure_dir()
    tmp = USERS_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(users, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(USERS_FILE)
    _qdrant_write_payload(
        _SYS_USERS_POINT_ID,
        {"users": users, "updated_at": int(time.time())},
    )


def hash_password(password: str, salt: Optional[bytes] = None) -> str:
    salt = salt or secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, PBKDF2_ITERS)
    return "pbkdf2${}${}${}".format(
        PBKDF2_ITERS,
        base64.urlsafe_b64encode(salt).decode().rstrip("="),
        base64.urlsafe_b64encode(digest).decode().rstrip("="),
    )


def verify_password(password: str, stored: str) -> bool:
    try:
        algo, iters, salt_b64, hash_b64 = stored.split("$", 3)
        if algo != "pbkdf2":
            return False
        salt = base64.urlsafe_b64decode(salt_b64 + "=" * (-len(salt_b64) % 4))
        expect = base64.urlsafe_b64decode(hash_b64 + "=" * (-len(hash_b64) % 4))
        got = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, int(iters))
        return hmac.compare_digest(got, expect)
    except Exception:
        return False


def validate_credentials(username: str, password: str) -> Optional[str]:
    uname = username or ""
    if not USERNAME_RE.match(uname):
        return "用户名需 3–32 位，只能是字母、数字、下划线或短横线"
    if uname.lower() in RESERVED_USERNAMES:
        return "该用户名为系统保留字，请更换"
    if not (8 <= len(password or "") <= 128):
        return "密码长度需 8–128 位"
    return None


def create_user(username: str, password: str) -> Tuple[bool, str]:
    err = validate_credentials(username, password)
    if err:
        return False, err
    with _users_lock:
        users = _load_users()
        if username in users:
            return False, "用户名已存在"
        users[username] = {
            "password": hash_password(password),
            "created_at": int(time.time()),
        }
        try:
            _save_users(users)
        except OSError as e:
            return False, f"用户库不可写：{type(e).__name__}"
    return True, ""


def authenticate(username: str, password: str) -> bool:
    user = _load_users().get(username or "")
    if not user:
        # 即使账号不存在也跑一次哈希，避免响应时间差暴露用户是否存在
        hash_password(password or "", b"0" * 16)
        return False
    return verify_password(password or "", user.get("password", ""))


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def issue_token(username: str) -> str:
    payload = _b64(
        json.dumps({"u": username, "exp": int(time.time()) + SESSION_TTL}).encode()
    )
    sig = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def verify_token(token: Optional[str]) -> Optional[str]:
    if not token or "." not in token:
        return None
    payload, sig = token.rsplit(".", 1)
    expect = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expect):
        return None
    try:
        data = json.loads(_unb64(payload))
    except Exception:
        return None
    if int(data.get("exp", 0)) < int(time.time()):
        return None
    user = data.get("u")
    if not isinstance(user, str) or not USERNAME_RE.match(user):
        return None
    return user
