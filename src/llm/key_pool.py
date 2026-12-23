"""单变量 LLM Key 池解析、前缀自动识别与冷却健康状态（v2.9.x）。

用途：
  用户可将多家 OpenAI 兼容平台的正规 API Key 合并填入单个环境变量
  `LLM_KEY_POOL`（支持多行/逗号分隔，或 JSON 数组），免去逐条添加环境变量。

支持条目格式：
  1. 纯 Key（自动识别常见前缀）：
     - `sk-or-v1-...` / `sk-or-...` → openrouter
     - `gsk_...` → groq
     - `csk-...` → cerebras
     - `ms-...` → modelscope
     - `AIza...` → gemini
     - `sk-ant-...` → anthropic
     - 49 位且含单个 `.`（`<id>.<secret>`）→ zhipu
  2. 显式键值/管道格式（适配任意 OpenAI 兼容网关，如 AMD Token Factory / Cloudflare）：
     - `provider|base_url|api_key|model`（后项可省略，model 留空取默认）
     - `provider:api_key`（如 `siliconcloud:sk-xxx`、`zhipu:xxx.yyy`）
  3. JSON 数组：`[{"provider":"amd","base_url":"...","key":"...","model":"..."}]`

安全边界：
  - `pool_status()` / 日志 / 异常信息**只返回脱敏尾号**（最多 4 位），绝不输出明文 Key。
  - 冷却状态按条目索引记录：429/1305/1302 短期冷却，401/402/403 长期隔离。
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

# 内置 OpenAI 兼容平台默认端点与推荐默认模型
PROVIDER_DEFAULTS: Dict[str, Tuple[str, str]] = {
    "zhipu": ("https://open.bigmodel.cn/api/paas/v4", "glm-4.5-flash"),
    "z_ai": ("https://api.z.ai/api/paas/v4", "glm-4.7-flash"),
    "openrouter": (
        "https://openrouter.ai/api/v1",
        "nvidia/nemotron-3.5-lightning:free",
    ),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b"),
    "cerebras": ("https://api.cerebras.ai/v1", "gpt-oss-120b"),
    "siliconcloud": ("https://api.siliconflow.cn/v1", "THUDM/GLM-Z1-9B-0414"),
    "modelscope": (
        "https://api-inference.modelscope.cn/v1",
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
    ),
    "amd": ("https://developer.amd.com.cn/radeon/api/v1", "Qwen4-35B-A3B"),
    "gemini": (
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "gemma-4-31b-it",
    ),
    "requesty": (
        "https://router.requesty.ai/v1",
        "nvidia/nemotron-3.5-lightning-30b-a3b",
    ),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
}

_ZHIPU_RE = re.compile(r"^[A-Za-z0-9]{16,40}\.[A-Za-z0-9]{8,32}$")
_PROVIDER_ALIAS = {
    "sf": "siliconcloud",
    "siliconflow": "siliconcloud",
    "or": "openrouter",
    "glm": "zhipu",
    "zai": "z_ai",
    "ms": "modelscope",
    "google": "gemini",
    "cf": "cloudflare",
}


@dataclass(frozen=True)
class KeyPoolEntry:
    """单条 Key 池配置（不可变数据对象）。"""

    provider: str
    base_url: str
    api_key: str
    model: str
    slot_id: str

    @property
    def masked_key(self) -> str:
        """脱敏显示，仅保留末尾 4 位。"""
        k = self.api_key or ""
        if len(k) <= 6:
            return "***"
        return f"···{k[-4:]}"


def _norm_provider(name: str) -> str:
    p = (name or "").strip().lower()
    return _PROVIDER_ALIAS.get(p, p)


def detect_provider_from_key(raw_key: str) -> Optional[str]:
    """根据常见厂商 Key 前缀/结构自动推断 provider；未知则返回 None。"""
    k = (raw_key or "").strip()
    if not k:
        return None
    if k.startswith(("sk-or-v1-", "sk-or-")):
        return "openrouter"
    if k.startswith("gsk_"):
        return "groq"
    if k.startswith("csk-"):
        return "cerebras"
    if k.startswith("ms-"):
        return "modelscope"
    if k.startswith("AIza"):
        return "gemini"
    if k.startswith("sk-ant-"):
        return "anthropic"
    if _ZHIPU_RE.match(k):
        return "zhipu"
    return None


def _make_entry(
    provider: str,
    api_key: str,
    base_url: str = "",
    model: str = "",
    index: int = 0,
) -> Optional[KeyPoolEntry]:
    prov = _norm_provider(provider)
    key = (api_key or "").strip()
    if not prov or not key:
        return None
    def_url, def_model = PROVIDER_DEFAULTS.get(prov, ("", ""))
    final_url = (base_url or def_url).strip()
    final_model = (model or def_model).strip()
    if not final_url:
        return None
    tail = key[-4:] if len(key) >= 4 else "x"
    return KeyPoolEntry(
        provider=prov,
        base_url=final_url,
        api_key=key,
        model=final_model,
        slot_id=f"{prov}:{tail}#{index}",
    )


def parse_key_pool(raw: str) -> List[KeyPoolEntry]:
    """解析 LLM_KEY_POOL 文本为有序 KeyPoolEntry 列表（自动去重）。"""
    text = (raw or "").strip()
    if not text:
        return []

    entries: List[KeyPoolEntry] = []
    seen: set = set()

    def _add(entry: Optional[KeyPoolEntry]) -> None:
        if entry is None:
            return
        dedup_key = (entry.provider, entry.base_url, entry.api_key, entry.model)
        if dedup_key in seen:
            return
        seen.add(dedup_key)
        entries.append(entry)

    # 1) JSON 数组写法
    if text.startswith("["):
        try:
            arr = json.loads(text)
            if isinstance(arr, list):
                for idx, item in enumerate(arr):
                    if isinstance(item, str):
                        prov = detect_provider_from_key(item)
                        if prov:
                            _add(_make_entry(prov, item, index=idx))
                    elif isinstance(item, dict):
                        prov = str(item.get("provider") or item.get("backend") or "")
                        key = str(item.get("key") or item.get("api_key") or "").strip()
                        if not prov and key:
                            prov = detect_provider_from_key(key) or ""
                        _add(
                            _make_entry(
                                prov,
                                key,
                                base_url=str(item.get("base_url") or ""),
                                model=str(item.get("model") or ""),
                                index=idx,
                            )
                        )
                return entries
        except (json.JSONDecodeError, TypeError, ValueError):
            # JSON 解析失败则回落到行/逗号分隔解析
            pass

    # 2) 多行 / 分号 / 逗号分隔
    tokens = [
        t.strip().strip('"').strip("'")
        for t in re.split(r"[\r\n;,]+", text)
        if t.strip() and not t.strip().startswith("#")
    ]
    for idx, tok in enumerate(tokens):
        if "|" in tok:
            parts = [p.strip() for p in tok.split("|")]
            if len(parts) == 2:
                _add(_make_entry(parts[0], parts[1], index=idx))
            elif len(parts) == 3:
                _add(_make_entry(parts[0], parts[2], base_url=parts[1], index=idx))
            elif len(parts) >= 4:
                _add(
                    _make_entry(
                        parts[0],
                        parts[2],
                        base_url=parts[1],
                        model=parts[3],
                        index=idx,
                    )
                )
            continue
        if ":" in tok and not tok.startswith(("http://", "https://")):
            left, right = tok.split(":", 1)
            norm_left = _norm_provider(left)
            if norm_left in PROVIDER_DEFAULTS:
                _add(_make_entry(norm_left, right, index=idx))
                continue
        prov = detect_provider_from_key(tok)
        if prov:
            _add(_make_entry(prov, tok, index=idx))

    return entries


# ── 运行时冷却表（按 slot_id 隔离，避免单一 Key 429/402 拖慢每次请求）──────
_health_lock = threading.Lock()
_slot_state: Dict[str, Dict[str, object]] = {}


def mark_slot_result(slot_id: str, ok: bool, reason: str = "") -> None:
    """记录某个 Key 槽位调用结果；失败时按错误类型设置冷却时长。"""
    if not slot_id:
        return
    now = time.time()
    low = (reason or "").lower()
    with _health_lock:
        if ok:
            _slot_state[slot_id] = {
                "status": "ok",
                "cooldown_until": 0.0,
                "reason": "",
                "updated_at": now,
            }
            return
        if any(
            m in low
            for m in (
                "401",
                "402",
                "invalid_api_key",
                "expired_api_key",
                "insufficient",
                "余额不足",
                "欠费",
            )
        ):
            cd = 3600.0
            status = "isolated"
        elif any(
            m in low
            for m in ("429", "1302", "1305", "rate_limit", "rate limit", "访问量过大")
        ):
            cd = 45.0
            status = "cooldown"
        else:
            cd = 30.0
            status = "cooldown"
        _slot_state[slot_id] = {
            "status": status,
            "cooldown_until": now + cd,
            "reason": (reason or "")[:80],
            "updated_at": now,
        }


def is_slot_available(slot_id: str) -> bool:
    """判断槽位当前是否不在冷却期。"""
    if not slot_id:
        return True
    now = time.time()
    with _health_lock:
        st = _slot_state.get(slot_id)
        if not st:
            return True
        raw_until = st.get("cooldown_until", 0.0)
        until = float(raw_until) if isinstance(raw_until, (int, float, str)) else 0.0
        return until <= now


def reset_pool_health() -> None:
    """清空冷却状态（单测或配置刷新用）。"""
    with _health_lock:
        _slot_state.clear()


def get_env_key_pool(provider_filter: Optional[str] = None) -> List[KeyPoolEntry]:
    """读取环境变量 LLM_KEY_POOL；可选按 provider 过滤。"""
    entries = parse_key_pool(os.getenv("LLM_KEY_POOL", ""))
    if provider_filter:
        pf = _norm_provider(provider_filter)
        entries = [e for e in entries if e.provider == pf]
    return entries


def get_pool_status() -> List[Dict[str, object]]:
    """返回脱敏后的 Key 池健康摘要，绝不含明文 Key。"""
    now = time.time()
    entries = get_env_key_pool()
    rows: List[Dict[str, object]] = []
    with _health_lock:
        for e in entries:
            st = _slot_state.get(e.slot_id) or {}
            raw_until = st.get("cooldown_until", 0.0)
            until = (
                float(raw_until) if isinstance(raw_until, (int, float, str)) else 0.0
            )
            status = str(st.get("status") or "ready")
            if until > 0 and until <= now:
                status = "ready"
            rows.append(
                {
                    "slot_id": e.slot_id,
                    "provider": e.provider,
                    "model": e.model,
                    "masked_key": e.masked_key,
                    "status": status,
                    "cooldown_s": max(0, int(until - now)) if until > now else 0,
                    "reason": str(st.get("reason") or "") if until > now else "",
                }
            )
    return rows
