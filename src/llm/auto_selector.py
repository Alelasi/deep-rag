"""零成本自动选模路由器（auto_smart，v2.9.x）。

策略：
  1. 零额外 LLM 调用：直接复用 `analyze_query_offline()` 的 `question_type`
     与请求速度档 `profile`（fast / balanced / precise）做分档。
  2. 双档候选（「简单完全免费 / 复杂大模型」分层，2026-12-26 实测更新）：
     - fast 档（简单事实 / fast 请求）：默认首选 OpenRouter `nvidia/nemotron-3.5-lightning:free`
       （cost=0、实测 6.7s 出正文）；其后是 SEA-LION 120B（实测 2.8s）、本地 CB 18096 `hy4.1-flash`。
     - strong 档（reasoning / comparison / open_ended / precise）：优先完全免费的 SEA-LION 397B
       （实测 5.2s），再退到本地 `hy4.1-flash-paid` (15.1s) 与 glm-4.5/4.7-flash。
     - 32B 及以上免费候选全部纳入，真·零成本档在同 tier 内优先于付费/有条件免费档。
  3. 实时健康排序：记录每个槽位近 5 次 TTFT 滑动均值；冷却/隔离槽位自动沉底，
     某模型变慢时自动排到后面。
  4. 全部候选封装进 RuntimeFailoverLLM，单次失败（429/1305/超时）仍无缝切换。
"""

from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Dict, List, Optional, Tuple

from .key_pool import get_env_key_pool, is_slot_available

_ZHIPU_URL = "https://open.bigmodel.cn/api/paas/v4"
_OR_URL = "https://openrouter.ai/api/v1"
_OR_FAST_MODEL = "nvidia/nemotron-3.5-lightning:free"
_SEA_LION_URL = "https://api.sea-lion.ai/v1"
_SEA_LION_FAST_MODEL = "aisingapore/Nemotron-SEA-LION-v4.8-120B-A12B"
_SEA_LION_STRONG_MODEL = "aisingapore/Qwen-SEA-LION-v5-397B-A17B-Plus-NVFP4"
_LOCAL_HY4_URL = "http://127.0.0.1:18096/v1/chat/completions"
_LOCAL_HY4_TOKEN = Path.home() / ".config" / "hy4_adapter.token"
_LOCAL_FAST_MODEL = "hy4.1-flash"
_LOCAL_STRONG_MODEL = "hy4.1-flash-paid"

_FAST_HINT_KEYS = (
    "250414",
    "glm-4-flash",
    "lightning",
    "flash-lite",
    "32b",
    "3b",
    "4b",
    "8b",
)
_STRONG_HINT_KEYS = (
    "glm-4.5",
    "glm-4.7",
    "glm-5",
    "qwen4",
    "qwen3.5",
    "qwen3.8",
    "deepseek-v4",
    "flash-paid",
    "35b",
    "70b",
    "120b",
    "397b",
    "550b",
)

# 无实测样本前的经验首字先验（秒），仅用于冷启动排序
_PRIOR_TTFT: Dict[str, float] = {
    "glm-4-flash-250414": 0.6,
    "glm-4-flash": 1.0,
    "nvidia/nemotron-3.5-lightning:free": 0.8,  # 用户指定 fast 档默认首选
    _SEA_LION_FAST_MODEL: 2.8,  # 2026-12-26 实测
    _SEA_LION_STRONG_MODEL: 5.2,  # 2026-12-26 实测
    "glm-4.5-flash": 2.0,
    "glm-4.7-flash": 3.5,
    "hy4.1-flash": 15.0,
    "hy4.1-flash-paid": 15.0,
}


@dataclass(frozen=True)
class ModelCandidate:
    """单个候选模型槽位。"""

    slot_id: str
    provider: str
    model: str
    base_url: str
    api_key: str
    tier: str  # "fast" | "strong"
    label: str
    free: bool = False  # 真·零成本（本地免费档 / OpenRouter :free），fast 档优先


_stats_lock = threading.Lock()
_ttft_hist: Dict[str, Deque[float]] = {}
_last_choice: Dict[str, object] = {}


def clear_last_choice() -> None:
    """切换运行时后端/模型时清空最近一次出字槽位记录，防止跨厂商标签残留。"""
    with _stats_lock:
        _last_choice.clear()


def set_last_used_model(
    slot_or_model: str, question_type: str = "", profile: str = ""
) -> None:
    """记录最近一次实际产出首字的模型槽位（用于 UI 与 /settings/llm 如实回显）。"""
    raw = (slot_or_model or "").strip()
    if not raw:
        return
    slot_key = raw.split("|", 1)[0]
    provider = slot_key.split(":", 1)[0] if ":" in slot_key else ""
    model = raw.split("|", 1)[1] if "|" in raw else slot_key.split(":", 1)[-1]
    with _stats_lock:
        prev_slot = str(_last_choice.get("slot") or "")
        # 仅当无显式厂商前缀且槽位未变化时才沿用旧 provider，避免裸模型名继承上一个厂商
        resolved_provider = provider or (
            _last_choice.get("provider", "") if prev_slot == slot_key else ""
        )
        _last_choice.update(
            {
                "slot": slot_key,
                "provider": resolved_provider,
                "model": model or _last_choice.get("model", ""),
                "tier": (
                    _classify_tier(model) if model else _last_choice.get("tier", "fast")
                ),
                "question_type": question_type
                or _last_choice.get("question_type", "default"),
                "profile": profile or _last_choice.get("profile", "balanced"),
                "updated_at": time.time(),
            }
        )


def _classify_tier(model_id: str) -> str:
    low = (model_id or "").lower()
    if any(k in low for k in _STRONG_HINT_KEYS):
        return "strong"
    if any(k in low for k in _FAST_HINT_KEYS):
        return "fast"
    return "fast"


def record_latency(slot_or_model: str, ttft_s: float, total_s: float = 0.0) -> None:
    """记录槽位实测首字耗时（保留最近 5 次用于动态排序）。"""
    key = (slot_or_model or "").split("|", 1)[0].strip()
    if not key or ttft_s <= 0:
        return
    with _stats_lock:
        dq = _ttft_hist.get(key)
        if dq is None:
            dq = deque(maxlen=5)
            _ttft_hist[key] = dq
        dq.append(float(ttft_s))


def get_avg_ttft(slot_key: str, model_id: str = "") -> Optional[float]:
    """返回最近 5 次平均 TTFT；无样本则返回 None。"""
    with _stats_lock:
        dq = _ttft_hist.get(slot_key)
        if dq:
            return sum(dq) / len(dq)
        if model_id:
            dq2 = _ttft_hist.get(model_id)
            if dq2:
                return sum(dq2) / len(dq2)
    return None


def get_latency_snapshot() -> Dict[str, float]:
    """返回脱敏后的各槽位平均 TTFT 快照。"""
    with _stats_lock:
        return {k: round(sum(v) / len(v), 2) for k, v in _ttft_hist.items() if v}


def get_last_choice() -> Dict[str, object]:
    """返回最近一次 auto_smart 路由决策，便于界面与日志展示。"""
    with _stats_lock:
        return dict(_last_choice)


def reset_auto_selector_stats() -> None:
    """清空滑动延迟统计（单测用）。"""
    with _stats_lock:
        _ttft_hist.clear()
        _last_choice.clear()


def collect_candidates() -> List[ModelCandidate]:
    """从现有单变量 Key 与 LLM_KEY_POOL 收集全部可用候选（自动去重）。"""
    out: List[ModelCandidate] = []
    seen: set = set()

    def _add(c: ModelCandidate) -> None:
        dedup = (c.provider, c.base_url, c.model, c.api_key)
        if dedup in seen or not c.api_key or not c.base_url:
            return
        seen.add(dedup)
        out.append(c)

    # 1) 单环境变量：智谱四款全保留
    zkey = os.getenv("ZHIPU_API_KEY", "").strip()
    if zkey:
        for mid, tier in (
            ("glm-4-flash-250414", "fast"),
            ("glm-4-flash", "fast"),
            ("glm-4.5-flash", "strong"),
            ("glm-4.7-flash", "strong"),
        ):
            _add(
                ModelCandidate(
                    slot_id=f"zhipu:{mid}",
                    provider="zhipu",
                    model=mid,
                    base_url=_ZHIPU_URL,
                    api_key=zkey,
                    tier=tier,
                    label=f"zhipu:{mid}|{mid}",
                )
            )

    # 2) 本地 CB 18096：完全免费档（简单任务）+ 付费档（复杂分析）
    #    token 只从本机文件读取，不写日志、不回显
    if _LOCAL_HY4_TOKEN.is_file():
        ltok = _LOCAL_HY4_TOKEN.read_text(encoding="utf-8").strip()
        if ltok:
            for mid, tier, free in (
                (_LOCAL_FAST_MODEL, "fast", True),
                (_LOCAL_STRONG_MODEL, "strong", False),
            ):
                _add(
                    ModelCandidate(
                        slot_id=f"local_cb:{mid}",
                        provider="local_cb",
                        model=mid,
                        base_url=_LOCAL_HY4_URL,
                        api_key=ltok,
                        tier=tier,
                        label=f"local_cb:{mid}|{mid}",
                        free=free,
                    )
                )

    # 3) 单环境变量：OpenRouter 免费快模型
    orkey = os.getenv("OPENROUTER_API_KEY", "").strip()
    if orkey:
        _add(
            ModelCandidate(
                slot_id=f"openrouter:{_OR_FAST_MODEL}",
                provider="openrouter",
                model=_OR_FAST_MODEL,
                base_url=_OR_URL,
                api_key=orkey,
                tier="fast",
                label=f"openrouter:{_OR_FAST_MODEL}|{_OR_FAST_MODEL}",
                free=True,
            )
        )

    # 4) SEA-LION 32B 政府免费档（10 req/min，key 会过期需重生；配了 SEA_LION_API_KEY 才启用）
    slkey = os.getenv("SEA_LION_API_KEY", "").strip()
    if slkey:
        for mid, tier in (
            (_SEA_LION_FAST_MODEL, "fast"),
            (_SEA_LION_STRONG_MODEL, "strong"),
        ):
            _add(
                ModelCandidate(
                    slot_id=f"sea_lion:{mid}",
                    provider="sea_lion",
                    model=mid,
                    base_url=_SEA_LION_URL,
                    api_key=slkey,
                    tier=tier,
                    label=f"sea_lion:{mid}|{mid}",
                    free=True,
                )
            )

    # 5) LLM_KEY_POOL 里的全部槽位
    for e in get_env_key_pool():
        tier = _classify_tier(e.model)
        _add(
            ModelCandidate(
                slot_id=e.slot_id,
                provider=e.provider,
                model=e.model,
                base_url=e.base_url,
                api_key=e.api_key,
                tier=tier,
                label=f"{e.slot_id}|{e.model}",
            )
        )

    return out


def wants_strong_model(question_type: str = "", profile: str = "") -> bool:
    """按题型与速度档判断目标层级：fast 强制快档，precise 强制强档，其余按题型分流。"""
    prof = (profile or "").strip().lower()
    qt = (question_type or "").strip().lower()
    if prof == "fast":
        return False
    if prof == "precise":
        return True
    return qt in ("comparison", "reasoning", "open_ended")


def rank_candidates(
    question_type: str = "",
    profile: str = "",
    candidates: Optional[List[ModelCandidate]] = None,
    record_choice: bool = True,
) -> List[ModelCandidate]:
    """按「健康可用 → 档位匹配 → 实测/先验 TTFT → 初始顺序」排序候选。"""
    pool = candidates if candidates is not None else collect_candidates()
    if not pool:
        return []
    want_tier = "strong" if wants_strong_model(question_type, profile) else "fast"

    # 若有健康槽位则优先排除冷却/隔离项；全在冷却时仍保底返回全部以免断流
    def _sort_key(item: Tuple[int, ModelCandidate]) -> Tuple[int, int, int, float, int]:
        idx, c = item
        unavail = 0 if is_slot_available(c.slot_id) else 1
        tier_miss = 0 if c.tier == want_tier else 1
        # 真·零成本优先（fast: nemotron:free / SEA-LION 120B；strong: SEA-LION 397B），同档内再按延迟排
        free_first = 0 if c.free else 1
        avg = get_avg_ttft(c.slot_id, c.model)
        est = avg if avg is not None else _PRIOR_TTFT.get(c.model, 2.5)
        return (unavail, tier_miss, free_first, est, idx)

    ordered = [c for _, c in sorted(enumerate(pool), key=_sort_key)]
    top = ordered[0]
    if record_choice:
        with _stats_lock:
            _last_choice.update(
                {
                    "tier": want_tier,
                    "question_type": question_type or "default",
                    "profile": profile or "balanced",
                    "slot": top.slot_id,
                    "model": top.model,
                    "provider": top.provider,
                    "updated_at": time.time(),
                }
            )
    return ordered
