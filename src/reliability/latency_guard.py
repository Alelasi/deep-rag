"""延迟哨兵：最近若干次请求持续变慢时，自动把检索档位降到最省的一档。

不是熔断（熔断管的是"服务挂了"），这里管的是"服务还活着但越来越慢"。
判定只看历史耗时，不做预测；恢复也自动，慢请求占比回落即解除。
"""
from __future__ import annotations

import threading
from collections import deque

_WINDOW = 20          # 观察最近 20 次请求
_SLOW_SECONDS = 20.0  # 单次超过 20 秒算慢
_SLOW_RATIO = 0.4     # 四成以上是慢请求就降载

_lock = threading.Lock()
_samples: deque[float] = deque(maxlen=_WINDOW)
_degraded = False


def record(seconds: float) -> bool:
    """记录一次请求耗时，返回当前是否处于降载态。"""
    global _degraded
    if seconds <= 0:
        return _degraded
    with _lock:
        _samples.append(float(seconds))
        # 样本太少时不轻易切档，避免冷启动一两次慢请求就把人打到快速档
        if len(_samples) >= 6:
            slow = sum(1 for x in _samples if x > _SLOW_SECONDS)
            _degraded = slow / len(_samples) >= _SLOW_RATIO
        return _degraded


def is_degraded() -> bool:
    with _lock:
        return _degraded


def snapshot() -> dict:
    with _lock:
        samples = list(_samples)
        slow = sum(1 for x in samples if x > _SLOW_SECONDS)
        avg = sum(samples) / len(samples) if samples else 0.0
    return {
        "degraded": _degraded,
        "samples": len(samples),
        "slow": slow,
        "avg_seconds": round(avg, 2),
        "threshold_seconds": _SLOW_SECONDS,
        "window": _WINDOW,
    }


def reset() -> None:
    global _degraded
    with _lock:
        _samples.clear()
        _degraded = False
