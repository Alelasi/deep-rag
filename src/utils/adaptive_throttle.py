"""索引任务的自适应限速。

背景：笔记本 GPU 的功耗墙被厂商锁死（power.limit 显示 N/A），程序改不了功率；
能改的是"跑多快"——每批嵌入后停一下，GPU 利用率降下来，温度和整机卡顿随之缓解。

用法：环境变量 DEEPRAG_THROTTLE
    off        不限速（默认）
    auto       按用户是否在用电脑、CPU 与 GPU 温度自动调
    0.25       固定每批后停 0.25 秒

auto 的判据（按优先级）：
    1. GPU 温度 ≥ 85°C          → 0.45s（先保温度）
    2. CPU 使用率 ≥ 85%         → 0.35s（整机已经很忙）
    3. 键鼠空闲 ≥ 120 秒        → 0.02s（人不在，全力跑）
    4. 键鼠空闲 ≥ 30 秒         → 0.12s（可能只是读屏）
    5. 正在操作                 → 0.28s（有人在用，让路）

关于"画面卡顿检测"：直接测帧率要走 DWM/ETW，成本和权限都不划算，
这里用"键鼠空闲 + CPU 占用 + GPU 温度"做代理指标，效果上等价于
"有人操作就降速"。真正卡顿的根因是 GPU 排队，而不是程序不知道卡。
"""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import time
from ctypes import wintypes

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None

# ── 输入空闲（Windows）──────────────────────────────────────────────


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def input_idle_seconds() -> float:
    """距最近一次键鼠输入的秒数；非 Windows 或调用失败返回 0（视为有人在用）。"""
    if os.name != "nt":
        return 0.0
    try:
        info = _LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return 0.0
        return max(0.0, (ctypes.windll.kernel32.GetTickCount() - info.dwTime) / 1000.0)
    except Exception:
        return 0.0


# ── GPU 温度（nvidia-smi，10 秒缓存）────────────────────────────────

_temp_cache: dict = {"value": None, "at": 0.0}
_TEMP_TTL = 10.0


def gpu_temperature() -> int | None:
    now = time.time()
    if now - _temp_cache["at"] < _TEMP_TTL:
        return _temp_cache["value"]
    value = None
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            out = subprocess.run(
                [nvidia_smi, "--query-gpu=temperature.gpu", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=3,
            )
            first = (out.stdout or "").strip().splitlines()[0]
            value = int(float(first))  # nvidia-smi 可能返回 86.84 这种浮点
        except Exception:
            value = None
    _temp_cache.update({"value": value, "at": now})
    return value


# ── 策略 ────────────────────────────────────────────────────────────


def _parse_mode(raw: str) -> tuple:
    raw = (raw or "off").strip().lower()
    if raw in ("off", "0", ""):
        return "off", 0.0
    if raw == "auto":
        return "auto", 0.0
    try:
        return "fixed", max(0.0, float(raw))
    except ValueError:
        return "off", 0.0


def throttle_delay() -> tuple:
    """返回 (秒数, 依据说明)。每批嵌入后调用一次。"""
    mode, fixed = _parse_mode(os.getenv("DEEPRAG_THROTTLE", "off"))
    if mode == "off":
        return 0.0, "off"
    if mode == "fixed":
        return fixed, f"fixed {fixed}s"

    temp = gpu_temperature()
    cpu = psutil.cpu_percent(interval=None) if psutil else 0.0
    idle = input_idle_seconds()

    if temp is not None and temp >= 85:
        return 0.45, f"gpu {temp}C"
    if cpu >= 85:
        return 0.35, f"cpu {cpu:.0f}%"
    if idle >= 120:
        return 0.02, f"idle {idle:.0f}s"
    if idle >= 30:
        return 0.12, f"idle {idle:.0f}s"
    return 0.28, "user active"


def describe() -> str:
    mode, fixed = _parse_mode(os.getenv("DEEPRAG_THROTTLE", "off"))
    if mode == "fixed":
        return f"throttle=fixed {fixed}s"
    if mode == "off":
        return "throttle=off"
    d, why = throttle_delay()
    return f"throttle=auto {d:.2f}s ({why})"
