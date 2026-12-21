"""模型目录：给前端模型下拉用，只列大模型（≥30B），小模型默认隐藏。

为什么要过滤：本地/免费档里混着 0.8B、2B、8B 这类小模型，列在同一个下拉里
会被当成等价选项。用户口径是「30B 以下不拿出来，除非特别简单且 10 秒内
准确率 95% 以上」——后半句需要评测数据支撑，代码里不做自动判断，只提供
include_small 开关，默认关闭。

参数规模从模型 id 里解析（形如 35B / 120b / 27B），没写规模的归到
"未标注"一档，不猜数字。
"""

from __future__ import annotations

import os
import re
import time
from typing import Dict, List, Optional

_CACHE: Dict[str, tuple] = {}
_TTL = 300

_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*([bBmM])(?![a-zA-Z])")


def _parse_size(model_id: str) -> Optional[float]:
    """从模型名里取参数量（十亿）。取不到返回 None，不猜。

    支持 35B / 120b / 500m 三种写法：m 换算成 0.5B，否则
    smolvlm2-500m 这种小模型会因为"名字里没有 B"混进大模型列表。
    """
    m = _SIZE_RE.search(model_id or "")
    if not m:
        return None
    try:
        val = float(m.group(1))
    except ValueError:
        return None
    return val / 1000.0 if m.group(2).lower() == "m" else val


def _fetch_ids(backend: str) -> List[str]:
    import json as _json
    import urllib.request

    def _get(url: str, key: str = "") -> List[str]:
        from urllib.parse import urlparse

        if urlparse(url).scheme not in ("http", "https"):
            raise ValueError(f"Unsupported URL scheme: {url}")
        headers = {"User-Agent": "deep-rag-model-catalog/1.0"}
        if key:
            headers["Authorization"] = "Bearer " + key
        req = urllib.request.Request(url, headers=headers)
        # 上方已校验 URL scheme 仅允许 http/https
        with urllib.request.urlopen(req, timeout=25) as r:  # nosec B310
            data = _json.load(r)
        if isinstance(data, dict) and "data" in data:
            return [str(m.get("id") or "") for m in data["data"]]
        if isinstance(data, dict) and "models" in data:  # ollama /api/tags
            return [str(m.get("name") or "") for m in data["models"]]
        return []

    if backend == "ollama":
        return _get("http://localhost:11434/api/tags")
    if backend == "cerebras":
        return _get(
            "https://api.cerebras.ai/v1/models", os.getenv("CEREBRAS_API_KEY", "")
        )
    if backend == "siliconcloud":
        return _get(
            "https://api.siliconflow.cn/v1/models", os.getenv("SILICONFLOW_API_KEY", "")
        )
    if backend == "openrouter":
        return _get("https://openrouter.ai/api/v1/models")
    return []


# 静态目录：接口查不到或需要人工确认规模的模型写在这里
# zhipu：保留 glm-4.5-flash 默认及全部常用 flash 型号，下拉可任意切换。
_STATIC: Dict[str, List[str]] = {
    "zhipu": ["glm-4.5-flash", "glm-4.7-flash", "glm-4-flash-250414", "glm-4-flash"],
    "groq": ["openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
    "amd": [
        "Qwen4-35B-A3B",
        "DeepSeek-V4.1-Flash",
        "Qwen3.8-Flash-Next",
        "MiniCPM-V-4.7-35B-A3B",
    ],
    "modelscope": [
        "deepseek-ai/DeepSeek-V4.1-Flash-1017",
        "Qwen/Qwen4-35B-A3B",
        "Qwen/Qwen3.5-35B-A3B",
    ],
    "auto_smart": ["auto_smart"],
    "pool": ["pool"],
    "anthropic": ["claude-sonnet-4-5"],
    "openai": ["gpt-4o-mini", "gpt-4o"],
    "lmstudio": ["google/gemma-3-4b"],
}

# 人工核过的规模与资费：zhipu 的 flash 系列官方没公布参数量，也没把"免费"写进模型接口，
# 一律不标，宁可显示"未标注"也不替厂商下结论（355B 是 GLM-4.5 本体的数字，不是 flash 的）
_KNOWN: Dict[str, tuple] = {}

# 接口挂了时的兜底（2026-12-07 实测可用的免费大模型）
_FALLBACK: Dict[str, List[str]] = {
    "openrouter": [
        "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free",
        "nvidia/nemotron-3-ultra-550b-a55b:free",
    ],
}


def list_models(backend: str, include_small: bool = False) -> Dict[str, object]:
    backend = (backend or "").strip().lower()
    now = time.time()
    hit = _CACHE.get(backend)
    if hit and now - hit[0] < _TTL:
        ids = hit[1]
    else:
        try:
            ids = _fetch_ids(backend)
        except Exception:
            ids = []
        if not ids:
            ids = list(_STATIC.get(backend, []))
            # 拉不到就留一份已知可用的兜底清单，别让下拉只剩"没有模型"
            ids = ids or list(_FALLBACK.get(backend, []))
        # 空结果不缓存：网络抖一下就缓存 5 分钟空列表，用户会以为后端没模型
        if ids:
            _CACHE[backend] = (now, ids)

    out = []
    for mid in ids:
        if not mid:
            continue
        hint = _KNOWN.get(mid)
        size = hint[0] if hint else _parse_size(mid)
        free = hint[1] if hint else mid.endswith(":free")
        small = size is not None and size < 30
        if small and not include_small:
            continue
        out.append(
            {
                "id": mid,
                "params_b": size,
                "size_label": f"{size:g}B" if size else "未标注",
                "small": small,
                "free": free,
            }
        )
    # 免费档排前面：演示机余额有限，付费模型点下去大概率 402
    out.sort(key=lambda x: (not x["free"], -(x["params_b"] or 0), x["id"]))
    return {"backend": backend, "models": out, "include_small": include_small}
