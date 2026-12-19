"""多项目 Qdrant collection 注册表

与 ``scripts/build_all_projects_qdrant.py`` 的 PROJECTS 保持一致。
构建完成后，UI / API / 检索 用本表选库，避免写死字符串。
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

# 逻辑项目名 → Qdrant collection
PROJECT_COLLECTIONS: Dict[str, str] = {
    "work": "proj_work",
    "thesis": "proj_thesis",
    "psychology": "proj_psychology",
    "social": "proj_social",
    "ideas": "proj_ideas",
    "assistant": "proj_assistant",
    "tools": "proj_tools",
    "worklog": "proj_worklog",
    "zhesi": "proj_zhesi",
    "api_router": "proj_api_router",
}

# 展示名（中文）
PROJECT_LABELS: Dict[str, str] = {
    "work": "工程文档",
    "thesis": "论文资料",
    "psychology": "领域知识库",
    "social": "社科资料",
    "ideas": "研究笔记",
    "assistant": "工具文档",
    "tools": "脚本工具",
    "worklog": "运行日志",
    "zhesi": "通用文档库",
    "api_router": "api-router-ui",
}

# 默认检索库：优先用 config 里已读好 .env 的 QDRANT_COLLECTION。
# 直接读 os.getenv 有个坑——本模块可能先于 config 被导入，那时 dotenv 还没加载，
# 会静默退回 proj_work（0 向量），表现成"库是空的、检索全拒答"。
from ..config import QDRANT_COLLECTION as _CFG_COLLECTION  # noqa: E402

DEFAULT_PROJECT = "work"
DEFAULT_COLLECTION = _CFG_COLLECTION or PROJECT_COLLECTIONS[DEFAULT_PROJECT]


def resolve_collection(project_or_collection: Optional[str] = None) -> str:
    """把项目别名或 collection 名解析为真实 collection。

    - None → proj_work
    - work / psychology → proj_*
    - proj_work → 原样返回
    """
    if not project_or_collection:
        return DEFAULT_COLLECTION
    key = project_or_collection.strip()
    if key in PROJECT_COLLECTIONS:
        return PROJECT_COLLECTIONS[key]
    if key.startswith("proj_"):
        return key
    # 兼容旧名
    legacy = {
        "default": DEFAULT_COLLECTION,
        "knowledge_base": DEFAULT_COLLECTION,
        # general_kb 现在是现役演示库名，不再重定向到 proj_zhesi（该库已不存在）
        "general_kb": "general_kb",
        "psychology_kb": "proj_psychology",
    }
    return legacy.get(key, key)


def list_projects() -> List[dict]:
    """供 UI 下拉：[{key, label, collection}, ...]"""
    return [
        {
            "key": k,
            "label": PROJECT_LABELS.get(k, k),
            "collection": c,
        }
        for k, c in PROJECT_COLLECTIONS.items()
    ]
