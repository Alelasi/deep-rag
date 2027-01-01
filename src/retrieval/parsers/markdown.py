"""Markdown 解析器 —— .md

**增值点**：按 ATX 标题（``#`` ~ ``######``）层级切分，每个 block 携带
``section`` = 标题路径（如 ``"安装 > 依赖 > Windows"``），供检索结果精确定位。

关键正确性约束：**代码围栏（``` / ~~~）内部的 ``#`` 是注释或 shell 提示符，
不是标题**，必须跳过，否则 Python/Shell 代码块会把标题栈搅乱。

零第三方依赖，永远注册成功。
"""

from __future__ import annotations

import re
from pathlib import Path

from . import DEFAULT_MAX_FILE_BYTES, ParsedBlock, register

EXTS = [".md"]

# ATX 标题：CommonMark 允许最多 3 个前导空格，# 后需有空白
_HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(\S.*?)[ \t]*#*[ \t]*$")
# 代码围栏：``` 或 ~~~（至少 3 个），允许最多 3 个前导空格
_FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})")

# 标题路径分隔符（与 chunk_schema.heading_path 展示约定一致）
SECTION_SEP = " > "


def _section_path(stack: list[str]) -> str:
    """标题栈 -> 展示用路径串。"""
    return SECTION_SEP.join(s for s in stack if s)


def parse(path: Path) -> list[ParsedBlock]:
    """按标题层级切分 Markdown。"""
    p = Path(path)
    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        lines = f.read(DEFAULT_MAX_FILE_BYTES).splitlines()

    blocks: list[ParsedBlock] = []
    # 标题栈：索引 0 对应 h1，索引 5 对应 h6；未出现的层级为空串
    stack: list[str] = [""] * 6
    cur_section = ""
    buf: list[str] = []

    fence_char = ""  # 当前围栏字符（"`" 或 "~"），空串表示不在围栏内
    fence_len = 0  # 开启围栏的标记长度，闭合需 >= 该长度

    def flush() -> None:
        """把缓冲区落成一个 block（空白内容丢弃）。"""
        text = "\n".join(buf).strip()
        buf.clear()
        if text:
            blocks.append(
                {
                    "text": text,
                    "file_page": None,
                    "section": cur_section,
                    "ext": ".md",
                }
            )

    for line in lines:
        fence_m = _FENCE_RE.match(line)
        if fence_m:
            marker = fence_m.group(1)
            char = marker[0]
            if not fence_char:
                # 开启围栏
                fence_char, fence_len = char, len(marker)
            elif char == fence_char and len(marker) >= fence_len:
                # 闭合围栏（必须同字符且不短于开启标记）
                fence_char, fence_len = "", 0
            buf.append(line)
            continue

        if fence_char:
            # 围栏内：任何 # 都是代码内容，原样入缓冲
            buf.append(line)
            continue

        heading_m = _HEADING_RE.match(line)
        if not heading_m:
            buf.append(line)
            continue

        # 命中标题：先结算上一段，再更新标题栈
        flush()
        level = len(heading_m.group(1))
        title = heading_m.group(2).strip()
        stack[level - 1] = title
        for deeper in range(level, 6):
            stack[deeper] = ""
        cur_section = _section_path(stack[:level])
        buf.append(line)

    flush()
    # 注意：**不在解析层合并小节**。解析器的职责是忠实还原文档结构，
    # "避免碎片 chunk" 是分块层的事 —— 合并逻辑放在
    # src/retrieval/qdrant_indexer.py:_coalesce_small_blocks()，
    # 那里对所有格式（含 pptx 幻灯片、xlsx 小 sheet）统一生效。
    return blocks


register(EXTS, parse)
