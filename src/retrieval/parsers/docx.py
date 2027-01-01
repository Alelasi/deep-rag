"""Word 解析器 —— .docx（依赖 python-docx，import 名为 docx）

产出：
- 正文段落按 Heading 样式切分，``section`` = 标题层级路径。
- **表格单独抽取**（``doc.tables``），转 markdown 风格行文本 ``| a | b |``，
  否则表格里的数据在 RAG 里会整体丢失。

docx 无稳定物理页概念（分页由渲染器决定），故 ``file_page=None``。
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from docx import Document as _DocxDocument

from . import ParsedBlock, _check_zip_bomb, register

log = logging.getLogger(__name__)

EXTS = [".docx"]

SECTION_SEP = " > "
# 单文档最大表格行数保护
MAX_TABLE_ROWS = 2000

# python-docx 的标题样式名形如 "Heading 1"；中文模板可能是 "标题 1"
_HEADING_LEVEL_RE = re.compile(r"(\d+)")


def _heading_level(style_name: str) -> int:
    """从样式名解析标题层级；非标题返回 0。"""
    if not style_name or not style_name.startswith("Heading"):
        return 0
    m = _HEADING_LEVEL_RE.search(style_name)
    if not m:
        return 1
    level = int(m.group(1))
    return level if 1 <= level <= 6 else 1


def _section_path(stack: list[str], level: int) -> str:
    """把标题栈的前 level 层拼成层级路径（如「第三章 > 3.2 方法」）。

    stack 是定长标题栈，且**不是每一层都一定有标题**——所以这里要过滤空串，
    否则会拼出一串连续的分隔符。取前 level 层而不是全栈，是因为深层标题
    对"这段属于哪一节"的定位没有增量信息，反而让 section 字段过长。
    """
    return SECTION_SEP.join(s for s in stack[:level] if s)


def _parse_paragraphs(doc) -> list[ParsedBlock]:  # noqa: ANN001 - 鸭子类型
    """按 Heading 样式切分正文段落。"""
    blocks: list[ParsedBlock] = []
    stack: list[str] = [""] * 6
    cur_section = ""
    buf: list[str] = []

    def flush(section: str) -> None:
        text = "\n".join(buf).strip()
        buf.clear()
        if text:
            blocks.append(
                {
                    "text": text,
                    "file_page": None,
                    "section": section,
                    "ext": ".docx",
                }
            )

    for para in doc.paragraphs:
        try:
            text = (para.text or "").strip()
            style_name = getattr(getattr(para, "style", None), "name", "") or ""
        except Exception as exc:  # noqa: BLE001 - 单段落坏了不影响整篇
            log.debug("docx 段落读取失败，跳过 (%s: %s)", type(exc).__name__, exc)
            continue

        if not text:
            continue

        level = _heading_level(style_name)
        if level:
            flush(cur_section)
            stack[level - 1] = text
            for deeper in range(level, 6):
                stack[deeper] = ""
            cur_section = _section_path(stack, level)

        buf.append(text)

    flush(cur_section)
    return blocks


def _parse_tables(doc) -> list[ParsedBlock]:  # noqa: ANN001 - 鸭子类型
    """把表格转成 markdown 风格行文本，每张表一个 block。"""
    blocks: list[ParsedBlock] = []
    row_budget = MAX_TABLE_ROWS

    for t_idx, table in enumerate(doc.tables, start=1):
        if row_budget <= 0:
            log.warning("docx 表格行数超过 %s 上限，剩余表格已跳过", MAX_TABLE_ROWS)
            break
        try:
            lines: list[str] = []
            for row in table.rows:
                if row_budget <= 0:
                    break
                cells = [(c.text or "").strip().replace("\n", " ") for c in row.cells]
                if not any(cells):
                    continue  # 空行跳过
                lines.append("| " + " | ".join(cells) + " |")
                row_budget -= 1
        except Exception as exc:  # noqa: BLE001 - 单张表坏了不影响其他表
            log.warning(
                "docx 第 %s 张表解析失败，跳过 (%s: %s)", t_idx, type(exc).__name__, exc
            )
            continue

        if not lines:
            continue
        blocks.append(
            {
                "text": "\n".join(lines),
                "file_page": None,
                "section": f"表格{t_idx}",
                "ext": ".docx",
            }
        )

    return blocks


def parse(path: Path) -> list[ParsedBlock]:
    """抽取段落 + 表格（含 OOXML Zip Bomb 预检）。"""
    p = Path(path)
    reason = _check_zip_bomb(p)
    if reason:
        log.warning("docx 安全预检拦截，跳过: %s (%s)", p, reason)
        return []
    doc = _DocxDocument(str(p))
    return _parse_paragraphs(doc) + _parse_tables(doc)


register(EXTS, parse)
