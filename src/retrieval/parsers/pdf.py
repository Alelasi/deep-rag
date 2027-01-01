"""PDF 解析器 —— .pdf（依赖 pypdf）

**每一物理页产出一个 block**，``file_page`` = 1-based 页码，
配合 chunk_schema.display_locator 可直接展示「第 N 页」。

依赖缺失时本模块 import 失败 → parsers 注册表不含 .pdf → 软降级，
**不要**在此写 try/except 吞 ImportError。
"""

from __future__ import annotations

import logging
from pathlib import Path

import pypdf

from . import ParsedBlock, register

log = logging.getLogger(__name__)

EXTS = [".pdf"]

# 单文件最大解析页数（超大扫描件保护，超出部分截断并留标记）
MAX_PAGES = 500
# 单文件最大累计提取字符数（防单页巨型流炸弹撑爆内存）
MAX_TOTAL_CHARS = 2_000_000

# PDF 常见连字（U+FB00..FB06）还原表：避免 "efﬁcient" / "ﬂow" 破坏 BM25 词面命中
_LIGATURE_TABLE = str.maketrans(
    {
        "ﬀ": "ff",
        "ﬁ": "fi",
        "ﬂ": "fl",
        "ﬃ": "ffi",
        "ﬄ": "ffl",
        "ﬅ": "ft",
        "ﬆ": "st",
    }
)


def clean_ligatures(text: str) -> str:
    """将 PDF 提取文本中的 Unicode 连字码位展开为标准 ASCII 字母。"""
    return (text or "").translate(_LIGATURE_TABLE)


def parse(path: Path) -> list[ParsedBlock]:
    """逐页抽取文本；单页失败不影响整个文件。"""
    p = Path(path)
    reader = pypdf.PdfReader(str(p))
    if getattr(reader, "is_encrypted", False):
        log.warning("PDF 已加密，跳过解析: %s", p)
        return []
    pages = reader.pages
    total = len(pages)
    limit = min(total, MAX_PAGES)

    blocks: list[ParsedBlock] = []
    used_chars = 0
    for idx in range(limit):
        if used_chars >= MAX_TOTAL_CHARS:
            log.warning(
                "PDF 累计提取文本超过 %s 字符上限，已截断: %s", MAX_TOTAL_CHARS, p
            )
            break
        try:
            text = clean_ligatures(pages[idx].extract_text() or "")
        except Exception as exc:  # noqa: BLE001 - 坏页不应拖垮整个文件
            log.warning(
                "PDF 第 %s 页解析失败，跳过: %s (%s: %s)",
                idx + 1,
                p,
                type(exc).__name__,
                exc,
            )
            continue
        if not text.strip():
            continue  # 空白页 / 纯图片页
        remain = MAX_TOTAL_CHARS - used_chars
        if len(text) > remain:
            text = text[:remain]
        used_chars += len(text)
        blocks.append(
            {
                "text": text,
                "file_page": idx + 1,
                "section": f"第{idx + 1}页",
                "ext": ".pdf",
            }
        )

    if total > limit:
        log.warning("PDF 超过 %s 页上限，已截断: %s (总 %s 页)", MAX_PAGES, p, total)
        blocks.append(
            {
                "text": f"[解析截断] 本文档共 {total} 页，仅索引前 {limit} 页。",
                "file_page": limit,
                "section": "解析截断标记",
                "ext": ".pdf",
            }
        )

    return blocks


register(EXTS, parse)
