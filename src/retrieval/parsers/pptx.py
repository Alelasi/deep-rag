"""PowerPoint 解析器 —— .pptx（依赖 python-pptx）

**每张幻灯片一个 block**：``file_page`` = 幻灯片序号（1-based），
``section`` = 标题占位符文本（没有标题时回落 "第N页幻灯片"）。
"""

from __future__ import annotations

import logging
from pathlib import Path

from pptx import Presentation

from . import ParsedBlock, _check_zip_bomb, register

log = logging.getLogger(__name__)

EXTS = [".pptx"]

# 单文件最大解析幻灯片数
MAX_SLIDES = 500


def _slide_title(slide) -> str:  # noqa: ANN001 - 鸭子类型
    """取标题占位符文本；取不到返回空串。"""
    try:
        title_shape = slide.shapes.title
    except Exception:  # noqa: BLE001 - 某些版式没有 title 属性
        return ""
    if title_shape is None:
        return ""
    try:
        return (title_shape.text or "").strip().replace("\n", " ")
    except Exception:  # noqa: BLE001
        return ""


def parse(path: Path) -> list[ParsedBlock]:
    """逐张幻灯片抽取文本；单张失败不影响整个文件（含 OOXML Zip Bomb 预检）。"""
    p = Path(path)
    reason = _check_zip_bomb(p)
    if reason:
        log.warning("pptx 安全预检拦截，跳过: %s (%s)", p, reason)
        return []
    prs = Presentation(str(p))
    slides = list(prs.slides)
    total = len(slides)
    limit = min(total, MAX_SLIDES)
    if total > limit:
        log.warning("pptx 超过 %s 张上限，已截断: %s (总 %s 张)", MAX_SLIDES, p, total)

    blocks: list[ParsedBlock] = []
    for idx in range(limit):
        slide = slides[idx]
        try:
            parts: list[str] = []
            for shape in slide.shapes:
                if not getattr(shape, "has_text_frame", False):
                    continue
                text = (shape.text_frame.text or "").strip()
                if text:
                    parts.append(text)
        except Exception as exc:  # noqa: BLE001 - 坏页不拖垮整个文件
            log.warning(
                "pptx 第 %s 张幻灯片解析失败，跳过: %s (%s: %s)",
                idx + 1,
                p,
                type(exc).__name__,
                exc,
            )
            continue

        if not parts:
            continue  # 纯图片 / 空白页

        title = _slide_title(slide) or f"第{idx + 1}页幻灯片"
        blocks.append(
            {
                "text": "\n".join(parts),
                "file_page": idx + 1,
                "section": title,
                "ext": ".pptx",
            }
        )

    return blocks


register(EXTS, parse)
