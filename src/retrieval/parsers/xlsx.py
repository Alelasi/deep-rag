"""Excel 解析器 —— .xlsx（依赖 openpyxl）

**每个 sheet 一个 block**：``file_page`` = sheet 序号（1-based），
``section`` = sheet 名。单元格按行拼成 ``| a | b | c |``。

必须 ``read_only=True``（流式读取，避免整表载入内存）
+ ``data_only=True``（取公式计算结果而非公式串）。
"""

from __future__ import annotations

import logging
from pathlib import Path

import openpyxl

from . import ParsedBlock, _check_zip_bomb, register

log = logging.getLogger(__name__)

EXTS = [".xlsx"]

# 单 sheet 最大读取行数保护（十万行大表会撑爆索引）
MAX_ROWS_PER_SHEET = 5000


def _cell_str(value) -> str:  # noqa: ANN001 - 单元格可能是任意类型
    """单元格转字符串；None -> 空串，换行压平避免破坏行结构。"""
    if value is None:
        return ""
    return str(value).strip().replace("\n", " ")


def parse(path: Path) -> list[ParsedBlock]:
    """逐 sheet 抽取；单 sheet 失败不影响其他 sheet（含 OOXML Zip Bomb 预检）。"""
    p = Path(path)
    reason = _check_zip_bomb(p)
    if reason:
        log.warning("xlsx 安全预检拦截，跳过: %s (%s)", p, reason)
        return []
    wb = openpyxl.load_workbook(p, read_only=True, data_only=True)

    blocks: list[ParsedBlock] = []
    try:
        for s_idx, sheet_name in enumerate(wb.sheetnames, start=1):
            try:
                ws = wb[sheet_name]
                lines: list[str] = []
                truncated = False
                for r_idx, row in enumerate(ws.iter_rows(values_only=True), start=1):
                    if r_idx > MAX_ROWS_PER_SHEET:
                        truncated = True
                        break
                    cells = [_cell_str(v) for v in row]
                    if not any(cells):
                        continue  # 空行跳过
                    lines.append("| " + " | ".join(cells) + " |")
            except Exception as exc:  # noqa: BLE001 - 坏 sheet 不影响整个工作簿
                log.warning(
                    "xlsx sheet %r 解析失败，跳过: %s (%s: %s)",
                    sheet_name,
                    p,
                    type(exc).__name__,
                    exc,
                )
                continue

            if not lines:
                continue
            if truncated:
                log.warning(
                    "xlsx sheet %r 超过 %s 行上限，已截断: %s",
                    sheet_name,
                    MAX_ROWS_PER_SHEET,
                    p,
                )
                lines.append(
                    f"[解析截断] 该表超过 {MAX_ROWS_PER_SHEET} 行，仅索引前段。"
                )

            blocks.append(
                {
                    "text": f"# {sheet_name}\n" + "\n".join(lines),
                    "file_page": s_idx,
                    "section": sheet_name,
                    "ext": ".xlsx",
                }
            )
    finally:
        try:
            wb.close()  # read_only 模式必须显式关闭，否则句柄泄漏
        except Exception:  # noqa: BLE001
            pass

    return blocks


register(EXTS, parse)
