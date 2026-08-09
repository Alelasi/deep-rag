"""文档解析器注册表 —— ext -> parser 软降级机制。

各解析器模块在自己的模块顶层 import 第三方库（如 pypdf）。
若依赖缺失 → 该模块 import 失败 → 不注册 → supported_exts() 自动缩小，
调用方无需任何 try/except。

契约（W0 冻结，W1-B 只新增 parsers/ 下的具体解析器模块，不改本文件）：
- 解析器模块在自身 import 期调用 ``register([".pdf"], parse)`` 完成注册。
- 解析函数签名为 ``Callable[[Path], list[ParsedBlock]]``。
- 新增解析器需把模块名加进 ``_CANDIDATE_MODULES``（本文件唯一需要改动之处）。

本模块**零项目内依赖**（只依赖标准库），避免与 retrieval 包形成 import 环。
"""
from __future__ import annotations

import importlib
import logging
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import TypedDict

log = logging.getLogger(__name__)

__all__ = [
    "ParsedBlock",
    "Parser",
    "register",
    "get_parser",
    "supported_exts",
    "parse_file",
]


class ParsedBlock(TypedDict, total=False):
    """解析产出的最小单元。除 text 外均为可选。"""

    text: str              # 必填：块正文
    file_page: int | None  # 物理定位：PDF 页码 / xlsx sheet 序号 / pptx 幻灯片号；纯文本为 None
    section: str           # 标题层级路径，如 "安装 > 依赖"
    ext: str               # 来源扩展名


Parser = Callable[[Path], list[ParsedBlock]]

_REGISTRY: dict[str, Parser] = {}


def _norm_ext(ext: str) -> str:
    """扩展名归一化：统一小写、去空白、保证带前导点。"""
    e = str(ext).strip().lower()
    if not e:
        return ""
    return e if e.startswith(".") else "." + e


def register(exts: Iterable[str], fn: Parser) -> None:
    """把解析函数注册到一组扩展名上（ext 统一小写、带点）。

    重复注册同一扩展名时后者覆盖前者，并记录 debug 日志。
    """
    if not callable(fn):
        raise TypeError(f"parser 必须可调用，收到 {type(fn)!r}")
    for raw in exts:
        ext = _norm_ext(raw)
        if not ext:
            continue
        if ext in _REGISTRY and _REGISTRY[ext] is not fn:
            log.debug("解析器覆盖注册: %s (%r -> %r)", ext, _REGISTRY[ext], fn)
        _REGISTRY[ext] = fn


def get_parser(ext: str) -> Parser | None:
    """按扩展名取解析器，未注册返回 None。"""
    return _REGISTRY.get(_norm_ext(ext))


def supported_exts() -> set[str]:
    """当前实际可用的扩展名集合（返回副本，防止外部污染注册表）。"""
    return set(_REGISTRY)


def parse_file(path: Path) -> list[ParsedBlock]:
    """解析单个文件为 ParsedBlock 列表。

    保证：
    - 无对应 parser、或 parser 抛异常 → log.warning + 返回 []，绝不向上抛。
    - 返回的每个 block 的 ``text`` 一定是 str（None / 非 str / 非 Mapping 会被过滤）。
    """
    p = Path(path)
    ext = _norm_ext(p.suffix)
    parser = _REGISTRY.get(ext)
    if parser is None:
        log.warning("无可用解析器，跳过: %s (ext=%s)", p, ext or "<none>")
        return []

    try:
        raw_blocks = parser(p)
    except Exception as exc:  # noqa: BLE001 - 软降级：任何解析异常都不向上抛
        log.warning("解析失败，跳过: %s (%s: %s)", p, type(exc).__name__, exc)
        return []

    if not isinstance(raw_blocks, Iterable) or isinstance(raw_blocks, (str, bytes)):
        log.warning("解析器返回值不是块列表，跳过: %s (%r)", p, type(raw_blocks))
        return []

    blocks: list[ParsedBlock] = []
    for item in raw_blocks:
        if not isinstance(item, Mapping):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        block: ParsedBlock = dict(item)  # type: ignore[assignment]
        block["text"] = text
        block.setdefault("ext", ext)
        blocks.append(block)
    return blocks


# 候选解析器模块名单（W0 写死）。缺依赖的模块 import 失败属正常状态，只 log.info。
_CANDIDATE_MODULES = ["plain", "markdown", "pdf", "docx", "xlsx", "pptx"]


def _load_candidates() -> None:
    for name in _CANDIDATE_MODULES:
        try:
            importlib.import_module(f".{name}", __name__)
        except Exception as exc:  # noqa: BLE001 - 缺依赖是预期状态，不是错误
            log.info("解析器模块 %s 未启用（%s: %s）", name, type(exc).__name__, exc)


_load_candidates()
