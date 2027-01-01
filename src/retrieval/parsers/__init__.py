"""文档解析器注册表 —— ext -> parser 软降级机制。

各解析器模块在自己的模块顶层 import 第三方库（如 pypdf）。
若依赖缺失 → 该模块 import 失败 → 不注册 → supported_exts() 自动缩小，
调用方无需任何 try/except。

注册表契约：
- 解析器模块在自身 import 期调用 ``register([".pdf"], parse)`` 完成注册。
- 解析函数签名为 ``Callable[[Path], list[ParsedBlock]]``。
- 新增解析器需把模块名加进 ``_CANDIDATE_MODULES``。

本模块**零项目内依赖**（只依赖标准库），避免与 retrieval 包形成 import 环。
"""

from __future__ import annotations

import importlib
import logging
import os
import zipfile
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from pathlib import Path
from typing import TypedDict

log = logging.getLogger(__name__)

# 解析器安全防护上限（防止巨型文件、OOXML Zip Bomb 与恶意畸形文档卡死进程）
DEFAULT_MAX_FILE_BYTES = int(
    os.getenv("DEEP_RAG_PARSER_MAX_BYTES", str(25 * 1024 * 1024)) or (25 * 1024 * 1024)
)
DEFAULT_PARSER_TIMEOUT_S = float(
    os.getenv("DEEP_RAG_PARSER_TIMEOUT_S", "20.0") or 20.0
)
DEFAULT_MAX_OUTPUT_CHARS = int(
    os.getenv("DEEP_RAG_PARSER_MAX_CHARS", "2000000") or 2000000
)
_OOXML_EXTS = frozenset({".docx", ".xlsx", ".pptx"})
_ZIP_MAX_ENTRIES = 2000
_ZIP_MAX_TOTAL_BYTES = 150 * 1024 * 1024
_ZIP_MAX_ENTRY_BYTES = 50 * 1024 * 1024
_ZIP_MAX_RATIO = 100.0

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

    text: str  # 必填：块正文
    file_page: (
        int | None
    )  # 物理定位：PDF 页码 / xlsx sheet 序号 / pptx 幻灯片号；纯文本为 None
    section: str  # 标题层级路径，如 "安装 > 依赖"
    ext: str  # 来源扩展名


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


def _check_zip_bomb(path: Path) -> str:
    """检查 OOXML（.docx/.xlsx/.pptx）是否存在 Zip Bomb 特征。

    返回空串表示通过，否则返回拒绝原因。
    """
    try:
        compressed_size = max(1, path.stat().st_size)
        with zipfile.ZipFile(path, "r") as zf:
            infos = zf.infolist()
            if len(infos) > _ZIP_MAX_ENTRIES:
                return f"压缩条目过多 ({len(infos)} > {_ZIP_MAX_ENTRIES})"
            total_uncompressed = 0
            for info in infos:
                if info.file_size > _ZIP_MAX_ENTRY_BYTES:
                    return (
                        f"单条目解压超限 ({info.filename}: "
                        f"{info.file_size} > {_ZIP_MAX_ENTRY_BYTES})"
                    )
                total_uncompressed += info.file_size
                if total_uncompressed > _ZIP_MAX_TOTAL_BYTES:
                    return (
                        f"解压总大小超限 ({total_uncompressed} > {_ZIP_MAX_TOTAL_BYTES})"
                    )
            ratio = total_uncompressed / compressed_size
            if total_uncompressed > 1024 * 1024 and ratio > _ZIP_MAX_RATIO:
                return f"压缩膨胀比过高 ({ratio:.1f}x > {_ZIP_MAX_RATIO:.0f}x)"
    except zipfile.BadZipFile:
        return "非有效 OOXML/ZIP 容器"
    except OSError as exc:
        return f"读取压缩元数据失败: {type(exc).__name__}"
    return ""


def _invoke_with_timeout(parser: Parser, path: Path, timeout_s: float):
    """在单线程执行器里带超时运行解析器，避免畸形文档永久阻塞索引线程。"""
    if timeout_s <= 0:
        return parser(path)
    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(parser, path)
    try:
        return future.result(timeout=timeout_s)
    except FuturesTimeoutError:
        future.cancel()
        raise TimeoutError(f"解析超时 (>{timeout_s:.1f}s)")
    finally:
        pool.shutdown(wait=False, cancel_futures=True)


def parse_file(
    path: Path,
    *,
    max_file_bytes: int | None = None,
    timeout_s: float | None = None,
    max_output_chars: int | None = None,
) -> list[ParsedBlock]:
    """解析单个文件为 ParsedBlock 列表（带大小、Zip Bomb、超时与输出字符预算保护）。

    保证：
    - 无对应 parser、超限、Zip Bomb、超时或 parser 抛异常 → log.warning + 返回 []，绝不向上抛。
    - 返回的每个 block 的 ``text`` 一定是 str（None / 非 str / 非 Mapping 会被过滤）。
    """
    p = Path(path)
    ext = _norm_ext(p.suffix)
    parser = _REGISTRY.get(ext)
    if parser is None:
        log.warning("无可用解析器，跳过: %s (ext=%s)", p, ext or "<none>")
        return []

    size_limit = DEFAULT_MAX_FILE_BYTES if max_file_bytes is None else int(max_file_bytes)
    t_limit = DEFAULT_PARSER_TIMEOUT_S if timeout_s is None else float(timeout_s)
    char_limit = DEFAULT_MAX_OUTPUT_CHARS if max_output_chars is None else int(max_output_chars)

    try:
        fsize = p.stat().st_size
    except OSError as exc:
        log.warning("无法读取文件大小，跳过: %s (%s)", p, type(exc).__name__)
        return []
    if size_limit > 0 and fsize > size_limit:
        log.warning(
            "文件体积超过上限，跳过: %s (%d > %d 字节)", p, fsize, size_limit
        )
        return []

    if ext in _OOXML_EXTS:
        bomb_reason = _check_zip_bomb(p)
        if bomb_reason:
            log.warning("OOXML 安全预检拦截，跳过: %s (%s)", p, bomb_reason)
            return []

    try:
        raw_blocks = _invoke_with_timeout(parser, p, t_limit)
    except Exception as exc:  # noqa: BLE001 - 软降级：任何解析异常都不向上抛
        log.warning("解析失败，跳过: %s (%s: %s)", p, type(exc).__name__, exc)
        return []

    if not isinstance(raw_blocks, Iterable) or isinstance(raw_blocks, (str, bytes)):
        log.warning("解析器返回值不是块列表，跳过: %s (%r)", p, type(raw_blocks))
        return []

    blocks: list[ParsedBlock] = []
    used_chars = 0
    for item in raw_blocks:
        if not isinstance(item, Mapping):
            continue
        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        if char_limit > 0:
            remain = char_limit - used_chars
            if remain <= 0:
                log.warning("解析输出超过字符预算 (%d)，已截断: %s", char_limit, p)
                break
            if len(text) > remain:
                log.warning("解析输出触达字符预算 (%d)，截断末块: %s", char_limit, p)
                text = text[:remain]
        used_chars += len(text)
        block: ParsedBlock = dict(item)  # type: ignore[assignment]
        block["text"] = text
        block.setdefault("ext", ext)
        blocks.append(block)
    return blocks


# 候选解析器模块名单。缺依赖的模块 import 失败属正常状态，只 log.info。
_CANDIDATE_MODULES = ["plain", "markdown", "pdf", "docx", "xlsx", "pptx"]


def _load_candidates() -> None:
    for name in _CANDIDATE_MODULES:
        try:
            importlib.import_module(f".{name}", __name__)
        except Exception as exc:  # noqa: BLE001 - 缺依赖是预期状态，不是错误
            log.info("解析器模块 %s 未启用（%s: %s）", name, type(exc).__name__, exc)


_load_candidates()
