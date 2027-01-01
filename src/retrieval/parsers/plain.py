"""纯文本解析器 —— .txt / .py / .json / .yaml / .yml / .html

零第三方依赖（只用标准库），因此**永远注册成功**，是解析链的兜底能力。

产出约定：整个文件为**单个 block**，``file_page=None``（纯文本无物理页）。
html 用标准库 ``html.parser`` 去标签，**不引入 bs4**。
"""

from __future__ import annotations

import logging
from html.parser import HTMLParser
from pathlib import Path

from . import DEFAULT_MAX_FILE_BYTES, ParsedBlock, register

log = logging.getLogger(__name__)

# 纯文本直读的扩展名
PLAIN_EXTS = [".txt", ".py", ".json", ".yaml", ".yml"]
# 需要先去标签的扩展名
HTML_EXTS = [".html"]

# script / style 内容不属于正文，去标签时整段丢弃
_SKIP_TAGS = {"script", "style"}


class _TextExtractor(HTMLParser):
    """标准库去标签器：收集正文文本，跳过 script/style。"""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:  # noqa: ANN001
        if tag.lower() in _SKIP_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in _SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if self._skip_depth:
            return
        if data.strip():
            self._parts.append(data.strip())

    def get_text(self) -> str:
        return "\n".join(self._parts)


def _strip_html(raw: str) -> str:
    """去掉 html 标签，返回纯正文；解析失败时回落原文。"""
    parser = _TextExtractor()
    try:
        parser.feed(raw)
        parser.close()
    except Exception as exc:  # noqa: BLE001 - 畸形 html 不应让整个文件失败
        log.debug("html 去标签失败，回落原文 (%s: %s)", type(exc).__name__, exc)
        return raw
    return parser.get_text()


def parse(path: Path) -> list[ParsedBlock]:
    """读取纯文本文件，返回单个 block。"""
    p = Path(path)
    ext = p.suffix.lower()

    with open(p, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read(DEFAULT_MAX_FILE_BYTES)

    if ext in HTML_EXTS:
        content = _strip_html(content)

    if not content.strip():
        return []

    return [{"text": content, "file_page": None, "section": "", "ext": ext}]


register(PLAIN_EXTS + HTML_EXTS, parse)
