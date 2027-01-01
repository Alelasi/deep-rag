"""引用提取：把「文件名是否出现在答案里」的脆弱判定换成 ``[n]`` 编号标记映射。

背景
----
旧实现（``src/agents/generator.py`` 主路径 + 缓存命中路径）用::

    if src and (src in answer or f"第{page}块" in answer):

判定引用。但系统提示词要求 LLM 输出的是 ``[1] [2]`` 数字标记，答案里通常**不会**原样出现
文件名，导致 ``citations`` 绝大多数情况为空；偶尔命中时又可能是答案里提到了别的同名文件（误报）。

本模块把三件事收口成纯函数：

1. :func:`format_context_with_markers` — 构造带 ``[1] [2]`` 编号的上下文串 + 编号→doc 映射表；
2. :func:`extract_markers`            — 从答案里稳健解析 ``[n]`` 标记（排除 markdown 链接/代码/脚注）；
3. :func:`extract_citations`          — 按 ``marker | filename | hybrid`` 三种模式产出 ``Citation``。

依赖约束
--------
只 import 标准库 + ``src.state`` + ``src.retrieval.chunk_schema``（后两者均 try/except 回落），
保持零重依赖、可脱离 LLM / 向量库单测。
"""

from __future__ import annotations

import difflib
import re
from typing import Any, Callable, Optional

try:  # src.state 只提供 TypedDict，缺失时回落到普通 dict
    from src.state import Citation
except Exception:  # pragma: no cover - 仅在 state 不可导入时触发
    Citation = dict  # type: ignore[assignment,misc]

try:
    from src.retrieval.chunk_schema import display_locator, read_meta
except Exception:  # pragma: no cover - chunk_schema 缺失时的等价降级实现

    def read_meta(doc: Any, key: str, default: Any = None) -> Any:  # type: ignore[misc]
        if not isinstance(doc, dict):
            return default
        if key in doc and doc[key] is not None:
            return doc[key]
        meta = doc.get("metadata")
        if isinstance(meta, dict) and meta.get(key) is not None:
            return meta[key]
        return default

    def display_locator(doc: Any) -> str:  # type: ignore[misc]
        page = read_meta(doc, "file_page") or read_meta(doc, "page")
        try:
            n = int(page)
        except (TypeError, ValueError):
            return ""
        return f"第{n}块" if n > 0 else ""


__all__ = [
    "CITATION_TEXT_CHARS",
    "DEFAULT_MAX_CHARS",
    "DEFAULT_MAX_DOCS",
    "VALID_MODES",
    "extract_citations",
    "extract_markers",
    "format_context_with_markers",
    "split_compressed_by_marker",
]

# 单条 Citation.text 摘要长度（与旧实现的 content[:200] 保持一致）
CITATION_TEXT_CHARS = 200
# 单篇文档进入 prompt 的字符预算（旧实现 content[:400]）
DEFAULT_MAX_CHARS = 400
# 进入 prompt 的文档篇数（旧实现硬编码 top-2）
DEFAULT_MAX_DOCS = 2

VALID_MODES = ("marker", "filename", "hybrid")

# ``[1]`` / ``[1,3]`` / ``[1，3]``（中文逗号）；后面紧跟 "(" 的是 markdown 链接，用负向前瞻排除
_MARKER_RE = re.compile(r"\[(\d+(?:\s*[,，]\s*\d+)*)\](?!\()")
# ``` 围栏代码块（含语言标注），以及 ~~~ 围栏
_FENCE_RE = re.compile(r"(?s)(?:```.*?```|~~~.*?~~~)")
# 行内代码 `arr[0]`
_INLINE_CODE_RE = re.compile(r"`[^`\n]*`")
# 脚注 ``[^1]`` / 脚注定义 ``[^note]:``
_FOOTNOTE_RE = re.compile(r"\[\^[^\]]*\]")
# 压缩器输出的 ``[文档N] 正文`` 行
_COMPRESSED_LINE_RE = re.compile(r"^\s*\[文档(\d+)\]\s*(.*)$")


def _doc_content(doc: Any) -> str:
    """取文档正文：``content`` 优先，回落 ``text``，再回落空串。"""
    if not isinstance(doc, dict):
        return ""
    value = doc.get("content") or doc.get("text") or ""
    return value if isinstance(value, str) else str(value)


def _doc_source(doc: Any) -> str:
    src = read_meta(doc, "source", "") or ""
    return str(src)


def _doc_score(doc: Any) -> float:
    """相关度：``relevance_score`` 优先（打分后的），回落原始 ``score``。"""
    for key in ("relevance_score", "score"):
        raw = read_meta(doc, key, None)
        if raw is None:
            continue
        try:
            return float(raw)
        except (TypeError, ValueError):
            continue
    return 0.0


def _locator(doc: Any) -> str:
    """展示用定位串，chunk_schema 取不到时手工回落 ``第N块``。"""
    text = ""
    try:
        text = display_locator(doc) or ""
    except Exception:
        text = ""
    if text:
        return text
    page = read_meta(doc, "page", "")
    return f"第{page}块" if page not in ("", None) else ""


_SNIPPET_TOKEN_RE = re.compile(r"[一-鿿]{2,}|[A-Za-z0-9_.-]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[。！？.!?\n])\s*")

try:
    import zhconv as _zhconv  # type: ignore[import-untyped]
except Exception:
    _zhconv = None


def to_simp(text: str) -> str:
    """将文本转为简体用于匹配评分（保留原文输出；未装 zhconv 时回退原文）。"""
    if _zhconv is None or not text:
        return text
    try:
        return _zhconv.convert(text, "zh-cn")
    except Exception:
        return text


_to_simp = to_simp


def locate_best_snippet(
    claim: str,
    doc_text: str,
    max_chars: int = CITATION_TEXT_CHARS,
) -> tuple[str, int, int, float]:
    """在源文档中定位与答案陈述最匹配的片段及字符起止下标。"""
    text = str(doc_text or "")
    if not text:
        return "", 0, 0, 0.0
    claim_clean = re.sub(r"\[[\d,\s，]+\]", " ", str(claim or "")).strip()
    if not claim_clean:
        clip = text[:max_chars]
        return clip, 0, len(clip), 0.0

    claim_simp = _to_simp(claim_clean)
    claim_tokens = set(_SNIPPET_TOKEN_RE.findall(claim_simp.lower()))
    best_score = -1.0
    best_span = (0, min(len(text), max_chars))
    cursor = 0
    for seg in _SENTENCE_SPLIT_RE.split(text):
        if not seg:
            continue
        start = text.find(seg, cursor)
        if start < 0:
            start = cursor
        end = start + len(seg)
        cursor = end
        seg_s = seg.strip()
        if len(seg_s) < 4:
            continue
        seg_simp = _to_simp(seg_s)
        seg_tokens = set(_SNIPPET_TOKEN_RE.findall(seg_simp.lower()))
        overlap = (
            (len(claim_tokens & seg_tokens) / len(claim_tokens))
            if claim_tokens
            else 0.0
        )
        seq_ratio = difflib.SequenceMatcher(
            None, claim_simp[:120], seg_simp[:160]
        ).ratio()
        score = 0.65 * overlap + 0.35 * seq_ratio
        if score > best_score:
            best_score = score
            best_span = (start, end)

    if best_score < 0.12:
        clip = text[:max_chars]
        return clip, 0, len(clip), round(max(0.0, best_score), 3)

    s_idx, e_idx = best_span
    snippet = text[s_idx : min(e_idx, s_idx + max_chars)].strip()
    return (
        snippet or text[:max_chars],
        s_idx,
        min(e_idx, s_idx + len(snippet)),
        round(best_score, 3),
    )


def _claim_for_marker(answer: str, marker_num: int) -> str:
    """提取答案中包含 ``[marker_num]`` 标记的句子上下文用于定位原文。"""
    pat = re.compile(rf"\[[^\]]*\b{marker_num}\b[^\]]*\]")
    matched = [
        seg.strip()
        for seg in _SENTENCE_SPLIT_RE.split(answer or "")
        if seg.strip() and pat.search(seg)
    ]
    return " ".join(matched) if matched else (answer or "")[:240]


def _opt_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return round(float(val), 4)
    except (TypeError, ValueError):
        return None


def _make_citation(doc: Any, index: int, method: str, claim: str = "") -> "Citation":
    """把一篇文档 + 命中方式打包成 ``Citation``（附原生片段定位起止位置与检索透明分数）。"""
    page = read_meta(doc, "page", "")
    doc_id = read_meta(doc, "doc_id", "") or read_meta(doc, "id", "") or ""
    raw_content = _doc_content(doc)
    snippet, char_start, char_end, match_score = locate_best_snippet(
        claim, raw_content, CITATION_TEXT_CHARS
    )
    cite: Citation = Citation(  # type: ignore[call-arg]
        text=snippet,
        source=_doc_source(doc) or "未知",
        page=page,
        index=index,
        doc_id=str(doc_id),
        score=_doc_score(doc),
        method=method,
        char_start=char_start,
        char_end=char_end,
        match_score=match_score,
    )
    vec_score = _opt_float(
        read_meta(doc, "vector_score", None)
        or read_meta(doc, "_score", None)
        or read_meta(doc, "similarity", None)
    )
    if vec_score is not None:
        cite["vector_score"] = vec_score
    bm25_score = _opt_float(
        read_meta(doc, "bm25_score", None) or read_meta(doc, "_bm25_score", None)
    )
    if bm25_score is not None:
        cite["bm25_score"] = bm25_score
    rrf_score = _opt_float(read_meta(doc, "rrf_score", None))
    if rrf_score is not None:
        cite["rrf_score"] = rrf_score
    rerank_score = _opt_float(read_meta(doc, "rerank_score", None))
    if rerank_score is not None:
        cite["rerank_score"] = rerank_score
    heading = str(
        read_meta(doc, "heading_path", "") or read_meta(doc, "section", "") or ""
    ).strip()
    if heading:
        cite["heading_path"] = heading
    file_page = read_meta(doc, "file_page", None)
    if isinstance(file_page, int) and file_page > 0:
        cite["file_page"] = file_page
    collapsed = read_meta(doc, "source_collapsed_count", 0)
    if isinstance(collapsed, int) and collapsed > 0:
        cite["source_collapsed_count"] = collapsed
    if read_meta(doc, "bib_penalized", False):
        cite["bib_penalized"] = True
    matched_paths = read_meta(doc, "matched_paths", None)
    if isinstance(matched_paths, list) and matched_paths:
        cite["matched_paths"] = [str(p) for p in matched_paths]
    return cite


def split_compressed_by_marker(text: str) -> dict[int, str]:
    """把 ``PromptCompressor`` 的输出按 ``[文档N]`` 前缀归并成 ``{N: 正文}``。

    压缩器（``src/llm/prompt_compressor.py``）逐句输出 ``[文档3] 句子。``，
    这里还原成「每篇文档一段正文」，供 :func:`format_context_with_markers` 复用，
    从而**保留已有的压缩优化**，只把编号与映射表的构造收口到本模块。
    解析不出任何 ``[文档N]`` 行时返回空 dict，由调用方回落原始截断。
    """
    buckets: dict[int, list[str]] = {}
    if not text:
        return {}
    for line in str(text).splitlines():
        m = _COMPRESSED_LINE_RE.match(line)
        if not m:
            continue
        idx = int(m.group(1))
        body = m.group(2).strip()
        if body:
            buckets.setdefault(idx, []).append(body)
    return {k: " ".join(v) for k, v in buckets.items()}


def format_context_with_markers(
    source_docs: list[dict],
    *,
    max_docs: int = DEFAULT_MAX_DOCS,
    max_chars: int = DEFAULT_MAX_CHARS,
    contents: Optional[dict[int, str]] = None,
    content_fn: Optional[Callable[[dict, int], str]] = None,
) -> tuple[str, list[dict]]:
    """构造带 ``[1] [2]`` 编号的上下文串，同时返回编号→doc 的有序映射表。

    每篇文档在上下文里的头部形如::

        [1] 来源: notes.md, 第3块

    Args:
        source_docs: 已按需排序的文档列表（None / 非 dict 元素会被剔除）。
        max_docs: 最多编号几篇（对应 ``config.GEN_CONTEXT_DOC_K``）。
        max_chars: 单篇正文字符预算。
        contents: 可选的「1-based 编号 → 预处理正文」映射（如压缩器输出），命中则优先使用。
        content_fn: 可选的正文提取回调 ``fn(doc, index) -> str``，优先级低于 ``contents``。

    Returns:
        ``(context_text, numbered_docs)``；``numbered_docs[i]`` 对应标记 ``[i+1]``。
    """
    docs = [d for d in (source_docs or []) if isinstance(d, dict)]
    if max_docs is not None and max_docs >= 0:
        docs = docs[:max_docs]
    if not docs:
        return "", []

    parts: list[str] = []
    for i, doc in enumerate(docs, 1):
        body = ""
        if contents:
            body = (contents.get(i) or "").strip()
        if not body and content_fn is not None:
            try:
                body = (content_fn(doc, i) or "").strip()
            except Exception:
                body = ""
        if not body:
            body = _doc_content(doc)
        body = body[:max_chars]

        locator = _locator(doc)
        header = f"[{i}] 来源: {_doc_source(doc) or '未知'}"
        if locator:
            header += f", {locator}"
        parts.append(f"{header}\n内容:\n{body}\n")

    return "\n---\n".join(parts), docs


def extract_markers(answer: str) -> list[int]:
    """解析答案里的引用标记，返回去重后的升序编号列表。

    支持 ``[1]``、``[1,3]``、``[1，3]``（中文逗号）、``[1][2]`` 等形态。

    显式排除三类误伤：

    - markdown 链接 ``[1](http://x)``  —— 靠 ``(?!\\()`` 负向前瞻；
    - 代码里的数组下标 ``arr[0]``      —— 先剔除围栏代码块与行内代码，且 ``0`` 非法编号会被过滤；
    - 脚注 ``[^1]``                    —— 先整体剔除脚注片段。

    超出 ``numbered_docs`` 范围的编号（如 ``[99]``）**不在此处过滤**，由调用方按映射表长度裁剪。
    """
    if not answer or not isinstance(answer, str):
        return []

    cleaned = _FENCE_RE.sub(" ", answer)
    cleaned = _INLINE_CODE_RE.sub(" ", cleaned)
    cleaned = _FOOTNOTE_RE.sub(" ", cleaned)

    found: set[int] = set()
    for group in _MARKER_RE.findall(cleaned):
        for piece in re.split(r"[,，]", group):
            piece = piece.strip()
            if not piece.isdigit():
                continue
            n = int(piece)
            if n > 0:  # [0] 不是合法引用编号（常见于数组下标）
                found.add(n)
    return sorted(found)


def _citations_by_marker(answer: str, numbered_docs: list[dict]) -> list["Citation"]:
    """按 ``[n]`` 标记映射并锚定原文句子片段；越界编号直接丢弃。"""
    citations: list["Citation"] = []
    total = len(numbered_docs)
    for n in extract_markers(answer):
        if 1 <= n <= total:
            claim = _claim_for_marker(answer, n)
            citations.append(
                _make_citation(numbered_docs[n - 1], n, "marker", claim=claim)
            )
    return citations


def _citations_by_filename(answer: str, numbered_docs: list[dict]) -> list["Citation"]:
    """旧逻辑：文件名或定位串原样出现在答案里即算命中（向后兼容，精度低）。"""
    citations: list["Citation"] = []
    for i, doc in enumerate(numbered_docs, 1):
        src = _doc_source(doc)
        locator = _locator(doc)
        hit = bool(src and src in answer) or bool(locator and locator in answer)
        if hit:
            citations.append(_make_citation(doc, i, "filename"))
    return citations


def _citations_fallback(numbered_docs: list[dict]) -> list["Citation"]:
    """兜底：取相关度最高的一篇，标 ``method='fallback'`` 让调用方能识别低置信度。"""
    if not numbered_docs:
        return []
    best_i, best_doc = 1, numbered_docs[0]
    best_score = _doc_score(best_doc)
    for i, doc in enumerate(numbered_docs, 1):
        score = _doc_score(doc)
        if score > best_score:
            best_i, best_doc, best_score = i, doc, score
    return [_make_citation(best_doc, best_i, "fallback")]


def extract_citations(
    answer: str,
    numbered_docs: list[dict],
    *,
    mode: str = "hybrid",
    allow_fallback: bool = True,
) -> list["Citation"]:
    """从答案中提取引用。

    三种模式：

    - ``marker``   : 只用 ``[n]`` 标记映射（精度最高，LLM 不打标记则为空）；
    - ``filename`` : 只用旧的文件名出现判定（保持向后兼容）；
    - ``hybrid``   : 先 marker，为空回落 filename，仍为空且 ``allow_fallback=True`` 时取 top-1 兜底（``method='fallback'``）。

    ``allow_fallback=False`` 可在拒答或低置信路径禁止强贴无关文档。
    """
    if not numbered_docs:
        return []
    answer_text = answer if isinstance(answer, str) else str(answer or "")
    docs = [d for d in numbered_docs if isinstance(d, dict)]
    if not docs:
        return []

    normalized = (mode or "hybrid").strip().lower()
    if normalized not in VALID_MODES:
        normalized = "hybrid"

    if normalized == "marker":
        return _citations_by_marker(answer_text, docs)
    if normalized == "filename":
        return _citations_by_filename(answer_text, docs)

    citations = _citations_by_marker(answer_text, docs)
    if not citations:
        citations = _citations_by_filename(answer_text, docs)
    if not citations and allow_fallback:
        citations = _citations_fallback(docs)
    return citations
