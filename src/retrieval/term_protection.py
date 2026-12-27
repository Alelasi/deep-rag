"""查询专名保护：ReAct / Self-RAG / fact_check / RRF 不被 jieba 拆碎后误召回。

规则：
  - 只当「查询里出现该专名 且 文档正文完整包含该专名」时加权或前置；
  - 短专名用词边界匹配，避免 ReAct 撞 ReactOS、RRF 撞其他缩写；
  - ReAct 区分大小写，防止 JS 库 react / ReactOS 误命中；
  - TERM_PROTECTION=0 可关闭做 A/B；TERM_PROTECTION_STRICT=0 关闭严格前置。
"""

import os
import re

# (专名, 是否忽略大小写, 是否用词边界)
_TERM_SPECS = (
    ("ReAct", False, True),
    ("Self-RAG", True, True),
    ("fact_check", True, True),
    ("RRF", True, True),
    ("BM25", True, True),
    ("GraphRAG", True, True),
)

PROTECTED_TERMS = tuple(t for t, _, _ in _TERM_SPECS)
BOOST = float(os.getenv("TERM_PROTECTION_BOOST", "0.12"))
_STRICT_MIN = int(os.getenv("TERM_PROTECTION_STRICT_MIN", "3"))

_PATTERNS = {
    term: re.compile(
        r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])",
        0 if not ignore_case else re.IGNORECASE,
    )
    for term, ignore_case, use_boundary in _TERM_SPECS
}


def enabled() -> bool:
    return os.getenv("TERM_PROTECTION", "1").strip().lower() not in (
        "0",
        "false",
        "off",
    )


def strict_enabled() -> bool:
    return enabled() and os.getenv(
        "TERM_PROTECTION_STRICT", "1"
    ).strip().lower() not in ("0", "false", "off")


def query_terms(query: str) -> list[str]:
    q = query or ""
    return [t for t in PROTECTED_TERMS if _PATTERNS[t].search(q)]


def matched_terms(query: str, text: str) -> list[str]:
    q_terms = query_terms(query)
    if not q_terms:
        return []
    tl = text or ""
    return [t for t in q_terms if _PATTERNS[t].search(tl)]


def boost_score(query: str, text: str, base: float = 0.0) -> float:
    if not enabled():
        return base
    return base + BOOST * len(matched_terms(query, text))


def strict_priority(
    query: str, ranked: list[tuple], text_fn, min_exact: int = _STRICT_MIN
) -> list[tuple]:
    """把正文完整命中专名的候选前置，其余保留以维持广度。

    ranked: [(doc_id, score, matched), ...]，按 score 降序；
    text_fn: doc_id -> 正文字符串；
    min_exact: 命中专名的候选至少达到该数量才启用严格前置，否则只做软加权。
    """
    if not strict_enabled() or not ranked:
        return ranked
    q_terms = query_terms(query)
    if not q_terms:
        return ranked
    exact, rest = [], []
    for item in ranked:
        did = item[0]
        hits = [t for t in q_terms if _PATTERNS[t].search(text_fn(did) or "")]
        if hits:
            exact.append((item, hits))
        else:
            rest.append(item)
    if len(exact) < min_exact:
        return ranked
    exact.sort(key=lambda x: (-len(x[1]), -x[0][1]))
    return [item for item, _ in exact] + rest
