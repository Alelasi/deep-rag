"""检索结果源过滤 — 去掉易污染答案的路径

典型脏源：
- chat_history.json（历史错误答案被再次检索）
- 构建/缓存/日志类文件
"""

from __future__ import annotations

from typing import Any, List

# 路径子串命中则丢弃（小写比较）
DENY_SOURCE_SUBSTR = (
    "chat_history.json",
    "test_results",
    "evaluation_reports",
    "__pycache__",
    ".venv",
    "node_modules",
    "build_kb",
    "htmlcov",
    "pytest_cache",
)


def source_of(doc: Any) -> str:
    """从一条检索结果里取出它的来源路径，dict 和对象两种形态都兼容。

    三级兜底：顶层 source → metadata.source → 对象属性 source。
    之所以要这么绕，是因为不同检索后端返回的结构不统一（有的把 source 放在
    metadata 里，有的直接给具名属性），这里做一次归一化供下游统一判断。
    """
    if isinstance(doc, dict):
        meta = doc.get("metadata") or {}
        return str(doc.get("source") or meta.get("source") or "")
    return str(getattr(doc, "source", "") or "")


def is_denied_source(source: str) -> bool:
    """判断来源路径是否命中脏源黑名单（子串匹配，不区分大小写）。

    先把反斜杠统一成斜杠，否则 Windows 路径（a\\b\\chat_history.json）
    会匹配不上黑名单里的正斜杠写法。
    """
    s = (source or "").replace("\\", "/").lower()
    return any(x in s for x in DENY_SOURCE_SUBSTR)


def filter_docs(docs: List[Any]) -> List[Any]:
    """过滤脏源；若全被滤掉则退回原列表避免空检索。

    这里的「全滤掉就退回原列表」是一个**有意的取舍，也有已知代价**：
    宁可让答案带上概率性的脏源，也不让检索直接空掉导致无法回答。
    代价是黑名单在极端情况下会失效。若将来要收紧，应改成"全部命中时只保留
    非 chat_history 的条目"，而不是简单退回。
    """
    if not docs:
        return docs
    kept = [d for d in docs if not is_denied_source(source_of(d))]
    return kept if kept else docs


def prefer_exact_type_stack(question: str, docs: List[Any]) -> List[Any]:
    """MBTI 类型堆栈问题：把含「TYPE: Ni-Te-...」明确行的文档提到前面。"""
    import re

    if not docs or not question:
        return docs
    m = re.search(r"\b([IE][NS][TF][JP])\b", question, re.I)
    if not m:
        return docs
    code = m.group(1).upper()
    # 匹配 INTJ: Ni-Te-Fi-Se 或 INTJ的...Ni-Te-Fi-Se
    pat = re.compile(
        rf"{code}\s*[:：]\s*[A-Z]{{2}}\s*-\s*[A-Z]{{2}}\s*-\s*[A-Z]{{2}}\s*-\s*[A-Z]{{2}}",
        re.I,
    )
    hit, rest = [], []
    for d in docs:
        content = d.get("content") if isinstance(d, dict) else getattr(d, "content", "")
        content = content or ""
        if pat.search(content) or (
            code in content and "Ni-Te-Fi-Se" in content and code == "INTJ"
        ):
            hit.append(d)
        else:
            rest.append(d)
    return hit + rest if hit else docs


_BIB_HEADING_RE = r"(?:参考文献|引用文献|References|Bibliography|Works\s+Cited)"
_BIB_ENTRY_LINE_RE = r"^\s*(?:\[\d{1,3}\]|\d{1,3}\.)\s+.{8,}"
_BIB_YEAR_OR_DOI_RE = r"(?:19|20)\d{2}|doi\s*:|et\s+al\.|pp\.|vol\.|\[[JMC]\]"


def is_bibliography_chunk(content: str, heading_path: str = "") -> bool:
    """判定片段是否主要为参考文献/引用清单，避免其挤占正文证据位次。"""
    import re

    hp = (heading_path or "").strip()
    if hp and re.search(_BIB_HEADING_RE, hp, re.I):
        return True

    text = (content or "").strip()
    if not text:
        return False
    first_line = text.splitlines()[0].strip()
    if re.match(rf"^(?:#+\s*)?{_BIB_HEADING_RE}\s*[:：]?\s*$", first_line, re.I):
        return True

    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 3:
        return False
    entry_hits = 0
    for ln in lines[:12]:
        if re.match(_BIB_ENTRY_LINE_RE, ln) and re.search(
            _BIB_YEAR_OR_DOI_RE, ln, re.I
        ):
            entry_hits += 1
    return entry_hits >= 3


def apply_source_diversification(
    docs: List[Any],
    max_per_source: int = 2,
    bib_penalty: float = 0.08,
) -> List[Any]:
    """对检索结果执行参考文献降权（-0.08）与单源折叠上限（默认每源最多 2 块）。

    不修改原始文档列表，返回浅拷贝后的有序列表并在 metadata 中记录：
    - ``bib_penalized=True``：命中参考文献降权
    - ``source_collapsed_count=N``：同源被折叠的额外片段数（仅 N > 0 时写入）
    """
    if not docs:
        return docs

    ranked: list[tuple[int, float, dict]] = []
    any_bib = False
    for idx, raw in enumerate(docs):
        doc = (
            dict(raw)
            if isinstance(raw, dict)
            else {"content": getattr(raw, "content", ""), "source": source_of(raw)}
        )
        meta = dict(doc.get("metadata") or {})
        content = str(doc.get("content") or doc.get("text") or "")
        heading_path = str(meta.get("heading_path") or doc.get("heading_path") or "")

        base_score = float(
            meta.get("rrf_score")
            if meta.get("rrf_score") is not None
            else (
                doc.get("relevance_score")
                if doc.get("relevance_score") is not None
                else (meta.get("vector_score") or doc.get("score") or 0.0)
            )
        )
        if is_bibliography_chunk(content, heading_path):
            any_bib = True
            meta["bib_penalized"] = True
            meta["bib_penalty"] = bib_penalty
            eff_score = base_score - bib_penalty
            if meta.get("rrf_score") is not None:
                meta["rrf_score"] = round(
                    max(0.0, float(meta["rrf_score"]) - bib_penalty), 6
                )
        else:
            eff_score = base_score

        doc["metadata"] = meta
        ranked.append((idx, eff_score, doc))

    if any_bib:
        ranked.sort(key=lambda item: (-item[1], item[0]))

    ordered = [item[2] for item in ranked]
    if max_per_source <= 0:
        return ordered

    counts: dict[str, int] = {}
    for d in ordered:
        src = source_of(d).strip()
        if src and src.lower() != "unknown":
            counts[src] = counts.get(src, 0) + 1

    kept: List[Any] = []
    seen_per_src: dict[str, int] = {}
    for d in ordered:
        src = source_of(d).strip()
        if not src or src.lower() == "unknown":
            kept.append(d)
            continue
        cur = seen_per_src.get(src, 0)
        if cur >= max_per_source:
            continue
        seen_per_src[src] = cur + 1
        collapsed = counts.get(src, 0) - max_per_source
        if collapsed > 0:
            meta = dict(d.get("metadata") or {})
            meta["source_collapsed_count"] = collapsed
            d["metadata"] = meta
        kept.append(d)

    return kept


def _doc_token_set(doc: Any) -> set[str]:
    """抽取文档词/二元组集合，用于零依赖 MMR 相似度计算。"""
    import re

    content = (
        str(doc.get("content") or doc.get("text") or "")
        if isinstance(doc, dict)
        else str(getattr(doc, "content", "") or "")
    )
    text = content.lower()
    tokens: set[str] = set()
    # 英文/数字词
    tokens.update(re.findall(r"[a-z0-9_]{2,}", text))
    # 中文字符二元组（无 jieba 依赖也能稳定估算语义/字面重合）
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        if len(seg) == 1:
            tokens.add(seg)
        else:
            for i in range(len(seg) - 1):
                tokens.add(seg[i : i + 2])
    return tokens


def apply_mmr(
    docs: List[Any],
    top_k: int | None = None,
    lambda_mult: float = 0.7,
) -> List[Any]:
    """零依赖 Jaccard MMR 重排（借鉴 kotaemon/WeKnora 去冗余思路）。

    在不引入 NumPy/向量矩阵的前提下，利用候选片段的词/二元组集合计算最大 Jaccard 相似度，
    按 ``lambda * rel_norm - (1 - lambda) * max_sim`` 贪心选出兼具相关性与多样性的子集。
    """
    if not docs or len(docs) <= 1:
        return list(docs or [])
    k = len(docs) if top_k is None or top_k <= 0 else min(int(top_k), len(docs))
    lam = max(0.0, min(1.0, float(lambda_mult)))

    # 归一化相关性分：若外部无显式分值，则按原始位次倒数兜底
    raw_scores: list[float] = []
    for idx, d in enumerate(docs):
        if isinstance(d, dict):
            meta = d.get("metadata") or {}
            sc = (
                meta.get("rrf_score")
                if meta.get("rrf_score") is not None
                else d.get("relevance_score", d.get("_score", d.get("score")))
            )
        else:
            sc = getattr(d, "score", None)
        raw_scores.append(float(sc) if sc is not None else 1.0 / (idx + 1))

    max_s = max(raw_scores)
    min_s = min(raw_scores)
    if max_s > 1e-9 and min_s >= 0.0:
        # 非负分数采用比例归一化，避免少量样本下最低分被硬压成 0 导致去冗余失效
        rel_scores = [s / max_s for s in raw_scores]
    else:
        span = max_s - min_s
        if span > 1e-9:
            rel_scores = [(s - min_s) / span for s in raw_scores]
        else:
            rel_scores = [1.0 - idx / max(len(docs), 1) for idx in range(len(docs))]

    token_sets = [_doc_token_set(d) for d in docs]
    selected: list[int] = []
    remaining = list(range(len(docs)))

    while remaining and len(selected) < k:
        best_idx = remaining[0]
        best_val = -1e9
        for i in remaining:
            if not selected:
                mmr_val = rel_scores[i]
            else:
                ti = token_sets[i]
                max_sim = 0.0
                if ti:
                    for j in selected:
                        tj = token_sets[j]
                        if not tj:
                            continue
                        union_len = len(ti | tj)
                        if union_len:
                            sim = len(ti & tj) / union_len
                            if sim > max_sim:
                                max_sim = sim
                mmr_val = lam * rel_scores[i] - (1.0 - lam) * max_sim
            if mmr_val > best_val:
                best_val = mmr_val
                best_idx = i
        selected.append(best_idx)
        remaining.remove(best_idx)

    return [docs[i] for i in selected]
