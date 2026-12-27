"""磁盘型 SQLite FTS5 BM25 检索器（常驻内存 < 50MB，替代全量 pickle 加载）。

动机：
  rank_bm25.BM25Okapi 的磁盘 pickle（multidisc_kb 约 364MB 压缩）反序列化后
  会占 3–4GB Python 对象；docs_*.pkl.zst 再占约 1GB。API 进程实测 5.04GB，
  与「服务器 1GB / 本机 2GB」目标冲突。

方案：
  - 首次由 Qdrant scroll 流式建库，写入 SQLite FTS5 倒排索引 + 文档表；
  - 查询时只打开 SQLite（page cache 默认 4MB），FTS5 用 bm25() 排序，
    仅取 top_k*N 条时回表读正文；
  - 专名（ReAct / Self-RAG / fact_check / RRF 等）以原子 token 入索引，
    规避 jieba 拆词与 ReactOS / factorial / mod_rewrite 同形噪声。

接口与 BM25Retriever 兼容：search(query, top_k) -> list[dict]，每项带
doc_id / content / source / page / metadata / similarity。
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
from pathlib import Path
from typing import Iterable

import jieba

from src.retrieval import term_protection

log = logging.getLogger(__name__)

DEFAULT_STOPWORDS = frozenset(
    "的 了 和 是 在 我 有 就 不 人 都 一 一个 上 也 很 到 说 要 去 你 会 "
    "着 没有 看 好 自己 这 那 他 她 它 们 这个 那个 什么 怎么 为什么 "
    "哪里 哪个 可以 可 把 让 被 从 向 给 对 跟 与 及 或 但 如果 因为 "
    "所以 虽然 但是 而且 然后 就是 还是 已经 将要 正在 多少 几 "
    "这些 那些 的话 是不是 不会 不能 不要 不是".split()
)

# 额外保护的技术专名：以原子 token 入索引，避免被 jieba 拆开
ATOMIC_TERMS = (
    "ReAct",
    "Self-RAG",
    "fact_check",
    "RRF",
    "BM25",
    "GraphRAG",
    "HyDE",
    "RAG",
    "vector",
    "embedding",
    "rerank",
)

_FTS_TOKENIZE = "unicode61 separators ''"
_CACHE_SIZE_KB = int(os.getenv("DEEP_RAG_FTS5_CACHE_KB", "4096"))


def _escape_fts(token: str) -> str:
    return '"' + token.replace('"', '""') + '"'


def _atomic_tokens(text: str) -> set[str]:
    found = set()
    low = text.lower()
    for term in ATOMIC_TERMS:
        if term.lower() in low:
            found.add(term.lower())
            # 同时保留原大小写形态，便于 ReAct 与 react 区分
            if term in text:
                found.add(term)
    return found


def tokenize(text: str, stopwords: frozenset[str] = DEFAULT_STOPWORDS) -> list[str]:
    """jieba 分词 + 停用词过滤 + 技术专名原子 token。"""
    tokens = [
        t.strip()
        for t in jieba.cut(text or "")
        if t.strip() and t.strip() not in stopwords
    ]
    low_seen = {t.lower() for t in tokens}
    atomic = [t for t in _atomic_tokens(text or "") if t.lower() not in low_seen]
    out = tokens + atomic
    return out[:2000]  # 单块 token 上限，避免超长文档拖慢建库


def query_phrases(query: str) -> list[str]:
    """从查询中抽取精确短语（专名 + 英文词组 + 中文连续片段）。

    用途：FTS5 的 OR 查询会让高频词（"检索"/"模型"/"如何"）压过
    "文本信息检索"/"Fact Check"/"事实查证" 这类真正定题的短语。
    """
    q = query or ""
    out: list[str] = []
    seen: set[str] = set()

    def add(s: str) -> None:
        s = s.strip()
        if len(s) >= 3 and s.lower() not in seen:
            seen.add(s.lower())
            out.append(s)

    for t in term_protection.query_terms(q):
        add(t)
    # 英文/数字词组（含空格、下划线、连字符），如 "Fact Check"
    for m in re.finditer(r"[A-Za-z0-9][A-Za-z0-9_ -]{2,40}[A-Za-z0-9]", q):
        add(m.group(0))
    # 中文连续片段（≥3 字），如 "文本信息检索"、"事实查证"
    for m in re.finditer(r"[\u4e00-\u9fff]{3,}", q):
        add(m.group(0))
    return out[:8]


def build_query_match(query: str) -> str:
    """构造 FTS5 MATCH 表达式：OR 召回 + 专名原子短语优先。

    FTS5 的 bm25() 天然按 IDF 加权，罕见专名（fact_check / RRF）会显著高于
    高频虚词；再用 OR 保证广度，不因缺某个词而整条漏召。
    """
    tokens = tokenize(query)
    if not tokens:
        return ""
    # 去重保序，控制表达式长度
    seen: set[str] = set()
    uniq = []
    for t in tokens:
        k = t.lower()
        if k not in seen:
            seen.add(k)
            uniq.append(t)
    return " OR ".join(_escape_fts(t) for t in uniq[:64])


class FTS5BM25Retriever:
    """基于磁盘 SQLite FTS5 的低内存 BM25 检索器。"""

    def __init__(self, path: str | Path):
        self.path = str(path)
        if not os.path.isfile(self.path):
            raise FileNotFoundError(self.path)
        self._local = threading.local()

    def _conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, timeout=10)
            conn.execute(f"PRAGMA cache_size = -{_CACHE_SIZE_KB}")
            conn.execute("PRAGMA temp_store = FILE")
            self._local.conn = conn
        return conn

    def close(self) -> None:
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            self._local.conn = None

    def count(self) -> int:
        try:
            return int(self._conn().execute("SELECT COUNT(*) FROM docs").fetchone()[0])
        except sqlite3.Error:
            return 0

    def _match_rows(self, match: str, limit: int) -> list[tuple]:
        if not match:
            return []
        try:
            return (
                self._conn()
                .execute(
                    """
                SELECT d.rowid, d.doc_id, d.source, d.page, d.content, d.metadata, bm25(fts) AS score
                FROM fts
                JOIN docs d ON d.rowid = fts.rowid
                WHERE fts MATCH ?
                ORDER BY score ASC
                LIMIT ?
                """,
                    (match, limit),
                )
                .fetchall()
            )
        except sqlite3.OperationalError as e:
            log.warning("FTS5 查询失败: %s | match=%s", e, match[:200])
            return []

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        match = build_query_match(query)
        if not match:
            return []
        boosting = term_protection.enabled()
        boost = float(os.getenv("TERM_PROTECTION_BOOST", "0.12"))
        q_terms = term_protection.query_terms(query) if boosting else []

        rows = self._match_rows(match, max(top_k * 6, 80))
        # 精确专名优先通道：OR 查询里高频中文词（"检索"/"排序"）会压过
        # 稀有专名（ReAct / fact_check / RRF），先按专名原子 token 取一遍，
        # 再用原文边界正则确认真命中，置于融合队列最前。
        exact_rows = []
        if q_terms:
            exact_expr = " OR ".join(_escape_fts(t.lower()) for t in q_terms)
            for row in self._match_rows(exact_expr, max(top_k * 4, 120)):
                content = row[4] or ""
                hits = term_protection.matched_terms(query, content)
                if hits:
                    exact_rows.append((row, hits))

        if not rows and not exact_rows:
            return []

        # 精确短语通道：定题短语（"文本信息检索"/"Fact Check"）优先于通用词 OR
        phrase_rows: list[tuple] = []
        if boosting:
            for phrase in query_phrases(query)[:4]:
                if phrase.lower() in {t.lower() for t in q_terms}:
                    continue  # 专名已走更高优先级通道
                ptoks = tokenize(phrase)
                if not ptoks:
                    continue
                phrase_expr = '"' + " ".join(ptoks) + '"'
                for row in self._match_rows(phrase_expr, max(top_k * 3, 60)):
                    if phrase.lower() in (row[4] or "").lower():
                        phrase_rows.append(row)
                if len(phrase_rows) >= 60:
                    break

        seen: set[str] = set()
        scored = []
        # 精确专名通道给固定排序优先级，避免被通用词刷掉
        for rank, (row, hits) in enumerate(exact_rows):
            rowid, doc_id, source, page, content, metadata_json, score = row
            if doc_id in seen:
                continue
            seen.add(doc_id)
            base = -float(score)
            final = 1000.0 - rank + boost * len(hits) * max(base, 1.0)
            scored.append(
                (final, base, hits, rowid, doc_id, source, page, content, metadata_json)
            )
        for rank, row in enumerate(phrase_rows):
            rowid, doc_id, source, page, content, metadata_json, score = row
            if doc_id in seen:
                continue
            seen.add(doc_id)
            base = -float(score)
            final = 500.0 - rank + base * 0.01
            scored.append(
                (
                    final,
                    base,
                    term_protection.matched_terms(query, content),
                    rowid,
                    doc_id,
                    source,
                    page,
                    content,
                    metadata_json,
                )
            )
        for row in rows:
            rowid, doc_id, source, page, content, metadata_json, score = row
            if doc_id in seen:
                continue
            seen.add(doc_id)
            base = -float(score)
            exact = term_protection.matched_terms(query, content) if boosting else []
            final = base + boost * len(exact) * max(base, 1.0)
            scored.append(
                (
                    final,
                    base,
                    exact,
                    rowid,
                    doc_id,
                    source,
                    page,
                    content,
                    metadata_json,
                )
            )

        scored.sort(key=lambda x: -x[0])
        top = scored[:top_k]
        max_s = max((x[0] for x in top), default=1.0) or 1.0
        min_s = min((x[0] for x in top), default=0.0)
        span = max_s - min_s

        results = []
        for (
            final,
            base,
            exact,
            rowid,
            doc_id,
            source,
            page,
            content,
            metadata_json,
        ) in top:
            try:
                meta = json.loads(metadata_json) if metadata_json else {}
            except ValueError:
                meta = {}
            meta["fts5_exact_terms"] = exact
            if q_terms:
                meta["fts5_query_terms"] = q_terms
            results.append(
                {
                    "doc_id": doc_id,
                    "content": content or "",
                    "source": source or "",
                    "page": page or 0,
                    "metadata": meta,
                    "_bm25_score": base,
                    "similarity": (
                        round((final - min_s) / span, 6) if span > 1e-9 else 1.0
                    ),
                }
            )
        return results


def build_from_docs(
    docs: Iterable[dict], path: str | Path, batch_size: int = 5000
) -> int:
    """流式建库：只保留单个 batch 在内存，返回入库文档数。"""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".sqlite3.tmp")
    if tmp.exists():
        tmp.unlink()

    conn = sqlite3.connect(str(tmp))
    conn.execute("PRAGMA journal_mode = OFF")
    conn.execute("PRAGMA synchronous = OFF")
    conn.execute("PRAGMA temp_store = FILE")
    conn.execute("PRAGMA cache_size = -8192")
    conn.execute(
        'CREATE VIRTUAL TABLE fts USING fts5(tokens, doc_id UNINDEXED, tokenize="%s")'
        % _FTS_TOKENIZE
    )
    conn.execute(
        "CREATE TABLE docs (rowid INTEGER PRIMARY KEY, doc_id TEXT UNIQUE, source TEXT, page INTEGER, content TEXT, metadata TEXT)"
    )

    n = 0
    batch = []
    for doc in docs:
        doc_id = str(doc.get("doc_id") or "")
        if not doc_id:
            continue
        content = doc.get("content") or doc.get("text") or ""
        meta = doc.get("metadata") or {}
        if isinstance(meta, dict):
            meta_json = json.dumps(meta, ensure_ascii=False)
        else:
            meta_json = str(meta)
        batch.append(
            (
                " ".join(tokenize(content)),
                doc_id,
                str(doc.get("source") or ""),
                int(doc.get("page") or 0),
                content,
                meta_json,
            )
        )
        if len(batch) >= batch_size:
            _flush(conn, batch)
            n += len(batch)
            batch.clear()
    if batch:
        _flush(conn, batch)
        n += len(batch)

    conn.commit()
    conn.execute("PRAGMA optimize")
    conn.close()
    os.replace(tmp, target)
    log.info("FTS5 建库完成: %s (%d docs)", target, n)
    return n


def _flush(conn: sqlite3.Connection, batch: list[tuple]) -> None:
    rowids = []
    for tokens, doc_id, source, page, content, meta_json in batch:
        conn.execute("INSERT INTO fts(tokens, doc_id) VALUES (?, ?)", (tokens, doc_id))
        rowids.append(conn.execute("SELECT last_insert_rowid()").fetchone()[0])
    conn.executemany(
        "INSERT INTO docs(rowid, doc_id, source, page, content, metadata) VALUES (?,?,?,?,?,?)",
        [(rid, *rec[1:]) for rid, rec in zip(rowids, batch)],
    )
    conn.commit()


def self_test() -> None:
    import tempfile

    docs = [
        {
            "doc_id": "d1",
            "content": "ReAct 与函数调用的关系：Reasoning and Acting 交替执行",
            "source": "ai/ReAct.md",
        },
        {
            "doc_id": "d2",
            "content": "Haskell function call 运算优先级",
            "source": "化学\\wiki2\\Haskell.md",
        },
        {
            "doc_id": "d3",
            "content": "Self-RAG 的 fact_check 判断是否重写；RRF 融合 BM25 与向量检索",
            "source": "ai/self_rag.md",
        },
        {
            "doc_id": "d4",
            "content": "const fact_9 = factorial(9) 与 Apache mod_rewrite",
            "source": "数学\\wiki2\\J语言.md",
        },
    ]
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "test.sqlite3"
        build_from_docs(docs, p, batch_size=2)
        r = FTS5BM25Retriever(p)
        assert r.count() == 4
        h1 = r.search("ReAct 与函数调用是什么关系？", top_k=4)
        assert h1 and h1[0]["doc_id"] == "d1", [x["doc_id"] for x in h1]
        h2 = r.search("Self-RAG 的 fact_check 如何判断是否需要重写？", top_k=4)
        assert h2 and h2[0]["doc_id"] == "d3", [x["doc_id"] for x in h2]
        h3 = r.search("RRF 融合排序如何结合关键词与语义检索？", top_k=4)
        assert h3 and h3[0]["doc_id"] == "d3", [x["doc_id"] for x in h3]
        r.close()
    print("FTS5_BM25_SELFTEST=PASS")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    self_test()
