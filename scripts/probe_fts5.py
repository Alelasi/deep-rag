"""探针：检查 FTS5 命中与语料中专名分布。"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from src.retrieval import term_protection
from src.retrieval.cache import fts5_path
from src.retrieval.fts5_bm25 import FTS5BM25Retriever, build_query_match

QS = [
    ("BM25 和向量检索各自擅长什么？", ["BM25"]),
    ("ReAct 与函数调用是什么关系？", ["ReAct"]),
    ("Self-RAG 的 fact_check 如何判断是否需要重写？", ["Self-RAG", "fact_check"]),
    ("RRF 融合排序如何结合关键词与语义检索？", ["RRF"]),
    ("GraphRAG 相比普通向量检索有什么优势？", ["GraphRAG"]),
]

r = FTS5BM25Retriever(fts5_path("multidisc_kb"))
print("docs=", r.count())
conn = r._conn()
for term in ("ReAct", "Self-RAG", "fact_check", "RRF", "BM25", "GraphRAG"):
    pat = term_protection._PATTERNS[term]
    n_like = conn.execute(
        "SELECT COUNT(*) FROM docs WHERE content LIKE ?", ("%" + term + "%",)
    ).fetchone()[0]
    n_exact = sum(
        1 for (c,) in conn.execute("SELECT content FROM docs") if pat.search(c or "")
    )
    print(f"corpus_exact[{term}] LIKE={n_like} EXACT={n_exact}")

for q, anchors in QS:
    match = build_query_match(q)
    hits = r.search(q, top_k=10)
    exact = [
        sum(
            term_protection._PATTERNS[t].search(h["content"]) is not None
            for t in anchors
        )
        for h in hits
    ]
    print("\nQ:", q, "| match:", match[:160])
    for i, h in enumerate(hits[:6]):
        print(
            f"  {i}: {h['doc_id']} score={h['_bm25_score']:.2f} exact={exact[i]} src={h['source']} txt={h['content'][:90]!r}"
        )
r.close()
