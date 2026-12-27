"""DeepRAG 精确率/召回率/准确率基准（10 题：5 库内 + 5 库外拒答）。

口径（机验、可复现，证据等级：机验代理指标）：
  - 库内题：precision@k = 引用块命中任一证据锚点的比例；
    term_recall = 锚点被至少一个引用块命中的比例；
    answer_grounded = 锚点出现在最终答案的比例；
    correct = term_recall=1 且 precision@k>=0.5 且 hallucination_score<0.3。
  - 库外题（专名在语料中 0 精确命中）：correct = no_knowledge=True 且 citations=0
    （诚实拒答，不拿同形噪声凑引用）。
"""

from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

IN_CORPUS = [
    ("向量空间模型如何计算文档与查询的相似度？", ["向量空间模型", "余弦"]),
    ("文本信息检索有哪些经典模型？", ["布尔模型", "向量空间模型"]),
    ("倒排索引在信息检索中如何工作？", ["倒排"]),
    ("Haskell 的函数调用运算优先级是什么？", ["Haskell", "函数调用"]),
    ("Fact Check 事实查证在新闻报道中如何应用？", ["Fact Check", "事实查證"]),
]
OUT_CORPUS = [
    ("BM25 和向量检索各自擅长什么？", ["BM25"]),
    ("ReAct 与函数调用是什么关系？", ["ReAct"]),
    ("Self-RAG 的 fact_check 如何判断是否需要重写？", ["Self-RAG", "fact_check"]),
    ("RRF 融合排序如何结合关键词与语义检索？", ["RRF"]),
    ("GraphRAG 相比普通向量检索有什么优势？", ["GraphRAG"]),
]


def _term_present(term: str, text: str) -> bool:
    return bool(
        re.search(
            r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])", text or "", re.I
        )
    )


def _post(url: str, payload: dict, api_key: str = "local") -> dict:
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "X-API-Key": api_key},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _eval_one(
    url: str, collection: str, api_key: str, q: str, anchors: list[str], kind: str
) -> dict:
    t0 = time.time()
    try:
        r = _post(
            url,
            {
                "question": q,
                "collection_name": collection,
                "profile": "balanced",
                "max_retries": 0,
            },
            api_key,
        )
    except Exception as e:
        return {"q": q, "kind": kind, "anchors": anchors, "error": str(e)}
    sec = round(time.time() - t0, 2)
    cites = r.get("citations") or []
    answer = r.get("answer") or ""
    cite_texts = [c.get("text") or "" for c in cites]
    hit_cites = [sum(_term_present(t, txt) for t in anchors) > 0 for txt in cite_texts]
    prec = round(sum(hit_cites) / len(hit_cites), 3) if hit_cites else 0.0
    term_recall = round(
        sum(any(_term_present(t, txt) for txt in cite_texts) for t in anchors)
        / len(anchors),
        3,
    )
    grounded = round(sum(_term_present(t, answer) for t in anchors) / len(anchors), 3)
    hall = r.get("hallucination_score")
    nk = bool(r.get("no_knowledge"))
    if kind == "in_corpus":
        correct = (
            1
            if (
                term_recall == 1.0
                and prec >= 0.5
                and (hall is None or float(hall) < 0.3)
            )
            else 0
        )
    else:
        correct = 1 if (nk and len(cites) == 0) else 0
    return {
        "q": q,
        "kind": kind,
        "anchors": anchors,
        "sec": sec,
        "citations": len(cites),
        "sources": sorted({c.get("source") or "" for c in cites}),
        "precision_at_k": prec,
        "term_recall": term_recall,
        "answer_grounded": grounded,
        "hallucination_score": hall,
        "relevant_count": r.get("relevant_count"),
        "no_knowledge": nk,
        "correct": correct,
        "answer": answer[:1200],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/query")
    ap.add_argument("--collection", default="multidisc_kb")
    ap.add_argument("--out", default="")
    ap.add_argument("--api-key", default="local")
    args = ap.parse_args()

    rows = []
    for q, anchors in IN_CORPUS:
        rows.append(
            _eval_one(args.url, args.collection, args.api_key, q, anchors, "in_corpus")
        )
    for q, anchors in OUT_CORPUS:
        rows.append(
            _eval_one(args.url, args.collection, args.api_key, q, anchors, "out_corpus")
        )

    for i, x in enumerate(rows, 1):
        if "error" in x:
            print(f"{i:>2} FAIL {x['q'][:30]}: {x['error']}")
            continue
        print(
            f"{i:>2} [{x['kind'][:2]}] {x['q'][:28]:<30} sec={x['sec']:>5} cites={x['citations']:>2} "
            f"P@k={x['precision_at_k']:.2f} R={x['term_recall']:.2f} G={x['answer_grounded']:.2f} "
            f"nk={int(x['no_knowledge'])} ok={x['correct']} hall={x['hallucination_score']}"
        )

    inc = [x for x in rows if x.get("kind") == "in_corpus" and "error" not in x]
    outc = [x for x in rows if x.get("kind") == "out_corpus" and "error" not in x]
    summary = {
        "n": len(inc) + len(outc),
        "in_corpus_precision_at_k": round(
            sum(x["precision_at_k"] for x in inc) / max(len(inc), 1), 3
        ),
        "in_corpus_term_recall": round(
            sum(x["term_recall"] for x in inc) / max(len(inc), 1), 3
        ),
        "in_corpus_answer_grounded": round(
            sum(x["answer_grounded"] for x in inc) / max(len(inc), 1), 3
        ),
        "in_corpus_accuracy": round(
            sum(x["correct"] for x in inc) / max(len(inc), 1), 3
        ),
        "out_corpus_refusal_rate": round(
            sum(x["correct"] for x in outc) / max(len(outc), 1), 3
        ),
        "overall_accuracy": round(
            sum(x["correct"] for x in inc + outc) / max(len(inc) + len(outc), 1), 3
        ),
        "mean_sec": round(
            sum(x["sec"] for x in inc + outc) / max(len(inc) + len(outc), 1), 2
        ),
        "total_citations": sum(x["citations"] for x in inc + outc),
        "unique_sources": len({s for x in inc + outc for s in x["sources"]}),
    }
    print("\nSUMMARY", json.dumps(summary, ensure_ascii=False))
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {"summary": summary, "rows": rows}, ensure_ascii=False, indent=2
            ),
            encoding="utf-8",
        )
        print("SAVED", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
