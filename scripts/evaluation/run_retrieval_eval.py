#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
run_retrieval_eval.py — 纯检索层指标评测（不调 LLM）

计算并输出语料级检索指标：recall@k（k=1,3,5,10）、MRR@10、nDCG@10、hit_rate@k。
—— 这几个是检索领域的标准指标，与 RAGAS 那套（faithfulness 等）衡量的
   不是同一件事：这里只看"该找的文档有没有被排到前面"，不看生成质量。

核心设计
--------
1. **不调 LLM / 不碰 Cerebras 配额**：直接用 src.retrieval 的活路径检索器取 doc_id 排序，
   与 qrels（问题→相关文档集合）比对。
2. **量化本次修复的价值**：同时跑两种配置对比 ——
     - 混合检索（fusion）：正常注入 BM25（修复后）；
     - 纯向量（vector）：强制 bm25=None，复现「BM25 断链导致退化成单路」的回归态。
   二者差值即本次修复带来的检索收益——这也是本脚本的主要用途：
   把"改了一行代码到底有没有用"用量化指标说清楚，而不是靠感觉。
3. 指标函数为**纯函数、零 src 依赖**，位于文件顶部，可被 W3-B 单测直接 import。

用法
----
  python run_retrieval_eval.py --collection proj_zhesi \
      --qrels scripts/evaluation/qrels.json --top-k 10

依赖：Qdrant 已起且集合已索引；qrels 由 build_qrels.py 产出（或人工提供同结构 JSON）。

📌 口径提醒：这里输出的是**检索层**指标（recall/MRR/nDCG），与答案质量
   无关——不调 LLM 正是为了把两个层面分开。引用时必须说清是"检索指标"，
   不要与端到端问答准确率混为一谈。
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

DEFAULT_KS = (1, 3, 5, 10)


# ════════════════════════════════════════════════════════════════════════
# 纯函数指标（stdlib only，可被单测直接 import，无需 src）
# ════════════════════════════════════════════════════════════════════════

def recall_at_k(relevant: set, retrieved: list, k: int) -> float:
    """top-k 内召回的相关文档比例。relevant 为空返回 0.0。"""
    if not relevant:
        return 0.0
    top = retrieved[:k]
    hits = sum(1 for d in top if d in relevant)
    return hits / len(relevant)


def mrr_at_k(relevant: set, retrieved: list, k: int) -> float:
    """MRR：首个相关文档排名倒数的均值（单查询）。无相关返回 0.0。"""
    for i, d in enumerate(retrieved[:k], 1):
        if d in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(relevant: set, retrieved: list, k: int) -> float:
    """nDCG@k，所有相关文档等权 relevance=1。"""
    if not relevant:
        return 0.0
    dcg = 0.0
    for i, d in enumerate(retrieved[:k], 1):
        if d in relevant:
            dcg += 1.0 / math.log2(i + 1)
    ideal = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal + 1))
    return dcg / idcg if idcg > 0 else 0.0


def hit_rate_at_k(relevant: set, retrieved: list, k: int) -> float:
    """hit_rate@k：top-k 是否至少命中一个相关文档（0/1）。"""
    top = retrieved[:k]
    return 1.0 if any(d in relevant for d in top) else 0.0


def evaluate_queries(
    qrels: dict, runs: dict, ks=DEFAULT_KS, top_k_cap: int = 10
) -> dict:
    """对一组 qrels 与多个检索 run 计算聚合指标。

    Args:
        qrels: {query_id: {"relevant_doc_ids": [...], "query": str}}
        runs:  {run_name: {query_id: [doc_id, ...]}}  每个 query 的排序结果
        ks:    要计算的 k 列表
        top_k_cap: 指标统一在 1..top_k_cap 区间计算

    Returns:
        {run_name: {metric: {k or "10": value}, "_per_query": {...}}}
    """
    metric_fns = {
        "recall": recall_at_k,
        "mrr": mrr_at_k,
        "ndcg": ndcg_at_k,
        "hit_rate": hit_rate_at_k,
    }
    # 指标对 k 的敏感度：recall/hit_rate 按 k 出多值；mrr/ndcg 固定在 top_k_cap
    k_dependent = {"recall", "hit_rate"}

    out = {}
    for run_name, run in runs.items():
        agg = {m: {} for m in metric_fns}
        per_query = {}
        for qid, item in qrels.items():
            rel = set(str(x) for x in (item.get("relevant_doc_ids") or []))
            retrieved = [str(x) for x in run.get(qid, [])]
            per_query[qid] = {}
            for m, fn in metric_fns.items():
                if m in k_dependent:
                    for k in ks:
                        agg[m].setdefault(k, []).append(fn(rel, retrieved, k))
                else:
                    # mrr / ndcg 统一在 top_k_cap 上计算
                    val = fn(rel, retrieved, top_k_cap)
                    agg[m].setdefault(top_k_cap, []).append(val)
                    per_query[qid][m] = round(val, 4)
        # 平均
        summary = {}
        for m in metric_fns:
            if m in k_dependent:
                summary[m] = {k: round(sum(v) / len(v), 4) if v else 0.0
                              for k, v in sorted(agg[m].items())}
            else:
                v = agg[m].get(top_k_cap, [])
                summary[m] = round(sum(v) / len(v), 4) if v else 0.0
        out[run_name] = {"summary": summary, "per_query": per_query}
    return out


# ════════════════════════════════════════════════════════════════════════
# 运行期：检索器与评测驱动（仅此处 import src）
# ════════════════════════════════════════════════════════════════════════

def _build_bm25_from_collection(indexer, collection_name: str):
    from rank_bm25 import BM25Okapi
    import jieba

    client = indexer.retriever.client
    docs = []
    offset = None
    while True:
        points, offset = client.scroll(
            collection_name=collection_name, limit=256, offset=offset,
            with_payload=True, with_vectors=False,
        )
        for p in points:
            payload = p.payload or {}
            content = payload.get("content", "")
            if content:
                docs.append({"doc_id": payload.get("doc_id", str(p.id)),
                             "content": content})
        if offset is None:
            break
    if not docs:
        return None, []
    corpus = [list(jieba.cut(d["content"])) for d in docs]
    return BM25Okapi(corpus), docs


def _make_retriever(indexer, collection_name: str, *, use_bm25: bool):
    """构造检索器。use_bm25=True 注入 BM25（修复态）；False 强制 bm25=None（回归态）。"""
    from src.retrieval.qdrant_hybrid import QdrantHybridRetriever

    if use_bm25:
        bm25, bm25_docs = indexer.get_bm25()
        if bm25 is None:
            bm25, bm25_docs = _build_bm25_from_collection(indexer, collection_name)
        bm25_arg = (bm25, bm25_docs) if bm25 is not None else None
        return QdrantHybridRetriever(indexer, bm25=bm25_arg)

    # 复现 BM25 断链回归：注入 None，并清空索引器缓存的 BM25，确保退化为纯向量
    saved = (getattr(indexer, "_bm25", None), getattr(indexer, "_bm25_docs", []))
    indexer._bm25 = None
    indexer._bm25_docs = []
    ret = QdrantHybridRetriever(indexer, bm25=None)
    ret._saved_bm25 = saved  # 评测结束后由调用方还原
    return ret


def _doc_ids_of(docs) -> list:
    ids = []
    for d in docs:
        did = getattr(d, "doc_id", None)
        if did is None and isinstance(d, dict):
            did = d.get("doc_id")
        if did is not None:
            ids.append(str(did))
    return ids


def load_qrels(path: Path) -> dict:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    # 兼容两种结构：{"queries": {...}} 或直接 {query_id: {...}}
    if "queries" in raw and isinstance(raw["queries"], dict):
        return raw["queries"]
    return raw


def _run_one_config(indexer, collection_name: str, qrels: dict,
                    top_k: int, use_bm25: bool, limit: int) -> dict:
    retriever = _make_retriever(indexer, collection_name, use_bm25=use_bm25)
    run: dict = {}
    items = list(qrels.items())
    if limit:
        items = items[:limit]
    for qid, item in items:
        q = item.get("query") or item.get("question") or ""
        try:
            docs = retriever.retrieve(q, top_k=top_k)
        except Exception as e:
            print(f"[WARN] 检索失败 q={q[:20]}: {e}")
            docs = []
        run[qid] = _doc_ids_of(docs)
    # 还原（仅纯向量配置改过 indexer 缓存）
    if not use_bm25 and hasattr(retriever, "_saved_bm25"):
        indexer._bm25, indexer._bm25_docs = retriever._saved_bm25
    return run


def main() -> int:
    ap = argparse.ArgumentParser(description="纯检索层指标评测（recall/MRR/nDCG/hit_rate）")
    ap.add_argument("--collection", required=True, help="已索引的 Qdrant 集合名")
    ap.add_argument("--qrels", required=True, help="qrels.json 路径（build_qrels.py 产出）")
    ap.add_argument("--top-k", type=int, default=10, help="检索与指标计算的上限 k")
    ap.add_argument("--output", default=str(ROOT / "scripts" / "evaluation" / "检索评测结果.json"),
                    help="JSON 结果输出路径")
    ap.add_argument("--report", default=str(ROOT / "scripts" / "evaluation" / "检索评测报告.md"),
                    help="中文 markdown 报告路径")
    ap.add_argument("--limit", type=int, default=0, help="只评测前 N 题（0=全部）")
    args = ap.parse_args()

    qrels_path = Path(args.qrels)
    if not qrels_path.exists():
        print(f"[FAIL] qrels 不存在: {qrels_path}", file=sys.stderr)
        return 1
    qrels = load_qrels(qrels_path)
    print(f"[INFO] 载入 {len(qrels)} 题 qrels，来源 {qrels_path.name}")

    from src.retrieval.qdrant_indexer import QdrantIndexer
    indexer = QdrantIndexer(args.collection)

    # 配置一：混合检索（注入 BM25，修复态）
    fusion_run = _run_one_config(indexer, args.collection, qrels, args.top_k,
                                 use_bm25=True, limit=args.limit)
    # 配置二：纯向量（强制 bm25=None，复现 BM25 断链回归）
    vector_run = _run_one_config(indexer, args.collection, qrels, args.top_k,
                                 use_bm25=False, limit=args.limit)

    results = evaluate_queries(
        qrels, {"fusion_bm25": fusion_run, "vector_only": vector_run},
        ks=DEFAULT_KS, top_k_cap=args.top_k,
    )

    # ── 控制台中文摘要 ──
    print("\n=== 检索评测摘要 ===")
    for run_name in ("fusion_bm25", "vector_only"):
        s = results[run_name]["summary"]
        print(f"\n[{run_name}]")
        for k in DEFAULT_KS:
            print(f"  recall@{k:<2} = {s['recall'].get(k, 0):.3f}   "
                  f"hit_rate@{k:<2} = {s['hit_rate'].get(k, 0):.3f}")
        print(f"  MRR@{args.top_k} = {s['mrr']:.3f}   "
              f"nDCG@{args.top_k} = {s['ndcg']:.3f}")

    # 修复收益（fusion - vector）
    f, v = results["fusion_bm25"]["summary"], results["vector_only"]["summary"]
    delta_recall5 = round(f["recall"].get(5, 0) - v["recall"].get(5, 0), 4)
    print(f"\n[修复收益] recall@5 提升 = {delta_recall5:+.3f} "
          f"(fusion {f['recall'].get(5,0):.3f} vs vector {v['recall'].get(5,0):.3f})")

    # ── JSON 结果 ──
    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "collection": args.collection,
        "top_k": args.top_k,
        "k_list": list(DEFAULT_KS),
        "note": "fusion_bm25=注入BM25的混合检索（修复态）；vector_only=强制bm25=None（回归态）。"
                "auto 标注 qrels 仅用于相对对比，非人工金标准。",
        "results": results,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # ── 中文 markdown 报告 ──
    _write_markdown_report(Path(args.report), payload, results)

    print(f"\nJSON: {out_path}")
    print(f"MD:   {args.report}")
    return 0


def _write_markdown_report(md_path: Path, payload: dict, results: dict) -> None:
    f = results["fusion_bm25"]["summary"]
    v = results["vector_only"]["summary"]
    ks = payload["k_list"]
    L = [
        "# 检索评测报告",
        "",
        f"- 时间：{payload['generated_at']}",
        f"- 集合：`{payload['collection']}`",
        f"- 指标上限 k：{payload['top_k']}",
        f"- 说明：{payload['note']}",
        "",
        "## 两种配置对比",
        "",
        "| 指标 | 混合检索(fusion, 注入BM25) | 纯向量(vector, BM25断链) | 差值 |",
        "|---|---|---|---|",
    ]
    for k in ks:
        fv, vv = f["recall"].get(k, 0), v["recall"].get(k, 0)
        L.append(f"| recall@{k} | {fv:.3f} | {vv:.3f} | {fv-vv:+.3f} |")
    for k in ks:
        fv, vv = f["hit_rate"].get(k, 0), v["hit_rate"].get(k, 0)
        L.append(f"| hit_rate@{k} | {fv:.3f} | {vv:.3f} | {fv-vv:+.3f} |")
    L.append(f"| MRR@{payload['top_k']} | {f['mrr']:.3f} | {v['mrr']:.3f} | {f['mrr']-v['mrr']:+.3f} |")
    L.append(f"| nDCG@{payload['top_k']} | {f['ndcg']:.3f} | {v['ndcg']:.3f} | {f['ndcg']-v['ndcg']:+.3f} |")
    L += [
        "",
        "## 解读",
        "",
        "- **混合检索**为本次 BM25 断链修复后的正确形态，fusion_paths 应同时含 bm25 与 vector。",
        "- **纯向量**复现修复前的回归态（bm25=None），用于量化修复带来的检索收益。",
        "- 若两者差值很小，说明 BM25 在该集合贡献有限；若差值明显，说明修复价值显著。",
        "",
        "> 自动标注 qrels 来自 build_qrels.py（method=auto），为启发式客观信号，**非人工金标准**，",
        "> 仅用于相对对比，不应直接当作绝对准确率引用。",
    ]
    md_path.write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
