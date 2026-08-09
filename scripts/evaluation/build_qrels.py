#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_qrels.py — 半自动标注 qrels（问题 → 相关文档 ID 集合）

背景
----
全仓此前只有「关键词命中 N/20」式端到端评测，缺乏语料级 recall@k / MRR 所需的
*相关性基准（qrels）*。人工逐条标注 60 题成本太高，本脚本做**低成本半自动标注**：

  1. 从 golden_test_set.json 读出问题与参考答案；
  2. 用「当前检索器」（QdrantHybridRetriever + 注入 BM25，即活路径）取 top-N
     候选池（N=20，比评测 k 更大，避免漏标）；
  3. 用**无 LLM 的客观信号**（参考答案与候选文档的字符级 bigram Jaccard +
     分词 token 召回率，二者取大）打标，超过阈值判为相关；
  4. 输出 scripts/evaluation/qrels.json。

重要：自动标注不是人工金标准。自动条目 method="auto"，人工确认过的 method="manual"，
评测报告会分别统计，绝不把 auto 当金标准使用。

用法
----
  # 自动标注（需 Qdrant 已起、集合已索引）
  python build_qrels.py --collection proj_zhesi --top-n 20 \
      --output scripts/evaluation/qrels.json

  # 导出易读中文 markdown + 可编辑 JSON 供人工过目
  python build_qrels.py --collection proj_zhesi --review

  # 人工改完 qrels.manual.json 后合并
  python build_qrels.py --collection proj_zhesi --merge-manual scripts/evaluation/qrels.manual.json

注意：本脚本只读取集合做检索，不写入任何集合。
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

# 自动标注阈值：参考答案与候选文档的客观重叠超过该值判为相关
DEFAULT_OVERLAP_THRESHOLD = 0.12

# 默认金标准数据集
DEFAULT_GOLDEN = ROOT / "evaluation" / "golden_test_set.json"


# ──────────────────────────────────────────────────────────────────────────
# 纯函数（无 LLM、无 src 依赖，可被单测覆盖）
# ──────────────────────────────────────────────────────────────────────────

def char_bigrams(text: str) -> set:
    """字符级 2-gram 集合（去空白），中文重叠的主要信号。"""
    s = "".join(ch for ch in (text or "") if not ch.isspace())
    if len(s) < 2:
        return set(s)
    return {s[i:i + 2] for i in range(len(s) - 1)}


def tokenize(text: str) -> set:
    """分词（优先 jieba，缺失回落字符 unigram）。仅在本文件运行期使用。"""
    text = text or ""
    try:
        import jieba
        toks = [t for t in jieba.cut(text) if t and not t.isspace()]
        if toks:
            return set(toks)
    except Exception:
        pass
    return {ch for ch in text if not ch.isspace()}


def overlap_score(answer: str, content: str) -> float:
    """参考答案 vs 候选文档的客观重叠度，取值 [0,1]，取两个信号的最大者：

    - token 召回率：answer 的 token 在 content 中出现的比例（面向 answer）；
    - 字符 bigram Jaccard：字符级结构重叠，对中文更稳。

    两者取大，避免单一信号漏判。
    """
    if not answer or not content:
        return 0.0

    a_tok, c_tok = tokenize(answer), tokenize(content)
    token_recall = (len(a_tok & c_tok) / len(a_tok)) if a_tok else 0.0

    a_bg, c_bg = char_bigrams(answer), char_bigrams(content)
    if a_bg and c_bg:
        union = len(a_bg | c_bg)
        bg_jac = (len(a_bg & c_bg) / union) if union else 0.0
    else:
        bg_jac = 0.0

    return max(token_recall, bg_jac)


# ──────────────────────────────────────────────────────────────────────────
# 数据读取
# ──────────────────────────────────────────────────────────────────────────

def load_golden(path: Path) -> list:
    """读取 golden_test_set.json，规整为 {id, query, expected_answer, keywords}。"""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for item in raw:
        q = item.get("query") or item.get("question")
        ans = item.get("expected_answer") or ""
        if not q:
            continue
        out.append({
            "id": item.get("id"),
            "query": q,
            "expected_answer": ans,
            "keywords": item.get("expected_keywords") or [],
        })
    return out


# ──────────────────────────────────────────────────────────────────────────
# 检索器（活路径；仅在运行期 import src）
# ──────────────────────────────────────────────────────────────────────────

def _build_retriever(collection_name: str):
    """构建注入 BM25 的 QdrantHybridRetriever（当前混合检索活路径）。"""
    from src.retrieval.qdrant_indexer import QdrantIndexer
    from src.retrieval.qdrant_hybrid import QdrantHybridRetriever

    indexer = QdrantIndexer(collection_name)
    bm25, bm25_docs = indexer.get_bm25()
    if bm25 is None:
        # 索引进程内未建 BM25 时，从集合现存的 chunk 现建（与 _build_bm25 同口径）
        bm25, bm25_docs = _build_bm25_from_collection(indexer, collection_name)
    bm25_arg = (bm25, bm25_docs) if bm25 is not None else None
    return indexer, QdrantHybridRetriever(indexer, bm25=bm25_arg)


def _build_bm25_from_collection(indexer, collection_name: str):
    """从 Qdrant 现存 chunk 现建 BM25Okapi（必须已有数据）。"""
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
                docs.append({
                    "doc_id": payload.get("doc_id", str(p.id)),
                    "content": content,
                    "source": payload.get("source", ""),
                    "page": payload.get("page", 0),
                    "metadata": payload,
                })
        if offset is None:
            break
    if not docs:
        return None, []
    corpus = [list(jieba.cut(d["content"])) for d in docs]
    return BM25Okapi(corpus), docs


# ──────────────────────────────────────────────────────────────────────────
# 核心：半自动标注
# ──────────────────────────────────────────────────────────────────────────

def auto_label(entry: dict, candidates: list, threshold: float = DEFAULT_OVERLAP_THRESHOLD) -> dict:
    """对单个问题，用客观重叠信号从候选池里挑相关文档。

    Args:
        entry: {id, query, expected_answer, keywords}
        candidates: 检索返回的文档列表（含 doc_id / content）
        threshold: 重叠阈值

    Returns:
        {"query_id", "query", "relevant_doc_ids", "method", "confidence",
         "candidate_count", "scores"}
    """
    scores = {}
    for doc in candidates:
        did = doc.get("doc_id")
        content = doc.get("content") or ""
        if not did:
            continue
        s = overlap_score(entry["expected_answer"], content)
        if s > 0:
            scores[str(did)] = round(s, 4)

    relevant = [did for did, s in scores.items() if s >= threshold]
    # 置信度：相关文档里的平均重叠度（没有则取最高分）
    if relevant:
        confidence = round(sum(scores[d] for d in relevant) / len(relevant), 4)
    elif scores:
        confidence = round(max(scores.values()), 4)
    else:
        confidence = 0.0

    return {
        "query_id": str(entry["id"]),
        "query": entry["query"],
        "relevant_doc_ids": relevant,
        "method": "auto",
        "confidence": confidence,
        "candidate_count": len(candidates),
        "top_scores": dict(sorted(scores.items(), key=lambda x: -x[1])[:5]),
    }


# ──────────────────────────────────────────────────────────────────────────
# 人工修正：review 导出 / merge
# ──────────────────────────────────────────────────────────────────────────

def export_review(qrels: dict, md_path: Path, manual_path: Path) -> None:
    """导出易读中文 markdown（供人工过目）+ 可编辑 JSON（供 --merge-manual）。"""
    lines = [
        "# qrels 人工复核清单",
        "",
        f"- 生成时间：{qrels.get('meta', {}).get('generated_at', '')}",
        f"- 集合：{qrels.get('meta', {}).get('collection', '')}",
        f"- 自动标注阈值：{qrels.get('meta', {}).get('overlap_threshold', '')}",
        "",
        "> 说明：下方为自动标注结果。请在左侧 `qrels.manual.json` 中逐条修订 "
        "`relevant_doc_ids`，改完运行 `--merge-manual qrels.manual.json` 合并。",
        "> 自动条目 method=auto，**不是金标准**，用于相对对比，不可直接当人工真值。",
        "",
        "| query_id | query | 自动相关文档数 | confidence | relevant_doc_ids |",
        "|---|---|---|---|---|",
    ]
    for qid, item in qrels.get("queries", {}).items():
        rel = ", ".join(item.get("relevant_doc_ids", [])) or "（无）"
        lines.append(
            f"| {qid} | {item.get('query', '')[:30]} | "
            f"{len(item.get('relevant_doc_ids', []))} | {item.get('confidence', 0)} | {rel} |"
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")

    # 可编辑 JSON：保留 query/method，relevant_doc_ids 交给人工改
    manual = {
        "meta": {"note": "人工复核：改 relevant_doc_ids 后运行 --merge-manual 合并",
                 "source": str(md_path)},
        "queries": {
            qid: {
                "query": item.get("query", ""),
                "relevant_doc_ids": list(item.get("relevant_doc_ids", [])),
            }
            for qid, item in qrels.get("queries", {}).items()
        },
    }
    manual_path.write_text(json.dumps(manual, ensure_ascii=False, indent=2), encoding="utf-8")


def merge_manual(qrels: dict, manual_path: Path) -> dict:
    """把人工修正结果合并进 qrels：人工条目一律 method='manual'、confidence=1.0。"""
    manual = json.loads(Path(manual_path).read_text(encoding="utf-8"))
    manual_queries = manual.get("queries", {})
    merged = 0
    for qid, item in qrels.get("queries", {}).items():
        if qid in manual_queries:
            item["relevant_doc_ids"] = list(manual_queries[qid].get("relevant_doc_ids", []))
            item["method"] = "manual"
            item["confidence"] = 1.0
            merged += 1
    qrels.setdefault("meta", {})["merged_manual"] = merged
    return qrels


# ──────────────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="半自动标注 qrels 基准")
    ap.add_argument("--collection", required=True, help="已索引的 Qdrant 集合名")
    ap.add_argument("--top-n", type=int, default=20, help="候选池大小（>评测 k）")
    ap.add_argument("--output", default=str(ROOT / "scripts" / "evaluation" / "qrels.json"),
                    help="qrels.json 输出路径")
    ap.add_argument("--data", default=str(DEFAULT_GOLDEN), help="golden_test_set.json 路径")
    ap.add_argument("--threshold", type=float, default=DEFAULT_OVERLAP_THRESHOLD,
                    help="自动标注重叠阈值")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 题（0=全部）")
    ap.add_argument("--review", action="store_true",
                    help="导出易读中文 markdown + 可编辑 JSON 供人工复核")
    ap.add_argument("--merge-manual", default=None,
                    help="合并人工修正 JSON（来自 --review 生成的 qrels.manual.json）")
    args = ap.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"[FAIL] 数据集不存在: {data_path}", file=sys.stderr)
        return 1

    golden = load_golden(data_path)
    if args.limit:
        golden = golden[: args.limit]
    print(f"[INFO] 读取 {len(golden)} 题，来源 {data_path.name}")

    # 载入既有 qrels（用于 merge 模式）
    out_path = Path(args.output)
    qrels: dict = {"meta": {}, "queries": {}}
    if out_path.exists():
        try:
            qrels = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            qrels = {"meta": {}, "queries": {}}

    if args.merge_manual:
        if not qrels.get("queries"):
            print("[FAIL] 合并前请先生成基础 qrels（或已有 qrels.json）", file=sys.stderr)
            return 1
        qrels = merge_manual(qrels, Path(args.merge_manual))
        out_path.write_text(json.dumps(qrels, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[OK] 已合并人工修正 → {out_path}")
        return 0

    # 正常自动标注
    indexer, retriever = _build_retriever(args.collection)
    queries = {}
    for i, entry in enumerate(golden, 1):
        try:
            docs = retriever.retrieve(entry["query"], top_k=args.top_n)
        except Exception as e:
            print(f"[WARN] 检索失败 q={entry['query'][:20]}: {e}")
            docs = []
        labeled = auto_label(entry, docs, threshold=args.threshold)
        queries[labeled["query_id"]] = labeled
        print(f"[{i}/{len(golden)}] {labeled['query'][:24]} "
              f"→ 相关 {len(labeled['relevant_doc_ids'])} 候选 {labeled['candidate_count']} "
              f"conf={labeled['confidence']}")

    qrels = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "collection": args.collection,
            "top_n": args.top_n,
            "overlap_threshold": args.threshold,
            "method": "auto",
            "note": "自动标注非人工金标准；auto 条目仅用于相对对比。",
            "data_source": str(data_path),
        },
        "queries": queries,
    }
    out_path.write_text(json.dumps(qrels, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[OK] 已写出 qrels → {out_path}（{len(queries)} 题）")

    if args.review:
        md_path = out_path.with_suffix(".review.md")
        manual_path = out_path.with_suffix(".manual.json")
        export_review(qrels, md_path, manual_path)
        print(f"[OK] 复核 markdown → {md_path}")
        print(f"[OK] 可编辑 JSON  → {manual_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
