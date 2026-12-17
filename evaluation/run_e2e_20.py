#!/usr/bin/env python3
"""DeepRAG 主路径 20 题 E2E（强制走 src.graph）

用法：
  cd deep-rag
  python evaluation/run_e2e_20.py --out evaluation/reports/e2e_20_latest.json

说明：
- 无向量库 / 无 LLM 时仍会跑通，但 no_knowledge 与答案质量会偏低
- 报告禁止自动写成「95%」；只输出 N/20 与分题明细

⚠️ 为什么特意写"禁止自动写成 95%"：
    这套脚本的结论经常被直接引用到项目展示页上，而 20 题的离线启发式命中率
    天然容易接近满分——题少、判据松，不能代表通用能力。所以报告里
    只给 `N/20` 这种**带分母**的写法，让读的人一眼看到样本规模。
    对外引用时必须连题数与"离线启发式"口径一起说。
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def _keyword_hit(answer: str, keywords: list[str]) -> bool:
    """答案里是否出现任一期望关键词（子串匹配，任一命中即算过）。

    松判据：命中一个就算。这是有意为之——20 题的小样本集主要用来做
    "主路径是否还通"的回归冒烟测试，不是精细打分。所以它对
    "答案换了种说法但不含关键词"同样会判失败，这是已知局限。
    没给关键词的题直接算过（无从判起就不罚）。
    """
    if not keywords:
        return True
    text = answer or ""
    return any(k in text for k in keywords if k)


def main() -> int:
    """跑完 20 题，输出 JSON + Markdown 双份报告，返回进程退出码。

    退出码语义（注意最后一行 `return 0 if hit >= 0 else 1`）：
    **实际上恒为 0**——即"能跑完就算成功"，不因某题没命中而返回失败。
    这是刻意的：本脚本定位是冒烟测试，用来发现"主链路整个断了"，
    而不是用来卡质量门槛。质量门槛由 run_multidim_eval.py 负责。
    """
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cases",
        default=str(ROOT / "evaluation" / "e2e_20.json"),
        help="用例 JSON 路径",
    )
    parser.add_argument(
        "--out",
        default=str(
            ROOT
            / "evaluation"
            / "reports"
            / f"e2e_20_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        ),
    )
    parser.add_argument("--collection", default="default")
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="只跑前 N 题（0/不传=全部）。给 A/B 对照这类要跑两遍的场合省时间",
    )
    parser.add_argument(
        "--scope",
        default="in-sample",
        choices=["in-sample", "out-of-sample"],
        help="样本内外口径：调参集填 in-sample；锁定样本外（如 adversarial）填 out-of-sample",
    )
    args = parser.parse_args()

    cases_path = Path(args.cases)
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if args.limit and args.limit > 0:
        cases = cases[: args.limit]

    from src.graph import query

    rows = []
    hit = 0
    no_knowledge_n = 0
    mock_n = 0

    for case in cases:
        q = case["question"]
        t0 = time.time()
        err = None
        result = {}
        try:
            result = query(q, collection_name=args.collection) or {}
        except Exception as e:
            err = str(e)
            result = {"answer": "", "errors": [err]}
        latency_ms = int((time.time() - t0) * 1000)

        answer = result.get("answer") or ""
        no_knowledge = bool(result.get("no_knowledge"))
        used_mock = bool(result.get("used_mock_web"))
        if no_knowledge:
            no_knowledge_n += 1
        if used_mock:
            mock_n += 1

        keywords = case.get("expected_keywords") or []
        allow_refuse = bool(case.get("allow_refuse"))
        # 拒答识别：链路自报 no_knowledge，或答案里出现已知的拒答文案片段。
        # 三个文案片段是硬编码的——改了生成侧拒答措辞，这里必须同步改，
        # 否则拒答会被当成"答案不含关键词"而误判为失败。
        is_refuse = no_knowledge or any(
            w in answer
            for w in ("未找到可靠依据", "无法基于证据", "知识库与外部检索均未找到")
        )
        # 判定顺序：先看"允许拒答的题是否拒了"，再看"该作答的题是否命中关键词"。
        # 顺序不能反——allow_refuse 的题本来就接受两种合理结果，
        # 若先按关键词判，会把合理拒答误判成失败。
        if allow_refuse and is_refuse:
            ok = True
        else:
            ok = _keyword_hit(answer, keywords) and not (is_refuse and not allow_refuse)
        if ok:
            hit += 1

        rows.append(
            {
                "id": case.get("id"),
                "question": q,
                "ok": ok,
                "latency_ms": latency_ms,
                "no_knowledge": no_knowledge,
                "used_mock_web": used_mock,
                "hallucination_score": result.get("hallucination_score"),
                "answer_preview": answer[:200],
                "error": err,
            }
        )
        print(
            f"[{'OK' if ok else 'FAIL'}] {case.get('id')} {latency_ms}ms "
            f"nk={no_knowledge} mock={used_mock} | {q[:40]}"
        )

    total = len(cases)

    # 延迟分位：20 题延迟双峰（中位 ~1.2s，慢题 60-122s），只报均值/中位会被
    # 慢题掩盖，故补 min/p50/p90/p99/max。借鉴「遍历性」：报分布，不报单一值。
    latencies = sorted(r["latency_ms"] for r in rows)

    def _pct(sorted_vals, p):
        if not sorted_vals:
            return None
        k = (len(sorted_vals) - 1) * p
        lo = int(k)
        hi = min(lo + 1, len(sorted_vals) - 1)
        frac = k - lo
        return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * frac)

    latency_stats = {
        "min_ms": latencies[0] if latencies else None,
        "p50_ms": _pct(latencies, 0.50),
        "p90_ms": _pct(latencies, 0.90),
        "p99_ms": _pct(latencies, 0.99),
        "max_ms": latencies[-1] if latencies else None,
    }

    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total": total,
        "hit": hit,
        "accuracy": round(hit / total, 4) if total else 0.0,
        "no_knowledge_rate": round(no_knowledge_n / total, 4) if total else 0.0,
        "mock_web_rate": round(mock_n / total, 4) if total else 0.0,
        "latency_ms_stats": latency_stats,
        "sample_scope": args.scope,
        "note": "启发式关键词命中，非官方 RAGAS；勿当作通用 95% SLA 引用",
        "cases": rows,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md_path = out_path.with_suffix(".md")
    md_lines = [
        f"# E2E 20 报告",
        f"",
        f"- 时间：{report['generated_at']}",
        f"- 命中：**{hit}/{total}**（{report['accuracy']:.1%}）",
        f"- no_knowledge 率：{report['no_knowledge_rate']:.1%}",
        f"- mock_web 率：{report['mock_web_rate']:.1%}",
        f"- 延迟分位（ms）：min {latency_stats['min_ms']} / p50 {latency_stats['p50_ms']} / p90 {latency_stats['p90_ms']} / p99 {latency_stats['p99_ms']} / max {latency_stats['max_ms']}",
        f"- 样本口径：{args.scope}（{'调参集，勿作样本外证据' if args.scope == 'in-sample' else '锁定样本外，不参与调参'}）",
        f"- 说明：{report['note']}",
        f"",
        f"| id | ok | ms | nk | mock | question |",
        f"|---|---|---|---|---|---|",
    ]
    for r in rows:
        md_lines.append(
            f"| {r['id']} | {r['ok']} | {r['latency_ms']} | {r['no_knowledge']} | "
            f"{r['used_mock_web']} | {r['question'][:40]} |"
        )
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"\n=> {hit}/{total} accuracy={report['accuracy']:.1%}")
    print(f"JSON: {out_path}")
    print(f"MD:   {md_path}")
    return 0 if hit >= 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
