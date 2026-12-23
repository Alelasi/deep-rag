# -*- coding: utf-8 -*-
"""评测门禁：读评测报告，与阈值比对，给退出码（0 过 / 1 不过）。

用法：
    python scripts/check_eval_gate.py                    # 用最近一份 e2e_20 报告
    python scripts/check_eval_gate.py --file <报告.md>   # 指定报告
    python scripts/check_eval_gate.py --threshold 0.90   # 改阈值（默认 0.90）

为什么是"读报告"而不是"跑评测"：
    跑评测要走真实链路（需 Qdrant＋重排模型）。门禁的用途是"改完代码后确认没有退化"，
    读**最近一次运行的报告**即可；要跑新报告请先用 evaluation/run_e2e_20.py。
"""
import argparse
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
REPORTS = REPO / "evaluation" / "reports"


def latest_e2e_report() -> Path | None:
    """取 reports/ 下最新的 e2e_20 报告（按文件名日期 + mtime 兜底）。"""
    cands = sorted(
        REPORTS.glob("e2e_20*.md"), key=lambda p: (p.name, p.stat().st_mtime)
    )
    return cands[-1] if cands else None


def parse_hit_rate(text: str) -> float | None:
    """从报告正文解析命中率，如 '命中：**19/20**（95.0%）'。"""
    m = re.search(r"命中[：:]\s*\**\s*(\d+)\s*/\s*(\d+)", text)
    if m:
        return int(m.group(1)) / int(m.group(2))
    m = re.search(r"(\d+(?:\.\d+)?)\s*%", text)
    return float(m.group(1)) / 100 if m else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=str, default=None, help="指定报告路径")
    ap.add_argument(
        "--threshold", type=float, default=0.90, help="通过阈值（默认 0.90）"
    )
    ap.add_argument(
        "--require-disclaimer",
        action="store_true",
        help="缺少「启发式」或「RAGAS」口径声明时以非零退出码阻断",
    )
    args = ap.parse_args()

    path = Path(args.file) if args.file else latest_e2e_report()
    if not path or not path.exists():
        print(
            "[gate] ✗ 未找到 e2e_20 报告——先跑 evaluation/run_e2e_20.py",
            file=sys.stderr,
        )
        return 1

    # 自动选中的报告是"按文件名排序取最后一份"的启发式结果，未必是参照跑。
    # 同一套题在不同环境下分数差极大（Qdrant 没起时 1/20，配齐后 19/20），
    # 所以 CI 里必须用 --file 显式指定；不带 --file 只用于本机快速自查。
    if not args.file:
        print(f"[gate] ⚠ 未指定 --file，自动选中 {path.name}（启发式，不保证是参照跑）")

    text = path.read_text(encoding="utf-8", errors="ignore")
    rate = parse_hit_rate(text)
    if rate is None:
        print(f"[gate] ✗ 无法从 {path.name} 解析命中率", file=sys.stderr)
        return 1

    ok = rate >= args.threshold
    mark = "✓" if ok else "✗"
    print(f"[gate] {mark} {path.name} 命中率 {rate:.1%}（阈值 {args.threshold:.0%}）")

    # 口径提醒：报告自带的口径声明必须在，否则只算"格式不合规"
    # 措辞兼容：报告里写的是「启发式关键词命中，非官方 RAGAS」，不是「离线启发式」
    if "启发式" not in text and "RAGAS" not in text:
        print(
            "[gate] ⚠ 报告缺少口径声明（应含「启发式」或「RAGAS」字样）——请检查报告来源"
        )
        if args.require_disclaimer:
            return 1
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
