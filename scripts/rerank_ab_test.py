# -*- coding: utf-8 -*-
"""重排 A/B 对照：同一批题跑两遍（ENABLE_RERANKER=false / true），对比命中率与耗时。

为什么单独一个脚本：
    `check_eval_gate.py` 只读现成报告；重排的"开/关差异"必须**真跑两遍**才拿得到。
    108 号审查报告 §7.2b 把它列为面试追问项，本脚本是它的可执行形态。

用法：
    python scripts/rerank_ab_test.py                # 默认跑 10 题
    python scripts/rerank_ab_test.py --limit 5      # 跑 5 题（更快）
    python scripts/rerank_ab_test.py --dry-run      # 只检查环境、不真跑

前置条件（脚本会自检，缺哪项告诉你怎么补）：
    1) Qdrant 在 127.0.0.1:6333 可连
    2) 重排模型已缓存（HF cache 里有 bge-reranker-*），或配了 SiliconCloud API key

结果落在 evaluation/reports/ 下，两份报告的文件名带 rerank_off / rerank_on 后缀。
"""
import argparse
import json
import os
import socket
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PY = sys.executable
RUNNER = REPO / "evaluation" / "run_e2e_20.py"


def qdrant_alive(host: str = "127.0.0.1", port: int = 6333, timeout: float = 2.0) -> bool:
    """探一下 Qdrant 端口通不通（不引入客户端依赖）。"""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def reranker_cached() -> bool:
    """看 HF cache 里有没有重排模型（**只在本地 CPU 模式下才需要**）。"""
    hub = Path.home() / ".cache" / "huggingface" / "hub"
    if not hub.exists():
        return False
    return any("reranker" in p.name.lower() for p in hub.iterdir())


def reranker_env_ready() -> tuple[bool, str]:
    """判断重排能不能真跑起来，并说明**走哪条路**。

    重排有两条路（见 src/retrieval/reranker.py 文件头）：
      · API 模式：有 SILICONFLOW_API_KEY 就走这条，~200ms，不占显存、无需下载模型
      · 本地模式：没 key 才回落到 CPU + HF 缓存的 CrossEncoder
    只看"模型有没有缓存"会误报——API 模式下根本没这个需求。
    """
    key = os.getenv("SILICONFLOW_API_KEY", "").strip()
    if not key:
        # 本脚本自己不加载 .env（真正跑评测的子进程才会，由 src/config.py 的
        # load_dotenv 负责）。这里直接读一眼 .env，否则会把"有 key"误报成"没 key"。
        env_file = REPO / ".env"
        if env_file.exists():
            for line in env_file.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.strip().startswith("SILICONFLOW_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip('"').strip("'")
                    break
    if key:
        return True, "API 模式（SiliconCloud bge-reranker-v2-m3，无需本地模型）"
    if reranker_cached():
        return True, "本地模式（HF 缓存的 CrossEncoder）"
    return False, "两条路都不通：既无 SILICONFLOW_API_KEY，HF cache 里也没有重排模型"


def run_once(enable: bool, limit: int, tag: str) -> dict:
    """跑一遍并回传简化结果。"""
    env = dict(os.environ)
    # 注意：**不能用 ENABLE_RERANKER 传值**——src/config.py 顶部是
    # `load_dotenv(override=True)`（故意的，防 shell 空的 HTTPS_PROXY 顶掉 .env 代理配置），
    # 它会让 .env 反过来压过进程环境变量，导致两轮都按 .env 的值跑、得到"零差异"的假结论。
    # 所以走专用键 DEEP_RAG_FORCE_RERANKER——.env 里没有它，override 不会碰。
    env["DEEP_RAG_FORCE_RERANKER"] = "on" if enable else "off"
    env["RERANK_AB_TAG"] = tag
    # 显式指定报告路径：run_e2e_20.py 默认用**时间戳**命名，两轮会写出两个
    # 名字毫不相干的文件，事后对照还得靠猜。固定成 *_rerank_off / *_rerank_on 更省事。
    out = REPO / "evaluation" / "reports" / f"e2e_20_{tag}.json"
    print(f"\n[ab] 运行 DEEP_RAG_FORCE_RERANKER={env['DEEP_RAG_FORCE_RERANKER']}（{tag}）…")
    # encoding 必须显式给 utf-8：Windows 下 text=True 默认按**系统本地编码**（GBK）解码，
    # 而跑分器输出的是 UTF-8 中文 → 子进程读取线程直接抛 UnicodeDecodeError。
    # errors="replace" 是第二道保险：万一混进非法字节，宁可变问号也不要整轮崩掉。
    proc = subprocess.run(
        [PY, str(RUNNER), "--limit", str(limit), "--out", str(out)],
        cwd=str(REPO), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=3600,
    )
    tail = (proc.stdout or "")[-800:]
    print(tail if tail.strip() else (proc.stderr or "")[-400:])
    return {"tag": tag, "returncode": proc.returncode}


def _read_report(tag: str) -> dict | None:
    """读某一轮的 JSON 报告；缺了或读不动就返回 None（由调用方报错）。"""
    p = REPO / "evaluation" / "reports" / f"e2e_20_{tag}.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=10, help="跑多少题（默认 10）")
    ap.add_argument("--dry-run", action="store_true", help="只做环境自检")
    args = ap.parse_args()

    print("[ab] 环境自检：")
    ok_qdrant = qdrant_alive()
    ok_model, model_how = reranker_env_ready()
    print(f"  Qdrant 127.0.0.1:6333 : {'✓ 可连' if ok_qdrant else '✗ 连不上'}")
    print(f"  重排可用性             : {'✓' if ok_model else '✗'} {model_how}")

    if not ok_qdrant:
        print("\n[ab] ✗ Qdrant 未响应 —— 起服务后重跑（仓库自带二进制，推荐）：")
        print("     ./bin/qdrant.exe                                # v1.12.0，仓库内，无需下载")
        print("     # 或：docker run -p 6333:6333 -v C:/path/to/qdrant_storage:/qdrant/storage qdrant/qdrant")
        return 2
    if not ok_model:
        print("\n[ab] ✗ 重排跑不起来——两轮会跑成同一个结果（假零差异）")
        print("     在 .env 配 SILICONFLOW_API_KEY（走 API 模式，无需下载模型）后重跑")

    if args.dry_run:
        print("\n[ab] dry-run：环境自检完毕，未真跑")
        return 0

    results = []
    for enable, tag in ((False, "rerank_off"), (True, "rerank_on")):
        results.append(run_once(enable, args.limit, tag))

    print("\n[ab] 两轮跑完，对照：")
    for r in results:
        print(f"  {r['tag']:<12} 退出码 {r['returncode']}")

    off = _read_report("rerank_off")
    on = _read_report("rerank_on")
    if not off or not on:
        print("\n[ab] ⚠ 有报告缺失，无法对照——看上面各轮的退出码与报错")
        return 1

    def rate(rep: dict) -> float:
        return rep["hit"] / rep["total"] if rep.get("total") else 0.0

    def med_ms(rep: dict) -> int:
        xs = sorted(c.get("latency_ms") or 0 for c in rep.get("cases", []))
        return xs[len(xs) // 2] if xs else 0

    print(f"\n{'指标':<16}{'关重排':>12}{'开重排':>12}{'差异':>12}")
    print("-" * 54)
    print(f"{'命中率':<16}{rate(off):>11.1%}{rate(on):>12.1%}{rate(on)-rate(off):>+12.1%}")
    print(f"{'命中数':<14}{off['hit']}/{off['total']:>9}{on['hit']}/{on['total']:>9}"
          f"{on['hit']-off['hit']:>+12d}")
    print(f"{'中位延迟(ms)':<13}{med_ms(off):>12}{med_ms(on):>12}"
          f"{med_ms(on)-med_ms(off):>+12d}")

    # 逐题变化：只看"变了"的题——它们才是重排真正起作用的地方
    off_by = {c["id"]: c for c in off.get("cases", [])}
    changed = [
        (c["id"], off_by[c["id"]]["ok"], c["ok"], c["question"][:26])
        for c in on.get("cases", [])
        if c["id"] in off_by and off_by[c["id"]]["ok"] != c["ok"]
    ]
    if changed:
        print("\n逐题变化（重排真正起作用的地方）：")
        for cid, before, after, q in changed:
            print(f"  {cid}  {'✓→✗' if before else '✗→✓'}  {q}")
    else:
        print("\n逐题无变化——两轮结果一致")

    print("\n→ 报告：evaluation/reports/e2e_20_rerank_{off,on}.{json,md}")
    print("→ 这两个数就是面试追问「重排效果怎么样」时要给的答案")
    return 0


if __name__ == "__main__":
    sys.exit(main())
