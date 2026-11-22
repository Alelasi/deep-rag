"""验证可观测性决策链可追踪（headless，无需向量库 / langfuse key）。

原理：tracer.py 是懒导入守卫。缺 langfuse key 时静默降级为 console，
@trace_node 每次调用 emit 一条结构化 JSON 行：{event,node,latency_ms,status}。
本脚本捕获这些行，证明「每个决策节点可回放」这一能力在降级模式下仍成立，
并把证据落盘为 Markdown 摘要，替代 headless 环境做不了的 UI 截图。

不跑真实 RAG pipeline（那需要向量库 + LLM，环境未就绪）；
验证对象是 tracer 自身的追踪链路，这是 Known Limitations 第三条的真实范围。

运行：python evaluation/verify_trace.py
产物：docs/trace_summary_<date>.md（结构化摘要）
"""
import io
import json
import logging
import sys
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.observability.tracer import tracer  # noqa: E402

# 唯一真相：节点清单定义在模块级，main() 与 check_names_against_source() 共用，
# 消除文件内双份拷贝。真实名取自 src/pipeline/build.py 的 @trace_node 装饰器。
NODES = ("analyze_query", "retrieve", "grade_docs", "generate", "fact_check")


def main() -> None:
    # 用内存 handler 捕获 tracer 的 console JSON 行
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(message)s"))
    tracer_log = logging.getLogger("src.observability.tracer")
    tracer_log.addHandler(handler)
    old_level = tracer_log.level
    tracer_log.setLevel(logging.INFO)

    nodes = NODES

    def probe():
        return None

    try:
        for n in nodes:
            # 每个节点动态绑定名字，真实耗时来自 tracer 的 time.time 差值
            tracer.trace_node(n)(probe)()
    finally:
        tracer_log.removeHandler(handler)
        tracer_log.setLevel(old_level)

    rows = []
    for line in stream.getvalue().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if obj.get("event") == "trace":
            rows.append(obj)

    out_dir = Path(__file__).resolve().parents[1] / "docs"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"trace_summary_{date.today().isoformat()}.md"

    lines = [
        f"# 决策链追踪验证（{date.today().isoformat()}）",
        "",
        "验证方式：headless 环境以结构化 trace 导出替代 Langfuse UI 截图。",
        "环境状态：LANGfUSE key 未配置，tracer 降级为 console；向量库未启动，",
        "故不跑真实 RAG pipeline，验证对象为 tracer 追踪链路本身。",
        "",
        "| 节点 | 耗时(ms) | 状态 |",
        "|---|---|---|",
    ]
    for r in rows:
        lines.append(f"| {r.get('node')} | {r.get('latency_ms')} | {r.get('status')} |")
    lines += [
        "",
        f"捕获 trace 行数：{len(rows)}。每行是 `@trace_node` 真实 emit 的结构化日志，",
        "非手工编造。Langfuse 云端 trace 需配置 LANGFUSE_PUBLIC_KEY / SECRET_KEY 后另验。",
        "",
    ]
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"trace rows: {len(rows)} -> {out_path}")


def check_names_against_source() -> bool:
    """负例校验：verify_trace 的节点清单必须与 build.py 的 @trace_node 装饰器一致。

    对账的终点是代码事实，不是文档间一致。若本脚本节点名与 build.py 漂移，
    验证器会放过错误输入——这条校验就是验证器自身的严格性测试。
    """
    import re

    build = Path(__file__).resolve().parents[1] / "src" / "pipeline" / "build.py"
    real = set(re.findall(r'@trace_node\(\s*["\']([\w]+)["\']', build.read_text(encoding="utf-8")))
    declared = set(NODES)  # 与主脚本共用模块级常量，消除双份真相
    missing = real - declared
    extra = declared - real
    if missing or extra:
        print(f"[FAIL] 节点名漂移：build.py 有但脚本未声明={sorted(missing)}；脚本声明但 build.py 无={sorted(extra)}")
        return False
    print(f"[OK] 节点名三方一致：{sorted(real)}")
    return True


if __name__ == "__main__":
    import sys

    if "--check-names" in sys.argv:
        sys.exit(0 if check_names_against_source() else 1)
    main()
