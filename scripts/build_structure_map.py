"""生成项目文件结构图 + 索引（只读扫描，写新文档，不改源码）。

输出 docs/STRUCTURE_MAP.md：目录树（带文件数/行数）+ 关键文件索引表。
排除 .venv / .git / __pycache__ / temp / review_packages。

用法：python scripts/build_structure_map.py
"""
import pathlib
from datetime import date

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP = {".venv", ".git", "__pycache__", "temp", "review_packages", ".pytest_cache", "htmlcov", ".ruff_cache"}


def walk(root: pathlib.Path, prefix: str = "") -> list:
    lines = []
    try:
        entries = sorted(root.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
    except OSError:
        return lines
    entries = [e for e in entries if e.name not in SKIP and not e.name.startswith(".")]
    for i, e in enumerate(entries):
        last = i == len(entries) - 1
        branch = "└── " if last else "├── "
        if e.is_dir():
            n_py = len([p for p in e.rglob("*.py") if not any(s in str(p) for s in SKIP)])
            n_md = len([p for p in e.rglob("*.md") if not any(s in str(p) for s in SKIP)])
            lines.append(f"{prefix}{branch}{e.name}/  ({n_py} py, {n_md} md)")
            lines.extend(walk(e, prefix + ("    " if last else "│   ")))
        else:
            try:
                n = len(e.read_text(encoding="utf-8", errors="ignore").splitlines()) if e.suffix in (".py", ".md", ".json", ".txt", ".toml", ".yml", ".yaml") else "-"
            except OSError:
                n = "?"
            lines.append(f"{prefix}{branch}{e.name}  [{n}行]")
    return lines


def main():
    tree = [f"# deep-rag 项目结构图（{date.today().isoformat()}）", "", "", "```", "deep-rag/",]
    tree.extend(walk(ROOT))
    tree += ["```", ""]

    # 关键文件索引
    key_files = [
        ("README.md", "项目门面：指标口径、指标审计表、Known Limitations"),
        ("src/graph.py", "LangGraph 状态机 / 9 节点管线定义"),
        ("src/pipeline/build.py", "管线构建与节点装配"),
        ("src/retrieval/hybrid.py", "混合检索（向量+BM25+RRF）"),
        ("src/retrieval/fusion.py", "RRF 融合权威实现"),
        ("src/retrieval/reranker.py", "Cross-Encoder 精排"),
        ("src/evaluation/ragas_evaluator.py", "离线四指标启发式实现"),
        ("src/evaluation/metrics.py", "检索/生成指标"),
        ("src/evaluation/llm_judge.py", "LLM judge"),
        ("src/observability/tracer.py", "Langfuse 追踪 + console 降级"),
        ("evaluation/run_e2e_20.py", "e2e 20 题主路径评测"),
        ("evaluation/run_multidim_eval.py", "多学科评测（口径定义处）"),
        ("evaluation/METRIC_AUDIT.md", "四指标公式文档化"),
        ("evaluation/README.md", "评测文件索引"),
        ("docs/审计真相表_P0.md", "当前可引用口径唯一真相源"),
        ("docs/index.md", "文档索引"),
        ("scripts/measure_comment_coverage.py", "注释率测量"),
        ("scripts/build_review_packages.py", "审查分包生成"),
    ]
    tree += ["", "## 关键文件索引", "", "| 文件 | 用途 |", "|---|---|"]
    for f, desc in key_files:
        exists = "✅" if (ROOT / f).exists() else "❌缺失"
        tree.append(f"| {f} {exists} | {desc} |")
    tree += ["", f"结构图由 `python scripts/build_structure_map.py` 生成，排除 .venv/.git/temp/review_packages 等。", ""]

    out = ROOT / "docs" / "STRUCTURE_MAP.md"
    out.write_text("\n".join(tree), encoding="utf-8")
    print(f"structure map -> {out} ({len(tree)} lines)")


if __name__ == "__main__":
    main()
