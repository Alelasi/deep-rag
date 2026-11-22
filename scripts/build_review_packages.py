"""生成跨模型审查用的分包材料（只读源文件，写新文件，不改任何源文件）。

给外部模型（读不到本机文件系统）审 deep-rag 源码用。每包 ≤80KB，
每文件前加 === FILE 头，每行加 L<n>: 行号，便于外部模型给出精确行级反馈。

用法：python scripts/build_review_packages.py
产物：docs/review_packages/package_A*.md / package_B*.md / package_C*.md + MANIFEST.md
审查完成后整个 docs/review_packages/ 归档或删除（防孤儿件）。
"""
import pathlib
from datetime import date

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "review_packages"
MAX_BYTES = 100 * 1024  # 贴近 100KB 上限，减少包数
# Windows 下 write_text 会把 \n 转成 \r\n，落盘字节比内存多约 2%，
# 切块预算留余量，避免落盘后超过 100KB。
BUDGET = int(MAX_BYTES * 0.96)

def _rel(root: pathlib.Path) -> set:
    """收集目录下全部文件的相对路径（正斜杠），排除 .venv / temp / review_packages / __pycache__。"""
    out = set()
    for p in root.rglob("*"):
        if not p.is_file():
            continue
        s = str(p).replace("\\", "/")
        if any(x in s for x in (".venv", "/temp/", "review_packages", "__pycache__", "/.git/")):
            continue
        out.add(p.relative_to(ROOT).as_posix())
    return out


# 全量覆盖，按审查优先级分组（外部审查者点名的先成包）。单包 ≤100KB 自动拆。
# A=门面文档（README/index/METRIC_AUDIT/trace_summary 等活跃文档）
# B=src 评测实现（ragas_evaluator/metrics/llm_judge —— 四指标真实实现，审查者点名要）
# C=src 主链路（graph/pipeline/agents/llm —— 验证 mock 泄漏与拒答常量）
# D=src 其余（retrieval 等）
# E=evaluation/ 评测脚本 + 根目录/examples/hooks
# F=scripts、G=tests、H=历史 docs（低优先级，最后发）
_docs_all = sorted(f for f in _rel(ROOT) if f.endswith(".md"))
_active_docs = [f for f in _docs_all if f in {
    "README.md", "CLAUDE.md", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md",
    "docs/index.md", "evaluation/README.md", "evaluation/METRIC_AUDIT.md",
    "docs/trace_summary_2026-11-22.md", "docs/style_audit_2026-11-22.md",
    "docs/comment_coverage_2026-11-22.md", "docs/STRUCTURE_MAP.md",
    "docs/DIAGNOSTIC_LOGS_2026-11-22.md", "docs/test_results_100.md",
}]
_hist_docs = [f for f in _docs_all if f not in _active_docs]
_src = sorted(f for f in _rel(ROOT / "src") if f.endswith(".py"))
_src_eval = [f for f in _src if f.startswith("src/evaluation/")]
_src_main = [f for f in _src if f.startswith(("src/graph", "src/pipeline", "src/agents", "src/llm", "src/state")) and f not in _src_eval]
_src_rest = [f for f in _src if f not in _src_eval and f not in _src_main]
_py_all = sorted(f for f in _rel(ROOT) if f.endswith(".py"))
_eval_scripts = sorted(f for f in _py_all if f.startswith("evaluation/") or f.startswith("examples/") or f.startswith("hooks/") or "/" not in f)
_scripts = sorted(f for f in _py_all if f.startswith("scripts/") and f not in _eval_scripts)
_tests = sorted(f for f in _py_all if f.startswith("tests/"))

# 用户令「文件太多，40 个以内」：排除 H（历史 docs，审查者裁决保留原貌、价值低）与
# G（tests，审查者持续盲区但非本次审查对象）。保留 A-F，约 35 包。
# 历史文档与测试仍在仓库里，只是不进审查分包。
PACKAGES = {
    "A": _active_docs, "B": _src_eval, "C": _src_main, "D": _src_rest,
    "E": _eval_scripts, "F": _scripts,
}


def render_lines(rel: str, lines: list, start: int) -> str:
    head = f"\n=== FILE: {rel}（L{start}-L{start+len(lines)-1}）===\n"
    body = "\n".join(f"L{i}: {line}" for i, line in enumerate(lines, start))
    return head + body + "\n"


def file_chunks(rel: str) -> list:
    """把一个文件切成 ≤MAX_BYTES 的若干 (文本) 块，按行切，块头标行号区间。"""
    path = ROOT / rel
    if not path.exists():
        return [f"\n=== FILE: {rel}（缺失）===\n"]
    lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    chunks, cur, start = [], [], 1
    for i, line in enumerate(lines, 1):
        candidate = render_lines(rel, cur + [line], start)
        if cur and len(candidate.encode("utf-8")) > BUDGET:
            chunks.append(render_lines(rel, cur, start))
            cur, start = [line], i
        else:
            cur.append(line)
    if cur:
        chunks.append(render_lines(rel, cur, start))
    return chunks


def split_package(name: str, files: list) -> list:
    """把文件列表按 MAX_BYTES 拆成多个子包，返回 [(后缀, [文件描述], 文本)]。"""
    parts, cur_desc, cur_text = [], [], ""
    for rel in files:
        chunks = file_chunks(rel)
        for idx, chunk in enumerate(chunks):
            desc = rel if len(chunks) == 1 else f"{rel}(part{idx+1})"
            if cur_text and len((cur_text + chunk).encode("utf-8")) > BUDGET:
                parts.append((f"_{len(parts)+1}", list(cur_desc), cur_text))
                cur_desc, cur_text = [], ""
            cur_desc.append(desc)
            cur_text += chunk
    if cur_text:
        parts.append((f"_{len(parts)+1}" if len(parts) else "", list(cur_desc), cur_text))
    return parts


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = [
        f"# 审查分包清单（{date.today().isoformat()}）",
        "",
        "生成：`python scripts/build_review_packages.py`。每文件带行号，单包 ≤80KB。",
        "只读源文件生成，未改动任何源码。审查完成后删除本目录。",
        "",
        "| 包 | 文件 | 大小(KB) |",
        "|---|---|---|",
    ]
    for name, files in PACKAGES.items():
        for suffix, included, text in split_package(name, files):
            fname = f"package_{name}{suffix}.md"
            (OUT / fname).write_text(text, encoding="utf-8")
            size = len(text.encode("utf-8")) / 1024
            manifest.append(f"| {fname} | {', '.join(included)} | {size:.1f} |")
    (OUT / "MANIFEST.md").write_text("\n".join(manifest) + "\n", encoding="utf-8")
    print(f"generated {len(list(OUT.glob('package_*.md')))} packages -> {OUT}")
    for line in manifest[7:]:
        print(line)


if __name__ == "__main__":
    main()
