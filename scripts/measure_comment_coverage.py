"""测量 Python 源码的注释率（tokenize 注释行 + AST docstring 行）。

口径：注释率 = (纯注释行 + docstring 行) / (代码行 + 注释行 + docstring 行)。
空行不计入分母。用 tokenize 识别 # 注释，用 ast 识别模块/类/函数 docstring，
比单纯 grep '^#' 准确（能抓到文档字符串，且不把字符串里的 # 误判为注释）。

用法：python scripts/measure_comment_coverage.py [--out <报告路径>]
"""
import argparse
import ast
import io
import pathlib
import tokenize
from datetime import date

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCAN_DIRS = ("src", "evaluation", "scripts")


def measure(path: pathlib.Path):
    try:
        src = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None
    lines = src.splitlines()
    marked = set()

    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                if lines[tok.start[0] - 1].lstrip().startswith("#"):
                    marked.add(tok.start[0])
    except (tokenize.TokenError, IndentationError):
        pass

    try:
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                body = node.body
                if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
                    first = body[0]
                    for ln in range(first.lineno, (first.end_lineno or first.lineno) + 1):
                        marked.add(ln)
    except SyntaxError:
        pass

    code = sum(1 for i, line in enumerate(lines, 1) if line.strip() and i not in marked)
    comment = len(marked)
    total = code + comment
    rate = comment / total * 100 if total else 0.0
    return {"path": path, "code": code, "comment": comment, "total": total, "rate": rate}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "docs" / f"comment_coverage_{date.today().isoformat()}.md"))
    args = ap.parse_args()

    rows = []
    for d in SCAN_DIRS:
        for f in (ROOT / d).rglob("*.py"):
            r = measure(f)
            if r:
                rows.append(r)

    rows.sort(key=lambda x: x["rate"])
    out = [pathlib.Path(args.out)]
    out[0].parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 注释率测量报告（{date.today().isoformat()}）",
        "",
        "口径：注释率 = (纯注释行 + docstring 行) / (代码行 + 注释行 + docstring 行)，空行不计。",
        "由 `python scripts/measure_comment_coverage.py` 生成，tokenize + AST 统计。",
        "健康区 15%–25%（CLOC 口径）；低于 10% 的文件优先补“为什么”型注释。",
        "",
        "| 文件 | 代码行 | 注释行 | 注释率 |",
        "|---|---|---|---|",
    ]
    for r in rows:
        rel = r["path"].relative_to(ROOT).as_posix()
        lines.append(f"| {rel} | {r['code']} | {r['comment']} | {r['rate']:.1f}% |")
    code_sum = sum(r["code"] for r in rows)
    comment_sum = sum(r["comment"] for r in rows)
    overall = comment_sum / (code_sum + comment_sum) * 100 if (code_sum + comment_sum) else 0
    lines += [
        "",
        f"总计：代码 {code_sum} 行，注释 {comment_sum} 行，整体注释率 **{overall:.1f}%**。",
        f"低于 10% 的文件：{sum(1 for r in rows if r['rate'] < 10)} 个。",
        "",
    ]
    out[0].write_text("\n".join(lines), encoding="utf-8")
    print(f"files={len(rows)} overall={overall:.1f}% low(<10%)={sum(1 for r in rows if r['rate'] < 10)} -> {out[0]}")


if __name__ == "__main__":
    main()
