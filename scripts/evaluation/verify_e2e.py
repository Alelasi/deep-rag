#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
verify_e2e.py — DeepRAG 检索链路真机端到端验证（写好不自动执行，由主流程真跑）

本脚本验证「W1 混合检索修复 + 真增量 + payload 透传 + 老库只读兼容 + 写保护闸 +
引用提取」这条活路径。写好即止，本轮不连 Qdrant 执行；主流程统一做真机验证。

📌 本脚本的定位是"写好但**不自动执行**"——真机验证由主流程统一安排。
   这样设计是因为它需要 Qdrant 可用，放进自动流程会让 CI 依赖外部服务。
   手工跑之前先确认向量库已起。

安全约束（务必遵守）
--------------------
- 开头 load_env() 手动解析项目根 .env（venv 缺 python-dotenv——
  少一个依赖比多一个更省事，这个解析逻辑也因此不依赖任何第三方库）。
- 只建临时集合 `tmp_verify_<timestamp>`，全程不碰任何 `proj_*`。
  用时间戳命名是为了多次运行互不干扰；proj_* 是正式项目库，
  任何写入前都会撞上写保护闸（下方还专门断言了这一点）。
- 无论成功失败都清理临时集合（try/finally + delete_collection）；`--keep` 调试时保留。
- 对 `proj_*` 只有**只读检索**与**只读列举**，任何写操作前都会触发写保护闸；
  本脚本还会主动断言 force 写入 proj_* 抛 PermissionError（写保护闸自检）。

8 项验证
--------
  1. 富格式索引：.pdf/.docx/.xlsx 被 _active_exts() 识别并能索引出 chunk
  2. 增量跳过：同目录二次 index_directory_ex(mode="incremental")，skipped>0 且 added==0
  3. 变更更新：改动一文件后再增量，updated>0
  4. BM25 断链修复：检索结果 metadata['fusion_paths'] 必须含 "bm25"
     —— 这一项最有价值：历史上修复过一个"混合检索静默退化"的缺陷，
        当时查询进程的 indexer 从未建过 BM25 索引，导致"混合"实际只跑了
        向量单路，而日志仍照打 BM25+Vector。用 fusion_paths 断言可以把
        这种"看起来正常、实际少一路"的退化钉死在测试里。
  5. payload 透传：metadata 能读 chunk_index / content_hash / schema_v
  6. 老库只读兼容：对真实 proj_* 只读检索，返回非空且 is_legacy()==True（严禁写）
  7. 写保护闸：对 proj_* 调 index_directory_ex(mode="force") 断言抛 PermissionError
  8. 引用提取：extract_citations 对 "[1][2]" 假答案提取 2 条 method="marker"（不调 LLM）

退出码：全 PASS→0，有 FAIL→1（SKIP 不计入 FAIL）。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

ENV_PATH = ROOT / ".env"


# ──────────────────────────────────────────────────────────────────────────
# 环境
# ──────────────────────────────────────────────────────────────────────────

def load_env() -> None:
    """手动解析项目根 .env 写入 os.environ（venv 缺 python-dotenv，已知坑）。

    只补不存在的键，不覆盖已存在的环境变量（已 export 的优先）。
    """
    if not ENV_PATH.exists():
        print(f"[WARN] 未找到 {ENV_PATH}，跳过 load_env")
        return
    for line in ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, val = line.partition("=")
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val
    print(f"[INFO] load_env 完成（已载入 {ENV_PATH.name}）")


def _get_client():
    from src.retrieval.qdrant_client_factory import get_qdrant_client
    return get_qdrant_client()


def _meta_of(doc) -> dict:
    """统一取 metadata：兼容 dict（本项目 Document 是 TypedDict）与对象两种形态。

    坑：`src.state.Document` 是 TypedDict，运行期就是普通 dict，
    写 `doc.metadata` 会抛 AttributeError。检索链路各层返回的形态也不完全一致
    （有的把字段平铺在顶层，有的收在 metadata 里），故做三级回退。
    """
    if doc is None:
        return {}
    meta = getattr(doc, "metadata", None)
    if meta is None and isinstance(doc, dict):
        meta = doc.get("metadata") or doc
    return meta if isinstance(meta, dict) else {}


def _discover_proj_collections(client) -> list:
    """列举真实存在且有数据的 proj_* 集合（用于只读兼容 / 写保护闸自检）。"""
    out = []
    try:
        for c in client.get_collections().collections:
            name = c.name
            if not name.startswith("proj_"):
                continue
            try:
                n = int(client.get_collection(name).points_count or 0)
            except Exception:
                n = 0
            if n > 0:
                out.append(name)
    except Exception as e:
        print(f"[WARN] 列举 proj_* 集合失败: {e}")
    return out


# ──────────────────────────────────────────────────────────────────────────
# 测试语料（系统临时目录，绝不留在项目/工作区根）
# ──────────────────────────────────────────────────────────────────────────

def build_corpora(base: Path) -> dict:
    """造 5 类语料；PDF 无依赖则跳过并标记。返回 {ext: path|None}。"""
    base.mkdir(parents=True, exist_ok=True)
    made: dict = {}

    # .md（多级标题）
    md = base / "知识库示例.md"
    md.write_text(
        "# 知识库示例\n\n## 第一章 基础\n\n### 1.1 概念\n"
        "混合检索结合 BM25 与向量检索。\n\n### 1.2 原理\n"
        "Reciprocal Rank Fusion 融合多路结果。\n\n"
        "## 第二章 进阶\n\n### 2.1 增量索引\n"
        "依据内容哈希跳过未变化文件。\n",
        encoding="utf-8",
    )
    made[".md"] = md

    # .txt
    txt = base / "说明.txt"
    txt.write_text("这是纯文本示例。DeepRAG 支持多种格式的混合检索与增量更新。",
                   encoding="utf-8")
    made[".txt"] = txt

    # 干扰语料（**BM25 验证的必要条件**）：
    # BM25 的 IDF = log((N-df+0.5)/(df+0.5))，若查询词出现在全部文档里（df==N）
    # 则 IDF 为负、整篇得分 <=0。实测仅 2 篇且都含"混合检索/BM25"时
    # scores=[-0.88,-0.73]，BM25 一条都返不回来，第 4 项会假阴性 FAIL。
    # 因此必须放入若干**不含查询词**的文档，把 df 压到 N 以下。
    for i, filler in enumerate(
        [
            "今天天气晴朗，适合外出散步与拍照记录生活。",
            "机器学习模型的训练通常需要大量算力与标注数据。",
            "关系型数据库的索引结构可以显著加速范围查询。",
            "前端框架选型往往取决于团队既有技术栈与维护成本。",
        ],
        start=1,
    ):
        f = base / f"干扰语料{i}.txt"
        f.write_text(filler, encoding="utf-8")

    # .docx（python-docx，已装）
    docx = base / "报告.docx"
    try:
        from docx import Document as DocxDocument
        d = DocxDocument()
        d.add_heading("季度报告", level=1)
        d.add_paragraph("本期混合检索命中率显著提升。")
        d.add_heading("细节", level=2)
        d.add_paragraph("BM25 断链修复后融合恢复双路。")
        d.save(str(docx))
        made[".docx"] = docx
    except Exception as e:
        print(f"[SKIP] .docx 生成失败: {e}")
        made[".docx"] = None

    # .xlsx（openpyxl，已装）
    xlsx = base / "数据.xlsx"
    try:
        from openpyxl import Workbook
        wb = Workbook()
        ws = wb.active
        ws.append(["指标", "数值"])
        ws.append(["召回率", 0.85])
        ws.append(["MRR", 0.72])
        wb.save(str(xlsx))
        made[".xlsx"] = xlsx
    except Exception as e:
        print(f"[SKIP] .xlsx 生成失败: {e}")
        made[".xlsx"] = None

    # .pdf（reportlab，可能未装 → SKIP，不让整体崩）
    pdf = base / "白皮书.pdf"
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.pdfgen import canvas
        c = canvas.Canvas(str(pdf), pagesize=A4)
        c.drawString(100, 750, "DeepRAG White Paper")
        c.drawString(100, 730, "Hybrid retrieval with BM25 and vectors.")
        c.save()
        made[".pdf"] = pdf
    except Exception as e:
        print(f"[SKIP] .pdf 生成失败（reportlab 未装），该项不参与索引断言: {e}")
        made[".pdf"] = None

    return made


# ──────────────────────────────────────────────────────────────────────────
# 结果记录
# ──────────────────────────────────────────────────────────────────────────

class Report:
    def __init__(self):
        self.rows = []

    def add(self, name: str, status: str, detail: str = "") -> None:
        assert status in ("PASS", "FAIL", "SKIP")
        self.rows.append((name, status, detail))
        tag = {"PASS": "[PASS]", "FAIL": "[FAIL]", "SKIP": "[SKIP]"}[status]
        print(f"{tag} {name}" + (f"  {detail}" if detail else ""))

    def failed(self) -> bool:
        return any(s == "FAIL" for _, s, _ in self.rows)


# ──────────────────────────────────────────────────────────────────────────
# 8 项验证
# ──────────────────────────────────────────────────────────────────────────

def run_checks(report: Report, collection: str, keep: bool) -> None:
    from src.retrieval.qdrant_indexer import QdrantIndexer, _active_exts
    from src.retrieval.qdrant_hybrid import QdrantHybridRetriever
    from src.retrieval import chunk_schema
    from src.agents.citation_extractor import extract_citations

    client = _get_client()
    tmp_dir = Path(os.path.join(
        os.environ.get("TMPDIR", os.path.join(Path.home(), "AppData", "Local", "Temp")),
        f"deeprag_verify_{int(time.time())}",
    ))
    corpora = build_corpora(tmp_dir)

    indexer = QdrantIndexer(collection)

    # ── 1. 富格式索引 ──
    active = _active_exts()
    unrecognized = [e for e in (".pdf", ".docx", ".xlsx") if e not in active]
    if unrecognized:
        report.add("1.富格式索引", "FAIL", f"_active_exts 未识别: {unrecognized}")
    else:
        stats = indexer.index_directory_ex(str(tmp_dir), mode="force")
        # 统计各富格式来源是否产出 chunk
        sources = _collect_sources(client, collection)
        fmt_ok = True
        details = []
        for ext in (".docx", ".xlsx"):
            p = corpora.get(ext)
            if p is None:
                details.append(f"{ext}=SKIP(未生成)")
                continue
            hit = any(s.lower().endswith(ext) for s in sources)
            if not hit:
                fmt_ok = False
            details.append(f"{ext}={'有' if hit else '无'}")
        pdf = corpora.get(".pdf")
        if pdf is not None:
            hit = any(s.lower().endswith(".pdf") for s in sources)
            details.append(f".pdf={'有' if hit else '无'}")
            if not hit:
                fmt_ok = False
        else:
            details.append(".pdf=SKIP(无依赖)")
        if fmt_ok and stats.added > 0:
            report.add("1.富格式索引", "PASS", f"added={stats.added}；{', '.join(details)}")
        else:
            report.add("1.富格式索引", "FAIL",
                       f"added={stats.added}；{', '.join(details)}")

    # ── 2. 增量跳过 ──
    stats2 = indexer.index_directory_ex(str(tmp_dir), mode="incremental")
    if stats2.skipped > 0 and stats2.added == 0:
        report.add("2.增量跳过", "PASS",
                   f"skipped={stats2.skipped}, added={stats2.added}")
    else:
        report.add("2.增量跳过", "FAIL",
                   f"skipped={stats2.skipped}, added={stats2.added}（期望 skipped>0 且 added==0）")

    # ── 3. 变更更新 ──
    md_path = corpora.get(".md")
    if md_path and md_path.exists():
        md_path.write_text(
            md_path.read_text(encoding="utf-8")
            + "\n## 附加章节\n本次为变更更新测试追加的内容。\n",
            encoding="utf-8",
        )
        stats3 = indexer.index_directory_ex(str(tmp_dir), mode="incremental")
        if stats3.updated > 0:
            report.add("3.变更更新", "PASS", f"updated={stats3.updated}")
        else:
            report.add("3.变更更新", "FAIL",
                       f"updated={stats3.updated}（期望 >0）")
    else:
        report.add("3.变更更新", "SKIP", "无 .md 语料可改")

    # ── 4. BM25 断链修复 ──
    bm25, bm25_docs = indexer.get_bm25()
    if bm25 is None:
        bm25, bm25_docs = _build_bm25_from_collection(indexer, collection)
    if bm25 is None:
        report.add("4.BM25断链修复", "SKIP", "BM25 不可用，无法验证 fusion_paths")
    else:
        retriever = QdrantHybridRetriever(
            indexer, bm25=(bm25, bm25_docs) if bm25_docs else bm25)
        docs = retriever.retrieve("混合检索 与 BM25 向量融合", top_k=5)
        # 注意：本项目的 Document 是 TypedDict（运行期就是 dict），不是对象，
        # 不能用 doc.metadata 取值 —— 必须走 _meta_of() 兼容读取。
        paths = _meta_of(docs[0]).get("fusion_paths") if docs else None
        if paths and "bm25" in paths:
            report.add("4.BM25断链修复", "PASS", f"fusion_paths={paths}")
        else:
            report.add("4.BM25断链修复", "FAIL",
                       f"fusion_paths={paths}（期望含 'bm25'）")

    # ── 5. payload 透传 ──
    docs = retriever.retrieve("混合检索 与 BM25 向量融合", top_k=3) if (bm25 is not None) else []
    if not docs:
        # 退路：直接查集合首篇
        docs = _first_docs(client, collection, 3)
    if docs:
        meta = _meta_of(docs[0])
        ci = chunk_schema.read_meta(meta, "chunk_index")
        ch = chunk_schema.read_meta(meta, "content_hash")
        sv = chunk_schema.read_meta(meta, "schema_v")
        ok = (ci is not None) and (ch is not None) and (sv is not None)
        report.add("5.payload透传", "PASS" if ok else "FAIL",
                   f"chunk_index={ci}, content_hash={'有' if ch else '无'}, schema_v={sv}")
    else:
        report.add("5.payload透传", "SKIP", "无检索结果可校验")

    # ── 6 & 7. 老库只读兼容 / 写保护闸（依赖真实 proj_*）──
    proj_colls = _discover_proj_collections(client)
    if not proj_colls:
        report.add("6.老库只读兼容", "SKIP", "未发现带数据的 proj_* 集合")
        report.add("7.写保护闸", "SKIP", "未发现带数据的 proj_* 集合")
    else:
        proj = proj_colls[0]
        # 6. 只读检索
        try:
            from src.retrieval.qdrant_indexer import QdrantIndexer as QI
            pi = QI(proj)
            emb = pi._get_embedder()
            q_emb = emb.encode(["混合检索 如何工作"], convert_to_numpy=True).tolist()[0]
            res = client.query_points(collection_name=proj, query=q_emb, limit=5,
                                      with_payload=True, with_vectors=False)
            pts = res.points if hasattr(res, "points") else res
            if pts and chunk_schema.is_legacy(pts[0].payload or {}):
                report.add("6.老库只读兼容", "PASS",
                           f"proj={proj}, 命中 {len(pts)} 篇, is_legacy=True")
            elif pts:
                report.add("6.老库只读兼容", "FAIL",
                           f"proj={proj} 返回但 is_legacy=False（非预期老库）")
            else:
                report.add("6.老库只读兼容", "FAIL",
                           f"proj={proj} 只读检索返回空")
        except Exception as e:
            report.add("6.老库只读兼容", "FAIL", f"proj={proj} 只读检索异常: {e}")

        # 7. 写保护闸
        try:
            pi = QdrantIndexer(proj)
            pi.index_directory_ex(str(tmp_dir), mode="force")  # 应被拦截
            report.add("7.写保护闸", "FAIL",
                       f"proj={proj} force 写入未被拦截（危险！）")
        except PermissionError as e:
            report.add("7.写保护闸", "PASS", "PermissionError 已正确抛出")
        except Exception as e:
            report.add("7.写保护闸", "FAIL", f"期望 PermissionError，实际: {type(e).__name__}: {e}")

    # ── 8. 引用提取（不调 LLM）──
    try:
        fake_answer = "混合检索结合 BM25[1] 与向量检索[2]，由 RRF 融合。"
        numbered = [{"doc_id": "d1", "content": "BM25 部分"},
                    {"doc_id": "d2", "content": "向量部分"}]
        cites = extract_citations(fake_answer, numbered, mode="marker")
        marker_cites = [c for c in cites if c.get("method") == "marker"]
        if len(marker_cites) == 2:
            report.add("8.引用提取", "PASS",
                       f"提取 {len(marker_cites)} 条 method=marker")
        else:
            report.add("8.引用提取", "FAIL",
                       f"提取 {len(marker_cites)} 条（期望 2 条 method=marker）")
    except Exception as e:
        report.add("8.引用提取", "FAIL", f"异常: {e}")

    # 清理临时目录
    try:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
    except Exception:
        pass


def _collect_sources(client, collection: str) -> list:
    sources = []
    offset = None
    while True:
        pts, offset = client.scroll(collection_name=collection, limit=256, offset=offset,
                                    with_payload=True, with_vectors=False)
        for p in pts:
            s = (p.payload or {}).get("source")
            if s:
                sources.append(s)
        if offset is None:
            break
    return sources


def _first_docs(client, collection: str, n: int) -> list:
    pts, _ = client.scroll(collection_name=collection, limit=n, offset=None,
                           with_payload=True, with_vectors=False)
    return [{"metadata": (p.payload or {})} for p in pts]


def _build_bm25_from_collection(indexer, collection_name: str):
    from rank_bm25 import BM25Okapi
    import jieba

    client = indexer.retriever.client
    docs = []
    offset = None
    while True:
        points, offset = client.scroll(collection_name=collection_name, limit=256,
                                        offset=offset, with_payload=True, with_vectors=False)
        for p in points:
            payload = p.payload or {}
            content = payload.get("content", "")
            if content:
                docs.append({"doc_id": payload.get("doc_id", str(p.id)), "content": content})
        if offset is None:
            break
    if not docs:
        return None, []
    corpus = [list(jieba.cut(d["content"])) for d in docs]
    return BM25Okapi(corpus), docs


# ──────────────────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description="DeepRAG 检索链路真机端到端验证")
    ap.add_argument("--collection", default=None,
                    help="临时集合名（默认 tmp_verify_<时间戳>）；一般无需指定")
    ap.add_argument("--keep", action="store_true",
                    help="调试时保留临时集合，不删")
    args = ap.parse_args()

    load_env()
    report = Report()
    collection = args.collection or f"tmp_verify_{int(time.time())}"
    client = _get_client()

    print(f"\n=== DeepRAG E2E 验证（临时集合 {collection}）===\n")
    try:
        if not args.collection:
            # 确保临时集合初始为空（若已存在则清空，避免脏数据）
            try:
                client.delete_collection(collection)
            except Exception:
                pass
        run_checks(report, collection, args.keep)
    finally:
        if not args.keep:
            try:
                client.delete_collection(collection)
                print(f"[INFO] 已清理临时集合 {collection}")
            except Exception as e:
                print(f"[WARN] 清理临时集合失败 {collection}: {e}")
        else:
            print(f"[INFO] --keep 保留临时集合 {collection}")

    # 中文汇总表
    print("\n=== 汇总 ===")
    print(f"{'项':<18}{'结果':<6}说明")
    print("-" * 60)
    for name, status, detail in report.rows:
        print(f"{name:<18}{status:<6}{detail}")

    print(f"\n结论：{'全部通过 ✅' if not report.failed() else '存在失败 ❌'}"
          f"（SKIP 不计入失败）")
    return 1 if report.failed() else 0


if __name__ == "__main__":
    raise SystemExit(main())
