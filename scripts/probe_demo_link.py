# -*- coding: utf-8 -*-
"""面试 · 演示链路探针 v2（只读验证，不改动业务数据）

验证 DeepRAG 起服务的每一层，输出可直接贴进
`面试/04_演示与作品集/起服务检查清单.md` 的实测记录。

用法（PowerShell 推荐；Git Bash 下加载 embedding 模型可能 SegFault）：
    cd D:\\文档\\ai提问相关\\工作\\deep-rag
    $env:QDRANT_MODE = "local"
    $env:QDRANT_PATH = "D:/tmp_qdrant_demo"
    $env:QDRANT_COLLECTION = "demo_enterprise_kb"
    .\\.venv\\Scripts\\python.exe scripts\\probe_demo_link.py

阶段：
  P1 Python 与依赖
  P2 .env 加载
  P3 FastAPI app 导入 + 路由注册
  P4 向量库连通性
  P5 LangGraph 建图（编译 + interrupt_before）
  P6 建库与索引（demo 企业知识库语料）
  P7 端到端查询（offline 节点，不调 LLM，零成本）
  P8 HTTP 服务冒烟（uvicorn 起进程 + /health + /version）

────────────────────────────────────────────────────────────────────
为什么要把验证拆成 8 个阶段
────────────────────────────────────────────────────────────────────
演示翻车最怕的是"整条链路一起跑，失败了不知道断在哪"。拆开之后每一步
单独给结论，失败点直接定位到具体一层：

    P1-P2  环境层   依赖缺了 / .env 没读到（最常见、也最容易忽略）
    P3     代码层   服务能 import、路由注册全不全
    P4     存储层   向量库连得上吗
    P5     编排层   图能不能编译（节点/路由写错会在这里炸）
    P6     数据层   语料能不能进库（真正写入，但只写 demo 库）
    P7     逻辑层   走完整问答，但用 **offline 节点、不调 LLM**
                    —— 零成本、不依赖任何 API Key，因此可以在任何环境跑
    P8     服务层   uvicorn 真起进程，打 /health 与 /version

P7 用 offline 节点是关键设计：演示前的自检不该消耗配额、也不该因为
某个云模型限流而误报失败。要验 LLM 链路请用别的脚本。

────────────────────────────────────────────────────────────────────
两条使用约束
────────────────────────────────────────────────────────────────────
1) **只读验证，不改业务数据**——但 P6 会写入 demo 库。它通过
   QDRANT_PATH 指向临时目录（如 D:/tmp_qdrant_demo）来实现隔离，
   所以**必须**按用法里的方式先设好这两个环境变量再跑，
   否则会写到你不想写的地方。

2) **推荐在 PowerShell 下运行**，Git Bash 下加载 embedding 模型可能
   Segfault。这是环境相关的已知问题，不是脚本缺陷。
"""
import os
import sys
import io
import json
import time
import socket
import subprocess
import traceback
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))

CORPUS = Path(r"D:\文档\ai提问相关\工作\面试\04_演示与作品集\demo_corpus")
COLLECTION = os.getenv("QDRANT_COLLECTION", "demo_enterprise_kb")

RESULTS = []


def stage(name):
    def deco(fn):
        def wrapper():
            print(f"\n{'=' * 64}\n[{name}] 开始")
            t0 = time.time()
            try:
                info = fn()
                dt = time.time() - t0
                RESULTS.append((name, "PASS", info or "", dt))
                print(f"[{name}] ✅ PASS ({dt:.1f}s)  {info or ''}")
            except Exception as e:
                dt = time.time() - t0
                RESULTS.append((name, "FAIL", f"{type(e).__name__}: {e}", dt))
                print(f"[{name}] ❌ FAIL ({dt:.1f}s)  {type(e).__name__}: {e}")
                traceback.print_exc(limit=4)
        return wrapper
    return deco


def _load_env():
    env = ROOT / ".env"
    if not env.exists():
        return 0
    n = 0
    for line in env.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip())
        n += 1
    return n


# ---------------------------------------------------------------- P1
@stage("P1 Python与依赖")
def p1():
    import importlib.metadata as md
    need = ["fastapi", "uvicorn", "qdrant-client", "chromadb",
            "langgraph", "sentence-transformers", "jieba", "rank_bm25"]
    got = {}
    for p in need:
        try:
            got[p] = md.version(p)
        except Exception:
            got[p] = "MISSING"
    miss = [k for k, v in got.items() if v == "MISSING"]
    assert not miss, f"缺包: {miss}"
    return f"Python {sys.version.split()[0]} | " + ", ".join(f"{k}={v}" for k, v in got.items())


# ---------------------------------------------------------------- P2
@stage("P2 .env加载")
def p2():
    n = _load_env()
    return (f".env 注入 {n} 个变量 | VECTOR_DB={os.getenv('VECTOR_DB')} "
            f"LLM_BACKEND={os.getenv('LLM_BACKEND')} QDRANT_MODE={os.getenv('QDRANT_MODE')} "
            f"EMBEDDING_MODE={os.getenv('EMBEDDING_MODE')}")


# ---------------------------------------------------------------- P3
@stage("P3 FastAPI app导入与路由")
def p3():
    import importlib.util
    spec = importlib.util.spec_from_file_location("deeprag_api", ROOT / "scripts" / "api.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    app = mod.app
    routes = []
    for r in app.routes:
        methods = ",".join(sorted(m for m in (getattr(r, "methods", None) or [])
                                  if m not in ("HEAD", "OPTIONS")))
        path = getattr(r, "path", "")
        if path and not path.startswith(("/openapi", "/docs", "/redoc")):
            routes.append(f"{methods} {path}")
    routes.sort()
    print(f"  运行时业务路由 {len(routes)} 个：")
    for r in routes:
        print("    -", r)
    assert len(routes) == 14, f"路由数应为 14，实际 {len(routes)}"
    return f"app 导入成功，运行时业务路由 {len(routes)} 个（upload 双实现互斥，故非源码装饰器数 15）"


# ---------------------------------------------------------------- P4
@stage("P4 向量库连通性")
def p4():
    from src.config import VECTOR_DB, QDRANT_HOST, QDRANT_PORT, QDRANT_MODE
    db = (VECTOR_DB or "").lower()
    assert db == "qdrant", f"本探针按 qdrant 验证，当前 VECTOR_DB={db}"
    if QDRANT_MODE == "server":
        from qdrant_client import QdrantClient
        c = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT, timeout=3)
        names = [x.name for x in c.get_collections().collections]
        return f"Qdrant server {QDRANT_HOST}:{QDRANT_PORT} 可达 | {len(names)} 个库: {names}"
    from qdrant_client import QdrantClient
    c = QdrantClient(path=os.getenv("QDRANT_PATH"))
    names = [x.name for x in c.get_collections().collections]
    return f"Qdrant local 模式可用 | 路径 {os.getenv('QDRANT_PATH')} | {len(names)} 个库: {names}"


# ---------------------------------------------------------------- P5
@stage("P5 LangGraph建图")
def p5():
    """P5 编排层：编译 LangGraph 应用，验证节点与条件边都能正确装配。

    图编译失败通常意味着节点函数签名不对、路由函数返回了未注册的分支名，
    或状态字段声明缺失——这些错误只在 compile() 时暴露，不跑这一步的话
    会一直潜伏到真实查询才炸。
    """
    from src.graph import build_graph, create_app
    g = build_graph()
    nodes = sorted(g.nodes.keys())
    create_app()
    expect = {"analyze_query", "retrieve", "grade_docs", "rewrite_query", "web_search",
              "generate", "fact_check", "check_conflicts", "human_review"}
    assert expect.issubset(set(nodes)), f"节点缺失: {expect - set(nodes)}"
    return f"9 节点齐备 {nodes} | create_app(compile + interrupt_before=['human_review']) OK"


# ---------------------------------------------------------------- P6
@stage("P6 建库与索引")
def p6():
    """P6 数据层：把 demo 语料真正写进向量库。

    先断言语料目录存在且至少有 4 个 .md——**语料不全就该早停**，
    否则后面会用一份残缺的库跑出一条"看起来通过"的查询，
    掩盖掉语料本身的问题。

    这是全流程里唯一会**写入**数据的阶段，靠 QDRANT_PATH 指向临时目录
    实现隔离（见文件头说明）；务必先设好环境变量再跑。
    """
    assert CORPUS.exists(), f"语料目录不存在: {CORPUS}"
    files = sorted(CORPUS.glob("*.md"))
    assert len(files) >= 4, f"语料文件不足: {len(files)}"
    print(f"  语料 {len(files)} 个文件: {[f.name for f in files]}")

    from src.retrieval.qdrant_indexer import get_qdrant_indexer
    idx = get_qdrant_indexer(COLLECTION)

    # mode="force"：跳过「已索引」早退，全量重新 upsert，保证探针可重复执行
    stats = idx.index_directory_ex(str(CORPUS), mode="force", prune=False)
    info = stats.as_dict() if hasattr(stats, "as_dict") else dict(stats)
    print("  索引统计:", json.dumps(info, ensure_ascii=False, default=str))

    # 顺带验证 int 契约接口（app.py / scripts/api.py 都按 int 消费）
    n_chunks = idx.index_directory(str(CORPUS))
    print(f"  index_directory() int 契约返回: {n_chunks}")

    # BM25 索引是否已建立
    bm25, bm25_docs = idx.get_bm25()
    print(f"  BM25 索引: {'已建立' if bm25 is not None else '未建立'} | 文档数 {len(bm25_docs)}")

    assert info.get("files", 0) >= 4, f"扫描文件数异常: {info}"
    assert int(info.get("added", 0)) + int(info.get("updated", 0)) > 0, f"未写入任何块: {info}"
    assert bm25 is not None, "BM25 索引未建立"

    return (f"collection={COLLECTION} | files={info.get('files')} "
            f"added={info.get('added')} updated={info.get('updated')} "
            f"skipped={info.get('skipped')} errors={info.get('errors')} | "
            f"BM25 文档 {len(bm25_docs)} 篇")


# ---------------------------------------------------------------- P7
@stage("P7 端到端查询(offline)")
def p7():
    from src.graph import create_app
    app = create_app()

    def initial_state(q):
        return {
            "question": q,
            "collection_name": COLLECTION,
            "prior_context": "",
            "question_type": "factual",
            "rewritten_query": q,
            "search_queries": [],
            "retrieved_docs": [],
            "graded_docs": [],
            "relevant_count": 0,
            "irrelevant_count": 0,
            "retrieval_decision": "generate",
            "answer": "",
            "citations": [],
            "hallucination_score": 0.0,
            "fact_check_passed": True,
            "unsupported_claims": [],
            "regenerate_count": 0,
            "conflicts": [],
            "web_results": [],
            "used_mock_web": False,
            "no_knowledge": False,
            "used_web_fallback": False,
            "current_step": "",
            "retry_count": 0,
            "max_retries": int(os.getenv("MAX_RETRIES", "2")),
            "need_human_review": False,
            "errors": [],
            "history": [],
            "next_action": "",
            "agent_reason": "",
            "retrieval_round": 0,
            "used_tools": [],
        }

    questions = [
        "年假是怎么计算的？",
        "报销需要在多少天内提交？",
        "密码策略要求多久更换一次？",
    ]
    lines = []
    for i, q in enumerate(questions, 1):
        out = app.invoke(initial_state(q),
                         config={"configurable": {"thread_id": f"probe-{i}"}})
        ans = str(out.get("answer") or "")
        n_graded = len(out.get("graded_docs") or [])
        n_rel = out.get("relevant_count", 0)
        n_cite = len(out.get("citations") or [])
        step = out.get("current_step", "")
        print(f"  Q{i}: {q}")
        print(f"       current_step={step} | 召回={n_graded} 篇(相关 {n_rel}) | "
              f"引用={n_cite} | 答案 {len(ans)} 字")
        print(f"       答案前120字: {ans[:120]!r}")
        lines.append(f"Q{i} step={step} 召回{n_graded}/相关{n_rel} 引用{n_cite} 答案{len(ans)}字")
    return " ; ".join(lines)


# ---------------------------------------------------------------- P8
@stage("P8 HTTP服务冒烟")
def p8():
    """P8 服务层：真起一个 uvicorn 进程，打 /health 与 /version 验证服务可用。

    用 8123 这个非默认端口，是为了避免和开发时占着 8000 的服务撞车——
    演示探针不该要求你先停掉手头的服务。

    做完会主动收掉自己起的进程（端口占用检查也在开头做了），
    属于"谁起谁收"的资源治理约定。
    """
    port = 8123
    # 端口占用检查
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            return f"⚠ 端口 {port} 已被占用，跳过（可能被上次的 uvicorn 占着）"

    env = dict(os.environ)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "scripts.api:app",
         "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
        cwd=str(ROOT), env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace",
    )
    ok = False
    detail = ""
    try:
        import urllib.request
        for _ in range(60):
            time.sleep(1)
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    body = r.read().decode("utf-8", "replace")
                    if r.status == 200:
                        ok = True
                        detail = f"/health 200 -> {body[:200]}"
                        break
            except Exception:
                continue
        if ok:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/version", timeout=2) as r:
                detail += f" || /version 200 -> {r.read().decode('utf-8','replace')[:200]}"
    finally:
        proc.terminate()
        try:
            out, _ = proc.communicate(timeout=20)
        except Exception:
            proc.kill()
            out, _ = proc.communicate()
    assert ok, f"服务未就绪。uvicorn 输出:\n{(out or '')[:1500]}"
    return detail


# ---------------------------------------------------------------- main
def main():
    print("#" * 64)
    print("# DeepRAG 演示链路探针 v2")
    print(f"# 项目根  : {ROOT}")
    print(f"# 语料    : {CORPUS}")
    print(f"# 集合    : {COLLECTION}")
    print(f"# 时间    : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    print("#" * 64)
    for fn in ["p1", "p2", "p3", "p4", "p5", "p6", "p7", "p8"]:
        globals()[fn]()

    print("\n" + "=" * 64)
    print("汇总")
    print("=" * 64)
    for name, status, info, dt in RESULTS:
        mark = "✅" if status == "PASS" else "❌"
        print(f"{mark} {name:22s} {status}  ({dt:5.1f}s)  {info[:100]}")
    passed = sum(1 for _, s, _, _ in RESULTS if s == "PASS")
    print(f"\n通过 {passed}/{len(RESULTS)}")
    return 0 if passed == len(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(main())
