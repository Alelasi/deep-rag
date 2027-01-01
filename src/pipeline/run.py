"""
DeepRAG 编排入口（从 god-module src/graph.py 抽出）

- query / stream_query / batch_query：对外主入口
- precision_query / _precision_re_search：v2.8.5 精准双Agent模式

────────────────────────────────────────────────────────────────────
查询的「前置闸门」顺序（query 与 stream_query 必须保持一致）
────────────────────────────────────────────────────────────────────
用户问题进来后并不是直接检索，而是先过四道闸门。顺序是刻意排的，
调换会导致成本/安全性问题：

    1. 多轮上下文拼装   有 dialog_turns 且未传 prior_context 时，由轮次生成
                        prior_context + 一致性提示（防止多轮里改口）
    2. 库路由            _auto_route_collection：按问题自动选知识库
    3. 时效闸门          is_realtime_query 命中 → 强制走 Web，**禁止**本地库
                        （v2.9.2 加的。此前「今日新闻」这类问题会命中工作日志，
                         属于典型的时间敏感问题被本地静态库污染的案例）
    4. 拒识/跳过闸门     needs_rag 判定不需要检索时再分两路：
                          · 「不可答」前缀 → 直接拒答，禁止 LLM 硬编（防幻觉）
                          · 其余（闲聊/常识）→ 跳过 RAG，直接 LLM 回答

四道闸门全部未命中，才进入真正的检索-生成链路。

────────────────────────────────────────────────────────────────────
返回契约（dict）
────────────────────────────────────────────────────────────────────
无论走哪条分支，返回的 dict 都保证包含下列键，调用方（app.py / API / 评测
脚本）依赖这个契约做统一渲染，因此**新增分支必须补齐同样的键**：

    question / collection_name / answer / citations / retrieved_docs
    graded_docs / relevant_count / history / current_step
    hallucination_score / fact_check_passed / unsupported_claims
    conflicts / web_results / retry_count / need_human_review / errors

其中两个键的语义容易混：
    · hallucination_score —— 幻觉分，**越低越好**；拒答分支天然置 0.0
    · fact_check_passed  —— 事实校验是否通过，布尔值，与上面不是同一个维度
"""

import logging

from src.config import get_retrieval_mode
from src.pipeline.build import create_app
from src.pipeline.caches import (
    USE_QDRANT,
    QdrantHybridRetriever,
    _batch_get_all,
    get_enhanced_retriever,
    get_indexer,
)
from src.rag.guards import (
    _auto_route_collection,
    _ensure_answer_or_refuse,
    _guard_domain_mismatch,
    _query_realtime_web,
)
from src.rag.react import create_agentic_app
from src.retrieval.hybrid import HybridRetriever  # 主 Hybrid：HybridRetriever(indexer)

log = logging.getLogger("deeprag")


def _maybe_record_error(question: str, state: dict) -> None:
    """当回答未通过事实校验、触发人工复核或无证据拒答时自动记入错题集（失败非阻塞）。"""
    try:
        need_record = (
            not state.get("fact_check_passed", True)
            or bool(state.get("need_human_review"))
            or bool(state.get("no_knowledge"))
            or float(state.get("hallucination_score") or 0.0) > 0.3
        )
        if not need_record or not (question or "").strip():
            return
        from src.agents.error_book import ErrorBook

        ErrorBook().record(question, str(state.get("answer") or ""), state)
    except Exception as exc:
        log.debug("Auto-record to ErrorBook skipped: %s", exc)


def query(
    question: str,
    collection_name: str = "default",
    max_retries: int = 2,
    mode: str | None = None,
    prior_context: str = "",
    dialog_turns: list | None = None,
) -> dict:
    """执行一次RAG查询，返回完整结果

    Args:
        question: 用户问题
        collection_name: 知识库名称
        max_retries: 最大重试/检索轮次
        mode: 检索模式（None=按配置 / "enhanced" / "agentic" / "hybrid" / "agentic_react"）
        prior_context: 相关前轮摘要（可空）
        dialog_turns: [{"q","a"}, ...] 若给 prior 为空则自动生成
    """
    from src.observability.diagnostics import (
        begin_diag_ctx,
        build_query_diagnostics,
        reset_diag_ctx,
    )

    _diag_tok = begin_diag_ctx()
    try:
        return _query_impl(
            question,
            collection_name=collection_name,
            max_retries=max_retries,
            mode=mode,
            prior_context=prior_context,
            dialog_turns=dialog_turns,
            _build_diag=build_query_diagnostics,
        )
    finally:
        reset_diag_ctx(_diag_tok)


def _query_impl(
    question: str,
    collection_name: str = "default",
    max_retries: int = 2,
    mode: str | None = None,
    prior_context: str = "",
    dialog_turns: list | None = None,
    _build_diag=None,
) -> dict:
    # 多轮一致性：由 turns 生成 prior_context
    if not prior_context and dialog_turns:
        try:
            from src.agents.dialog_context import build_prior_context, consistency_hint

            prior_context = build_prior_context(
                question, dialog_turns
            ) + consistency_hint(question, dialog_turns)
        except Exception as e:
            log.debug("build prior_context failed: %s", e)
            prior_context = ""
    prior_context = (prior_context or "").strip()

    # 库路由：允许调用方显式指定 collection_name；指定了就尊重，没指定则自动判断。
    # route_notes 是路由过程的"行车记录"——会一路追加进 history 最终返回给前端，
    # 出问题时看 history 就能知道答案经过了哪些库、触发了哪些闸门。
    route_notes: list = []
    collection_name, route_notes = _auto_route_collection(question, collection_name)
    if prior_context:
        route_notes = list(route_notes) + [
            "[dialog] injected prior_context for multi-turn consistency"
        ]

    # v2.9.2: 时效/新闻问题 → 强制 Web，禁止本地库（防「今日新闻」命中工作日志）
    from src.agents.query_analyzer import (
        is_realtime_query,
        make_refuse_answer,
        needs_rag,
    )

    is_rt, rt_why = is_realtime_query(question)
    if is_rt:
        out = _query_realtime_web(question, collection_name, route_notes, rt_why)
        if _build_diag:
            out["diagnostics"] = _build_diag(out, skip_reason=rt_why)
        return out

    # v2.8.3: 常识/闲聊跳过RAG；v2.9.1: 不可答题直接拒识
    rag_needed, skip_reason = needs_rag(question)
    if not rag_needed:
        import time as _time

        _start = _time.time()
        # 荒诞/虚构/知识库探测：统一拒答，禁止 LLM 硬编
        if str(skip_reason).startswith("不可答"):
            log.info(f"[v2.9.1] 拒识（{skip_reason}）: {question[:50]}")
            _elapsed = _time.time() - _start
            _ref_out = {
                "question": question,
                "collection_name": collection_name,
                "answer": make_refuse_answer(skip_reason),
                "citations": [],
                "retrieved_docs": [],
                "graded_docs": [],
                "relevant_count": 0,
                "no_knowledge": True,
                "history": route_notes
                + [f"[v2.9.1] {skip_reason}，拒识 ({_elapsed:.1f}s)"],
                "current_step": "done",
                "hallucination_score": 0.0,
                "fact_check_passed": True,
                "unsupported_claims": [],
                "conflicts": [],
                "web_results": [],
                "retry_count": 0,
                "need_human_review": False,
                "errors": [],
                "routed_collection": collection_name,
            }
            if _build_diag:
                _ref_out["diagnostics"] = _build_diag(
                    _ref_out,
                    elapsed_ms=int(_elapsed * 1000),
                    refuse_reason=str(skip_reason),
                )
            return _ref_out
        log.info(f"[v2.8.3] 跳过RAG（{skip_reason}），直接LLM回答: {question[:50]}")
        from src.agents.generator import generate_direct_answer

        answer = generate_direct_answer(question)
        _elapsed = _time.time() - _start
        _dir_out = {
            "question": question,
            "collection_name": collection_name,
            "answer": answer,
            "citations": [],
            "retrieved_docs": [],
            "graded_docs": [],
            "relevant_count": 0,
            "history": route_notes
            + [f"[v2.8.3] {skip_reason}，跳过RAG直接回答 ({_elapsed:.1f}s)"],
            "current_step": "done",
            "hallucination_score": 1.0,
            "fact_check_passed": True,
            "unsupported_claims": [],
            "conflicts": [],
            "web_results": [],
            "retry_count": 0,
            "need_human_review": False,
            "errors": [],
            "routed_collection": collection_name,
        }
        if _build_diag:
            _dir_out["diagnostics"] = _build_diag(
                _dir_out,
                elapsed_ms=int(_elapsed * 1000),
                skip_reason=str(skip_reason),
            )
        return _dir_out

    # 如果指定了mode，临时覆盖配置：mode 参数 > 运行时动态 RETRIEVAL_MODE > 兜底 enhanced
    actual_mode = mode or get_retrieval_mode()

    # === Agentic ReAct 模式（v2.4新增）===
    # 与上面两条（Function Calling / 下面的 Pipeline）的根本差别：
    # 这是「边想边做」的循环，检索轮次由模型自己在 loop 里决定，而不是固定一遍。
    # 因此这里的 initial_state 比 Pipeline 版多四个 ReAct 专属字段：
    #     next_action / agent_reason / retrieval_round / used_tools
    # 下面的 Pipeline 版刻意**不**带这四个字段，别顺手抄过去。
    if actual_mode == "agentic_react":
        app = create_agentic_app()
        config = {"configurable": {"thread_id": f"react-{hash(question) % 10000}"}}

        initial_state = {
            "question": question,
            "collection_name": collection_name,
            "prior_context": prior_context,
            "question_type": "factual",
            "rewritten_query": "",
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
            "conflicts": [],
            "web_results": [],
            "current_step": "init",
            "retry_count": 0,
            "max_retries": max_retries,
            "need_human_review": False,
            "errors": [],
            "history": [],
            "next_action": "",
            "agent_reason": "",
            "retrieval_round": 0,
            "used_tools": [],
        }

        initial_state["history"] = list(route_notes)
        for _event in app.stream(initial_state, config=config):
            pass

        state = app.get_state(config)
        out = dict(state.values or {})
        out["collection_name"] = collection_name
        out["routed_collection"] = collection_name
        if route_notes:
            out["history"] = route_notes + list(out.get("history") or [])
        out = _guard_domain_mismatch(question, out)
        out = _ensure_answer_or_refuse(question, out)
        if _build_diag:
            out["diagnostics"] = _build_diag(out)
        return out

    # === 原有Pipeline模式 ===
    # 默认路径：LangGraph 九节点状态机（分析 → 检索 → 评分 → CRAG 纠错 → 生成 → 校验）。
    app = create_app()
    # thread_id 用问题哈希取模，让同一问题的并发/重复调用落到同一 checkpoint 上。
    # 这是有意的有损映射：哈希空间只有 1 万，理论上不同问题可能撞上同一 thread_id。
    # 当前场景可接受（单机、短会话），但要做多用户隔离时必须换成真正的会话 ID。
    config = {"configurable": {"thread_id": f"rag-{hash(question) % 10000}"}}

    # 初始 state：LangGraph 要求首轮把所有字段显式声明出来，
    # 否则节点里读未声明字段会 KeyError。这里字段清单必须与 src/state.py 的
    # 状态定义保持同步——加字段时两处都要改。
    # （注：本字典与上面 ReAct 分支的 initial_state 有大段重复，仅差 ReAct 的四个
    #   专属字段。暂时保留重复是为了让两条链路的字段差异一眼可见，便于对照排查。）
    initial_state = {
        "question": question,
        "collection_name": collection_name,
        "prior_context": prior_context,
        "question_type": "factual",
        "rewritten_query": "",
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
        "conflicts": [],
        "web_results": [],
        "current_step": "init",
        "retry_count": 0,
        "max_retries": max_retries,
        "need_human_review": False,
        "errors": [],
        "history": list(route_notes),
    }

    # 用 stream 而不是 invoke：节点内部有流式回调，invoke 会吞掉中间事件的顺序。
    # 这里不消费事件（pass 掉），跑完后统一用 get_state 取最终 state——
    # 好处是拿到的是 checkpointer 里累积的完整结果，不用自己从事件流里重放拼装。
    # 若检索/生成节点因外部向量库或网络异常抛错，降级为结构化拒答而非直接裸崩或空串。
    out = {}
    errors = []
    try:
        for _event in app.stream(initial_state, config=config):
            pass  # 静默执行
        state = app.get_state(config)
        out = dict(state.values or {})
    except Exception as exc:
        log.warning("pipeline stream error, fallback to refuse guard: %s", exc)
        errors.append(str(exc))
        out = {
            **initial_state,
            "errors": errors,
        }
    # 回填 collection_name / routed_collection：图内部的 state 不负责记录路由结果，
    # 由入口层统一补上，保证返回契约里的这两个键在任何分支下都存在。
    out["collection_name"] = collection_name
    out["routed_collection"] = collection_name
    if route_notes:
        out["history"] = route_notes + list(out.get("history") or [])
    # 最后两道「兜底闸门」：领域不匹配检查 → 保证有答案或明确拒答。
    # 放在这里而不是图内部，是为了让所有模式（含 ReAct / Function Calling）共用同一套出口。
    out = _guard_domain_mismatch(question, out)
    out = _ensure_answer_or_refuse(question, out)
    if _build_diag:
        out["diagnostics"] = _build_diag(out)
    _maybe_record_error(question, out)
    return out


def stream_query(
    question: str,
    collection_name: str = "default",
    max_retries: int = 2,
    mode: str | None = None,
    prior_context: str = "",
    dialog_turns: list | None = None,
    top_k: int = 8,
    run_checks: bool = True,
    allow_web: bool = True,
    profile: str = "",
    cancel_event=None,
):
    """流式执行RAG查询，生成阶段逐token yield

    与同步版 query() 的关系：
        两者**不共享代码**，是各自独立实现的两条链路（同步走 LangGraph 状态机，
        流式走手写的顺序流程）。因此任何闸门/口径的改动都必须**两边同时改**，
        否则会出现「同一个问题，网页流式和 API 同步返回不同结论」的诡异现象。

    Yields:
        dict: {"type": "token", "content": "..."} — 生成token
              {"type": "metadata", "state": {...}} — 最终完整状态
        metadata 一定在最后一条，且只发一次；调用方可以据此判断流结束。
    """
    import os as _os
    import threading as _threading
    import time as _t

    _trace_enabled = _os.getenv("DEEP_RAG_STAGE_TRACE", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    _trace_lock = _threading.Lock()

    def _stage(m):
        """仅在显式开启 DEEP_RAG_STAGE_TRACE=1 时把阶段名加锁追加写入 logs/stage_trace.log。"""
        if not _trace_enabled:
            return
        try:
            _os.makedirs("logs", exist_ok=True)
            log_path = "logs/stage_trace.log"
            with _trace_lock:
                # 单文件超过 5MB 时轮转覆盖，防止无界增长
                if (
                    _os.path.exists(log_path)
                    and _os.path.getsize(log_path) > 5 * 1024 * 1024
                ):
                    _os.replace(log_path, log_path + ".1")
                with open(log_path, "a", encoding="utf-8") as _f:
                    _f.write(f"{_t.strftime('%H:%M:%S')} {m}\n")
                    _f.flush()
        except Exception as _stage_exc:
            log.debug("[Stream] 写入 stage_trace.log 失败: %s", _stage_exc)

    _stage("START")
    _t_start = _t.time()
    from src.observability.diagnostics import (
        begin_diag_ctx,
        build_query_diagnostics,
        reset_diag_ctx,
    )

    _diag_tok = begin_diag_ctx()
    try:
        yield from _stream_query_body(
            question,
            collection_name=collection_name,
            max_retries=max_retries,
            mode=mode,
            prior_context=prior_context,
            dialog_turns=dialog_turns,
            top_k=top_k,
            run_checks=run_checks,
            allow_web=allow_web,
            profile=profile,
            cancel_event=cancel_event,
            _t=_t,
            _t_start=_t_start,
            _stage=_stage,
            _build_diag=build_query_diagnostics,
        )
    finally:
        reset_diag_ctx(_diag_tok)


def _stream_query_body(
    question: str,
    collection_name: str = "default",
    max_retries: int = 2,
    mode: str | None = None,
    prior_context: str = "",
    dialog_turns: list | None = None,
    top_k: int = 8,
    run_checks: bool = True,
    allow_web: bool = True,
    profile: str = "",
    cancel_event=None,
    _t=None,
    _t_start: float = 0.0,
    _stage=None,
    _build_diag=None,
):
    import time as _stdlib_time

    _clock = _t if _t is not None else _stdlib_time
    _emit_stage = _stage if callable(_stage) else (lambda _msg: None)
    _t = _clock
    _stage = _emit_stage
    from src.agents.conflict_resolver import (
        resolve_conflicts_offline as resolve_conflicts,
    )
    from src.agents.doc_grader import check_confidence
    from src.agents.doc_grader import grade_documents_offline as grade_documents
    from src.agents.fact_checker import check_facts_offline as check_facts
    from src.agents.generator import (
        generate_answer_stream,
        generate_direct_answer_stream,
    )
    from src.agents.query_analyzer import analyze_query_offline as analyze_query
    from src.agents.query_analyzer import needs_rag
    from src.retrieval.web_fallback import web_search_fallback

    if not prior_context and dialog_turns:
        try:
            from src.agents.dialog_context import build_prior_context, consistency_hint

            prior_context = build_prior_context(
                question, dialog_turns
            ) + consistency_hint(question, dialog_turns)
        except Exception:
            prior_context = ""
    prior_context = (prior_context or "").strip()

    actual_mode = mode or get_retrieval_mode()

    # v2.9.2 时效新闻 + v2.8.3/v2.9.1 闲聊/拒识
    from src.agents.query_analyzer import is_realtime_query, make_refuse_answer

    is_rt, rt_why = is_realtime_query(question)
    if is_rt:
        out = _query_realtime_web(question, collection_name, [], rt_why)
        if _build_diag:
            out["diagnostics"] = _build_diag(
                out,
                elapsed_ms=int((_t.time() - _t_start) * 1000),
                skip_reason=rt_why,
            )
        ans = out.get("answer") or ""
        if ans:
            yield {"type": "token", "content": ans}
        yield {"type": "metadata", "state": out}
        return

    rag_needed, skip_reason = needs_rag(question)
    _stage(f"NEEDS_RAG={rag_needed}")
    if not rag_needed:
        import time as _time

        _start = _time.time()
        if str(skip_reason).startswith("不可答"):
            log.info(f"[Stream v2.9.1] 拒识（{skip_reason}）: {question[:50]}")
            ans = make_refuse_answer(skip_reason)
            yield {"type": "token", "content": ans}
            _elapsed = _time.time() - _start
            _ref_state = {
                "question": question,
                "collection_name": collection_name,
                "answer": ans,
                "citations": [],
                "retrieved_docs": [],
                "graded_docs": [],
                "relevant_count": 0,
                "no_knowledge": True,
                "history": [f"[v2.9.1] {skip_reason}，拒识 ({_elapsed:.1f}s)"],
                "current_step": "done",
                "hallucination_score": 0.0,
                "fact_check_passed": True,
                "unsupported_claims": [],
                "conflicts": [],
                "web_results": [],
                "retry_count": 0,
                "need_human_review": False,
                "errors": [],
            }
            if _build_diag:
                _ref_state["diagnostics"] = _build_diag(
                    _ref_state,
                    elapsed_ms=int(_elapsed * 1000),
                    refuse_reason=str(skip_reason),
                )
            yield {
                "type": "metadata",
                "state": _ref_state,
            }
            return
        log.info(
            f"[Stream v2.8.3] 跳过RAG（{skip_reason}），直接LLM流式回答: {question[:50]}"
        )
        answer_parts = []
        for token in generate_direct_answer_stream(question):
            answer_parts.append(token)
            yield {"type": "token", "content": token}
        _elapsed = _time.time() - _start
        _dir_state = {
            "question": question,
            "collection_name": collection_name,
            "answer": "".join(answer_parts),
            "citations": [],
            "retrieved_docs": [],
            "graded_docs": [],
            "relevant_count": 0,
            "history": [f"[v2.8.3] {skip_reason}，跳过RAG直接回答 ({_elapsed:.1f}s)"],
            "current_step": "done",
            "hallucination_score": 1.0,
            "fact_check_passed": True,
            "unsupported_claims": [],
            "conflicts": [],
            "web_results": [],
            "retry_count": 0,
            "need_human_review": False,
            "errors": [],
        }
        if _build_diag:
            _dir_state["diagnostics"] = _build_diag(
                _dir_state,
                elapsed_ms=int(_elapsed * 1000),
                skip_reason=str(skip_reason),
            )
        yield {
            "type": "metadata",
            "state": _dir_state,
        }
        return

    # ReAct模式不支持流式，降级为普通query
    if actual_mode == "agentic_react":
        result = query(question, collection_name, max_retries, mode)
        yield {"type": "token", "content": result.get("answer", "")}
        yield {"type": "metadata", "state": result}
        return

    # 1. 查询分析
    log.info(f"[Stream] Analyzing query: {question[:50]}")
    _stage("ANALYZE_START")
    analyze_result = analyze_query(question)
    _stage("ANALYZE_DONE")
    yield {
        "type": "stage",
        "name": "analyze",
        "label": "分析问题",
        "elapsed_ms": int((_t.time() - _t_start) * 1000),
    }
    rewritten_query = analyze_result["rewritten_query"] or question

    # 2. 检索
    # 两条检索后端由 actual_mode 决定：
    #   enhanced → 走 get_enhanced_retriever（多路召回，返回结构含 'results'）
    #   其他     → 走 indexer + 单路检索器（USE_QDRANT 决定 Qdrant 还是本地 Hybrid）
    # 两边的返回结构不同，所以才要在 enhanced 分支里手工做一次字段归一化。
    query_to_retrieve = rewritten_query
    _stage("RETRIEVE_START")
    if actual_mode == "enhanced":
        retriever = get_enhanced_retriever(collection_name)
        retrieve_result = retriever.retrieve(
            query_to_retrieve, top_k=int(top_k), mode="enhanced"
        )
        # 归一化：把各后端的字段名统一成下游（评分/生成/引用）认的这一套。
        # content 与 text 互为兜底，是因为不同后端只管填其中一个。
        docs = [
            {
                "text": doc.get("text", ""),
                "source": doc.get("source", "unknown"),
                "page": doc.get("page", 0),
                "metadata": doc.get("metadata", {}),
                "similarity": doc.get("similarity", 0.0),
                "content": doc.get("text", doc.get("content", "")),
                "doc_id": str(i),
            }
            for i, doc in enumerate(retrieve_result["results"])
        ]
    else:
        from src.pipeline.caches import _peek_cached_bm25

        indexer = get_indexer(collection_name)
        cached_bm25 = _peek_cached_bm25(collection_name) if USE_QDRANT else None
        retriever_obj = (
            QdrantHybridRetriever(indexer, bm25=cached_bm25)
            if USE_QDRANT
            else HybridRetriever(indexer)
        )
        docs = retriever_obj.retrieve(query_to_retrieve, top_k=int(top_k))
    _stage("RETRIEVE_DONE")
    yield {
        "type": "stage",
        "name": "retrieve",
        "label": f"检索到 {len(docs)} 篇",
        "elapsed_ms": int((_t.time() - _t_start) * 1000),
    }

    log.info(f"[Stream] Retrieved {len(docs)} docs")

    # 3. 文档评分
    _stage("GRADE_START")
    graded = grade_documents(question, docs)
    relevant_count = sum(1 for d in graded if d["grade"] == "relevant")
    source_docs = [d for d in graded if d["grade"] in ("relevant", "ambiguous")]

    log.info(f"[Stream] Graded: {relevant_count} relevant")
    _stage("GRADE_DONE")
    yield {
        "type": "stage",
        "name": "grade",
        "label": f"筛出 {relevant_count} 篇可用",
        "elapsed_ms": int((_t.time() - _t_start) * 1000),
    }

    # 4. 如果无相关文档，尝试web兜底
    web_results = []
    if allow_web and relevant_count == 0 and max_retries > 0:
        from src.pipeline_routing import filter_real_web_results

        web_results = filter_real_web_results(web_search_fallback(question))
        for wr in web_results:
            source_docs.append(
                {**wr, "grade": "relevant", "relevance_score": 0.5, "reasoning": "web"}
            )

    # 4.5 间接提示注入观测扫描（不修改文档内容，告警随诊断与日志留痕）
    injection_warnings: list[str] = []
    try:
        from src.security.input_guard import scan_untrusted_context

        injection_warnings = scan_untrusted_context(source_docs)
        if injection_warnings:
            log.warning(
                "[Stream] 检索片段命中可疑间接注入信号: %s", injection_warnings[:5]
            )
    except Exception as _inj_exc:
        log.debug("[Stream] 间接注入扫描跳过: %s", _inj_exc)

    # 5. 流式生成（注入多轮 prior）
    if prior_context:
        source_docs = [
            {
                "doc_id": "dialog_prior",
                "content": prior_context[:1200],
                "source": "会话已确认事实",
                "page": 0,
                "grade": "relevant",
                "relevance_score": 1.0,
                "reasoning": "dialog_consistency",
            }
        ] + source_docs
    log.info(f"[Stream] Generating answer (streaming)... prior={bool(prior_context)}")
    _stage("GENERATE_START")
    yield {
        "type": "stage",
        "name": "generate",
        "label": "生成答案",
        "elapsed_ms": int((_t.time() - _t_start) * 1000),
    }
    answer_parts = []
    _tok_n = 0
    _stream_err = ""
    try:
        for token in generate_answer_stream(
            question,
            source_docs,
            prior_context=prior_context,
            question_type=str(analyze_result.get("question_type") or ""),
            profile=profile,
        ):
            if cancel_event is not None and cancel_event.is_set():
                log.info("[Stream] 收到取消信号，提前停止生成循环")
                return
            answer_parts.append(token)
            _tok_n += 1
            if _tok_n % 5 == 0:
                _stage(f"GEN_TOKEN {_tok_n}")
            yield {"type": "token", "content": token}
    except Exception as exc:
        _stream_err = str(exc)
        log.warning(
            "[Stream] generate_answer_stream failed, falling back to offline answer: %s",
            exc,
        )

    answer = "".join(answer_parts)
    if not answer.strip():
        try:
            from src.observability.diagnostics import record_offline_fallback

            record_offline_fallback(_stream_err or "empty_stream_answer")
        except Exception as _diag_exc:
            log.debug("[Stream] 记录离线降级诊断失败: %s", _diag_exc)
        from src.agents.generator import generate_answer_offline

        offline_res = generate_answer_offline(question, source_docs)
        fallback_text = (offline_res.get("answer") or "").strip() or (
            "【直接回答】当前模型响应超时或未返回正文，已保留上方检索参考片段。\n\n【引用来源】（见参考片段）"
        )
        answer = fallback_text
        yield {"type": "token", "content": fallback_text}
    elif _stream_err:
        # 流已输出部分正文后中途异常：补齐提示，仍继续落到下方校验与终态 metadata。
        _tail = "\n\n（注：生成流中途中断，以上为已返回片段及上方检索参考。）"
        answer += _tail
        yield {"type": "token", "content": _tail}
    _stage("GENERATE_DONE")
    log.info(f"[Stream] Answer generated ({len(answer)} chars)")

    # 6. 事实校验
    _stage("FACTS_START")
    if run_checks:
        fact_result = check_facts(answer, source_docs)
    else:
        # 快速档：跳过逐句事实校验，明确标 skipped，不伪造通过。
        # 键名必须与 check_facts 返回一致（hallucination_score 而非 score），
        # 否则 final_state 取值会 KeyError——这里踩过一次。
        fact_result = {
            "passed": True,
            "hallucination_score": 0.0,
            "unsupported_claims": [],
            "skipped": True,
        }

    # 7. 冲突检测
    relevant_graded = [d for d in graded if d["grade"] == "relevant"]
    _stage("CONFLICTS_START")
    conflicts = resolve_conflicts(question, relevant_graded) if run_checks else []
    _stage("CONFLICTS_DONE")

    # 8. 统一使用 [n] 编号 + 原文片段定位提取引用（拒答态禁用 top-1 fallback，避免强贴无关来源）
    from src.agents.citation_extractor import extract_citations

    _looks_refused = len(source_docs) == 0 or ("知识库中未找到可靠依据" in answer)
    citations = extract_citations(
        answer, source_docs, mode="hybrid", allow_fallback=not _looks_refused
    )

    # 8.5 接入 CitationValidator（与同步链路 build.py 对齐，只记结构化验证与日志，不改写已流式输出的正文）
    citation_validation_dict = None
    if run_checks and not _looks_refused:
        try:
            from src.agents.citation_validator import get_validator

            cv = get_validator().validate(answer, len(source_docs))
            citation_validation_dict = cv.to_dict()
            if cv.orphan_claims and cv.citation_rate < 0.5:
                log.warning(
                    "[Stream][CitationValidator] %s 条断言未标注引用, 引用率=%.0f%%",
                    len(cv.orphan_claims),
                    cv.citation_rate * 100,
                )
        except Exception as _cv_exc:
            log.debug("[Stream][CitationValidator] 验证跳过: %s", _cv_exc)

    # 9. 构造完整 state 与对齐同步链路的出口守卫
    no_knowledge = len(source_docs) == 0 or (
        "知识库中未找到可靠依据" in answer and not citations
    )
    final_state = {
        "question": question,
        "collection_name": collection_name,
        "question_type": analyze_result.get("question_type", "factual"),
        "rewritten_query": rewritten_query,
        "search_queries": analyze_result.get("search_queries", []),
        "retrieved_docs": docs,
        "graded_docs": graded,
        "relevant_count": relevant_count,
        "irrelevant_count": sum(1 for d in graded if d["grade"] == "irrelevant"),
        "retrieval_decision": "generate" if relevant_count >= 1 else "web_search",
        "answer": answer,
        "citations": citations,
        "no_knowledge": no_knowledge,
        "hallucination_score": (
            0.0 if no_knowledge else fact_result["hallucination_score"]
        ),
        "fact_check_passed": True if no_knowledge else fact_result["passed"],
        "fact_check_skipped": bool(fact_result.get("skipped")) or no_knowledge,
        "unsupported_claims": [] if no_knowledge else fact_result["unsupported_claims"],
        "conflicts": [] if no_knowledge else conflicts,
        "web_results": web_results,
        "current_step": "completed",
        "retry_count": 0,
        "max_retries": max_retries,
        "need_human_review": check_confidence(graded),
        "errors": [_stream_err] if _stream_err else [],
        "security_warnings": injection_warnings,
        "citation_validation": citation_validation_dict,
        "mode": actual_mode,
        "history": [
            f"Query type: {analyze_result.get('question_type', 'unknown')}",
            f"Retrieved {len(docs)} docs",
            f"Graded: {relevant_count} relevant",
            f"Generated {len(answer)} chars",
            (
                "Fact check: skipped"
                if fact_result.get("skipped")
                else f"Fact check: {fact_result['hallucination_score']:.2f}"
            ),
        ],
        "used_tools": [],
        "agent_reason": "",
        "retrieval_round": 0,
    }
    # 与同步 query() 出口对齐：域名不匹配与专名零证据/空答拒答守卫
    try:
        final_state = _guard_domain_mismatch(question, final_state)
        final_state = _ensure_answer_or_refuse(question, final_state)
    except Exception as _guard_exc:
        log.debug("[Stream] 出口守卫执行跳过: %s", _guard_exc)
    if _build_diag:
        final_state["diagnostics"] = _build_diag(
            final_state,
            elapsed_ms=int((_t.time() - _t_start) * 1000),
            profile=profile,
            top_k=int(top_k),
            run_checks=bool(run_checks),
        )

    _maybe_record_error(question, final_state)
    yield {"type": "metadata", "state": final_state}


def batch_query(
    questions: list[str],
    collection_name: str = "default",
    max_retries: int = 2,
    mode: str | None = None,
    max_workers: int = 1,
) -> list[dict]:
    """串行批量查询 — 逐个处理，避免LLM并发导致429（v2.8更新）

    v2.6: 使用ThreadPoolExecutor并行处理（max_workers=4）
    v2.8: 改为串行处理（max_workers=1），配合全局LLM锁
          保证一次只有一个请求到LLM，彻底消除429

    Args:
        questions: 问题列表
        collection_name: 知识库名称
        max_retries: 最大重试次数
        mode: 检索模式
        max_workers: 固定为1（v2.8：串行模式，避免429）

    Returns:
        按输入顺序排列的结果列表
    """
    results = []

    for i, question in enumerate(questions):
        log.info(
            f"[BatchQuery v2.8] Processing {i+1}/{len(questions)}: {question[:50]}"
        )
        try:
            result = query(
                question,
                collection_name=collection_name,
                max_retries=max_retries,
                mode=mode,
            )
            results.append(result)
        except Exception as e:
            # 单题失败不中断整批：塞一条占位结果继续跑，保证返回列表长度与输入等长。
            # 调用方（评测脚本）靠 len(results) == len(questions) 做对位，
            # 所以这里**必须** append 而不是 continue。
            log.error(f"[BatchQuery] Question #{i} failed: {e}")
            results.append(
                {
                    "question": question,
                    "answer": f"查询失败：{e}",
                    "error": str(e),
                    "current_step": "error",
                }
            )

    return results


# === v2.8.5: 精准模式（双Agent并行+矛盾检测+重新搜索）===


def _precision_re_search(
    question: str, conflict_points: list[str], collection_name: str = "default"
) -> list:
    """精准模式重新搜索 — 基于矛盾点构造新查询检索

    将矛盾点作为额外关键词加入搜索，检索与矛盾相关的文档。
    """
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.cache import get_cached_bm25, get_cached_documents
    from src.retrieval.hybrid_retriever import ParallelHybridRetriever as NewHybrid

    indexer = get_indexer(collection_name)

    # 将矛盾点拼接成额外搜索词
    conflict_query = f"{question} {' '.join(conflict_points[:3])}"

    try:

        def _fetch_docs():
            import logging as _logging

            _log = _logging.getLogger("deeprag")
            bm25_docs = []

            if USE_QDRANT:
                # Qdrant: 从检索器获取所有文档
                try:
                    offset = None
                    while True:
                        pts, offset = indexer.retriever.client.scroll(
                            collection_name=indexer.collection_name,
                            limit=10000,
                            offset=offset,
                            with_payload=True,
                            with_vectors=False,
                        )
                        for point in pts:
                            payload = point.payload or {}
                            bm25_docs.append(
                                {
                                    "doc_id": payload.get("doc_id", str(point.id)),
                                    "content": payload.get("content", ""),
                                    "source": payload.get("source", ""),
                                    "page": payload.get("page", 0),
                                    "metadata": payload,
                                }
                            )
                        if offset is None:
                            break
                except Exception as e:
                    _log.warning(f"[Qdrant] 文档读取失败: {e}")
            else:
                # ChromaDB: 从集合读取
                all_collections = indexer.get_all_collections()
                for col in all_collections:
                    try:
                        col_data = _batch_get_all(col)
                        for i, (doc_text, meta) in enumerate(
                            zip(
                                col_data.get("documents", []),
                                col_data.get("metadatas", []),
                            )
                        ):
                            bm25_docs.append(
                                {
                                    "doc_id": (
                                        col_data.get("ids", [f"doc_{i}"])[i]
                                        if i < len(col_data.get("ids", []))
                                        else f"doc_{i}"
                                    ),
                                    "content": doc_text,
                                    "source": meta.get("source", "unknown"),
                                    "page": meta.get("page", 0),
                                    "metadata": meta,
                                }
                            )
                    except Exception as e:
                        _log.warning(
                            f"[Precision re-search] 子集合 {col.name} 读取失败: {e}"
                        )
            return bm25_docs

        bm25 = get_cached_bm25(
            collection_name,
            lambda: BM25Retriever(get_cached_documents(collection_name, _fetch_docs)),
        )

        if bm25:
            if USE_QDRANT:
                hybrid = QdrantHybridRetriever(indexer, bm25=bm25)
            else:
                hybrid = NewHybrid(bm25, indexer)
            docs = hybrid.search(conflict_query, top_k=8)

            # Rerank
            if docs:
                from src.config import ENABLE_RERANKER

                if ENABLE_RERANKER:
                    try:
                        from src.retrieval.reranker import Reranker

                        reranker = Reranker()
                        docs = reranker.rerank(conflict_query, docs[:8], top_k=5)
                    except Exception:
                        docs = docs[:5]
                else:
                    docs = docs[:5]

            log.info(f"[Precision re-search] 检索到 {len(docs)} 篇新文档")
            return docs
    except Exception as e:
        log.error(f"[Precision re-search] 失败: {e}")

    return []


def precision_query(
    question: str,
    collection_name: str = "default",
    max_retries: int = 2,
    model_a: str = "THUDM/GLM-Z1-9B-0414",
    model_b: str = "glm-4-flash",
    compare_model: str = "glm-4-flash",
    strategy_a: str = "socratic",
    strategy_b: str = "concise",
    fast_mode: bool = True,
) -> dict:
    """精准模式查询 — 双Agent并行回答+矛盾检测+重新搜索

    v2.8.6最优配置（Harness测试验证）:
    - 模型: Z1+Flash交叉（准确率7.93/10, 速度6.33s）
    - 策略: socratic+concise（准确率8.9/10, 速度6.04s）
    - 快速模式: 本地启发式检测（省2-3s LLM对比）
    - 矛盾时: 返回双答案让用户自行分辨

    Args:
        question: 用户问题
        collection_name: 知识库名称
        max_retries: 最大重试次数

    Returns:
        完整结果dict（含双Agent对比元数据）
    """
    import time as _time

    from src.agents.conflict_resolver import (
        resolve_conflicts_offline as resolve_conflicts,
    )
    from src.agents.doc_grader import grade_documents_offline as grade_documents
    from src.agents.dual_agent import precision_generate
    from src.agents.fact_checker import check_facts_offline as check_facts
    from src.agents.query_analyzer import analyze_query_offline as analyze_query
    from src.agents.query_analyzer import needs_rag
    from src.retrieval.web_fallback import web_search_fallback

    log.info(f"[Precision v2.8.5] 开始精准模式查询: {question[:50]}")
    t0 = _time.time()

    # v2.8.3: 常识/闲聊问题跳过RAG
    rag_needed, skip_reason = needs_rag(question)
    if not rag_needed:
        log.info(f"[Precision] 跳过RAG（{skip_reason}），直接LLM回答")
        from src.agents.generator import generate_direct_answer

        answer = generate_direct_answer(question)
        return {
            "question": question,
            "collection_name": collection_name,
            "answer": answer,
            "citations": [],
            "retrieved_docs": [],
            "graded_docs": [],
            "relevant_count": 0,
            "history": [f"[Precision] {skip_reason}，跳过RAG直接回答"],
            "current_step": "done",
            "hallucination_score": 1.0,
            "fact_check_passed": True,
            "unsupported_claims": [],
            "conflicts": [],
            "web_results": [],
            "retry_count": 0,
            "need_human_review": False,
            "errors": [],
            "answer_a": answer,
            "answer_b": answer,
            "verdict": "skipped",
            "conflict_points": [],
            "recommendation": "none",
            "re_searched": False,
        }

    # 1. 查询分析
    analyze_result = analyze_query(question)
    rewritten_query = analyze_result["rewritten_query"] or question

    # 2. 检索（复用Enhanced模式）
    query_to_retrieve = rewritten_query
    try:
        from src.retrieval.bm25_retriever import BM25Retriever
        from src.retrieval.cache import get_cached_bm25, get_cached_documents
        from src.retrieval.hybrid_retriever import ParallelHybridRetriever as NewHybrid

        indexer = get_indexer(collection_name)

        def _fetch_docs():
            import logging as _logging

            _log = _logging.getLogger("deeprag")
            bm25_docs = []

            if USE_QDRANT:
                # Qdrant: 从检索器获取所有文档
                try:
                    offset = None
                    while True:
                        pts, offset = indexer.retriever.client.scroll(
                            collection_name=indexer.collection_name,
                            limit=10000,
                            offset=offset,
                            with_payload=True,
                            with_vectors=False,
                        )
                        for point in pts:
                            payload = point.payload or {}
                            bm25_docs.append(
                                {
                                    "doc_id": payload.get("doc_id", str(point.id)),
                                    "content": payload.get("content", ""),
                                    "source": payload.get("source", ""),
                                    "page": payload.get("page", 0),
                                    "metadata": payload,
                                }
                            )
                        if offset is None:
                            break
                except Exception as e:
                    _log.warning(f"[Qdrant] 文档读取失败: {e}")
            else:
                # ChromaDB: 从集合读取
                all_collections = indexer.get_all_collections()
                for col in all_collections:
                    try:
                        col_data = _batch_get_all(col)
                        for i, (doc_text, meta) in enumerate(
                            zip(
                                col_data.get("documents", []),
                                col_data.get("metadatas", []),
                            )
                        ):
                            bm25_docs.append(
                                {
                                    "doc_id": (
                                        col_data.get("ids", [f"doc_{i}"])[i]
                                        if i < len(col_data.get("ids", []))
                                        else f"doc_{i}"
                                    ),
                                    "content": doc_text,
                                    "source": meta.get("source", "unknown"),
                                    "page": meta.get("page", 0),
                                    "metadata": meta,
                                }
                            )
                    except Exception as e:
                        _log.warning(f"[Precision] 子集合 {col.name} 读取失败: {e}")
            return bm25_docs

        bm25 = get_cached_bm25(
            collection_name,
            lambda: BM25Retriever(get_cached_documents(collection_name, _fetch_docs)),
        )

        if bm25:
            if USE_QDRANT:
                hybrid = QdrantHybridRetriever(indexer, bm25=bm25)
            else:
                hybrid = NewHybrid(bm25, indexer)
            docs = hybrid.search(query_to_retrieve, top_k=15)

            if docs:
                from src.config import ENABLE_RERANKER

                if ENABLE_RERANKER:
                    try:
                        from src.retrieval.reranker import Reranker

                        reranker = Reranker()
                        docs = reranker.rerank(query_to_retrieve, docs[:8], top_k=5)
                    except Exception:
                        docs = docs[:5]
                else:
                    docs = docs[:5]

            log.info(f"[Precision] 检索到 {len(docs)} 篇文档")
        else:
            docs = []
    except Exception as e:
        log.warning(f"[Precision] 检索失败: {e}")
        docs = []

    # 3. 文档评分
    graded = grade_documents(question, docs)
    relevant_count = sum(1 for d in graded if d["grade"] == "relevant")
    source_docs = [d for d in graded if d["grade"] in ("relevant", "ambiguous")]

    log.info(f"[Precision] 评分: {relevant_count} 篇相关")

    # 4. 无文档时Web兜底
    web_results = []
    if relevant_count == 0:
        from src.pipeline_routing import filter_real_web_results

        web_results = filter_real_web_results(web_search_fallback(question))
        for wr in web_results:
            source_docs.append(
                {**wr, "grade": "relevant", "relevance_score": 0.5, "reasoning": "web"}
            )

    # 5. 双Agent精准生成
    def _re_search_fn(q, conflict_points):
        return _precision_re_search(q, conflict_points, collection_name)

    # v2.8.6: 使用Harness验证的最优配置
    precision_result = precision_generate(
        question,
        source_docs,
        re_search_fn=_re_search_fn,
        model_a=model_a,
        model_b=model_b,
        compare_model=compare_model,
        strategy_a=strategy_a,
        strategy_b=strategy_b,
        fast_mode=fast_mode,
        show_both_on_conflict=True,
    )

    # 6. 事实校验
    fact_result = check_facts(precision_result["answer"], source_docs)

    # 7. 冲突检测
    relevant_graded = [d for d in graded if d["grade"] == "relevant"]
    conflicts = resolve_conflicts(question, relevant_graded)

    elapsed = round(_time.time() - t0, 2)
    log.info(
        f"[Precision] 完成: verdict={precision_result['verdict']}, "
        f"re_searched={precision_result['re_searched']}, {elapsed}s"
    )

    out = {
        "question": question,
        "collection_name": collection_name,
        "question_type": analyze_result.get("question_type", "factual"),
        "rewritten_query": rewritten_query,
        "search_queries": analyze_result.get("search_queries", []),
        "retrieved_docs": docs,
        "graded_docs": graded,
        "relevant_count": relevant_count,
        "irrelevant_count": sum(1 for d in graded if d["grade"] == "irrelevant"),
        "retrieval_decision": "generate" if relevant_count >= 1 else "web_search",
        "answer": precision_result["answer"],
        "citations": precision_result["citations"],
        "hallucination_score": fact_result["hallucination_score"],
        "fact_check_passed": fact_result["passed"],
        "fact_check_skipped": bool(fact_result.get("skipped")),
        "unsupported_claims": fact_result["unsupported_claims"],
        "conflicts": conflicts,
        "web_results": web_results,
        "current_step": "precision_completed",
        "retry_count": 0,
        "max_retries": max_retries,
        "need_human_review": False,
        "errors": [],
        "history": [
            f"Query type: {analyze_result.get('question_type', 'unknown')}",
            f"Retrieved {len(docs)} docs",
            f"Graded: {relevant_count} relevant",
        ]
        + precision_result["history"]
        + [
            (
                "Fact check: skipped"
                if fact_result.get("skipped")
                else f"Fact check: {fact_result['hallucination_score']:.2f}"
            ),
            f"Total: {elapsed}s",
        ],
        # 精准模式专属元数据
        "answer_a": precision_result["answer_a"],
        "answer_b": precision_result["answer_b"],
        "strategy_a": precision_result.get("strategy_a", "direct"),
        "strategy_b": precision_result.get("strategy_b", "analytical"),
        "elapsed_a": precision_result.get("elapsed_a", 0),
        "elapsed_b": precision_result.get("elapsed_b", 0),
        "verdict": precision_result["verdict"],
        "conflict_points": precision_result["conflict_points"],
        "recommendation": precision_result["recommendation"],
        "re_searched": precision_result["re_searched"],
        "show_both": precision_result.get("show_both", False),
    }
    _maybe_record_error(question, out)
    return out
