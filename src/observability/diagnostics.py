"""单次查询透明诊断汇总（零外网、零新依赖、向后兼容）。

目标：把检索链路真实产出的 BM25 / 向量 / RRF / 重排分数、来源折叠与参考文献降权、
离线规则节流步骤、拒识/降级原因、Failover 切换记录与单次 Token/TTFT 口径，
按请求隔离（ContextVar）打包成可序列化字典透传给前端诊断台与 /query 响应。
"""

from __future__ import annotations

import contextvars
import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

log = logging.getLogger(__name__)

# 脱敏：防止任何异常摘要把 Bearer / sk- / key= 参数带出到前端或日志
_SECRET_RE = re.compile(
    r"(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|(?:api[_-]?key|token)\s*[:=]\s*[^\s,;\"']+)",
    re.IGNORECASE,
)

_DIAG_CTX: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "deeprag_query_diag_ctx", default=None
)


def _new_ctx() -> Dict[str, Any]:
    return {
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
        "cost_usd": 0.0,
        "token_method": "",
        "ttft_ms": None,
        "llm_model_raw": "",
        "offline_fallback": False,
        "offline_reason": "",
        "failover_events": [],
    }


def begin_diag_ctx() -> contextvars.Token:
    """在单次查询入口开启隔离的诊断上下文。"""
    return _DIAG_CTX.set(_new_ctx())


def reset_diag_ctx(token: contextvars.Token) -> None:
    """查询结束时还原 ContextVar，避免跨请求串味。"""
    try:
        _DIAG_CTX.reset(token)
    except (ValueError, LookupError):
        return None


def get_diag_ctx() -> Optional[Dict[str, Any]]:
    return _DIAG_CTX.get()


def _sanitize_text(raw: Any, limit: int = 120) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return ""
    txt = _SECRET_RE.sub("[REDACTED]", txt)
    txt = re.sub(r"\s+", " ", txt)
    return txt[:limit]


def _format_slot_label(raw: str) -> str:
    text = (raw or "").strip()
    if not text:
        return ""
    if "|" in text:
        left, right = text.split("|", 1)
        prov = left.split(":", 1)[0].strip() if ":" in left else left.strip()
        model = right.strip()
        if prov and model:
            return f"{prov}/{model}"
        return model or left.strip()
    return text


def record_failover_event(prev_name: str, next_name: str, reason: str = "") -> None:
    """记录一次真实的 RuntimeFailoverLLM 槽位切换（仅在当前存在诊断上下文时生效）。"""
    ctx = _DIAG_CTX.get()
    if ctx is None:
        return
    events = ctx.setdefault("failover_events", [])
    if len(events) >= 12:
        return
    events.append(
        {
            "from": _format_slot_label(prev_name)[:64],
            "to": _format_slot_label(next_name)[:64],
            "reason": _sanitize_text(reason, 100),
        }
    )


def record_ttft(ttft_ms: float, model_raw: str = "") -> None:
    """记录首字耗时（毫秒），保留首次有效值。"""
    ctx = _DIAG_CTX.get()
    if ctx is None:
        return
    if ctx.get("ttft_ms") is None and ttft_ms >= 0:
        ctx["ttft_ms"] = int(round(ttft_ms))
    if model_raw:
        ctx["llm_model_raw"] = _format_slot_label(model_raw)[:80]


def record_offline_fallback(reason: str = "") -> None:
    """标记本次生成实际回落到了离线摘要兜底。"""
    ctx = _DIAG_CTX.get()
    if ctx is None:
        return
    ctx["offline_fallback"] = True
    if reason:
        ctx["offline_reason"] = _sanitize_text(reason, 120)


def record_llm_usage(
    input_text: str,
    output_text: str,
    model: str = "",
) -> None:
    """记录一次实际 LLM 调用的 Token 与成本，并同步写入全局 cost_tracker。"""
    model_name = _format_slot_label(model) or "unknown"
    in_tok = 0
    out_tok = 0
    cost_usd = 0.0
    method = "approx_1.3_per_char"

    try:
        from src.observability.cost_tracker import TIKTOKEN_AVAILABLE, cost_tracker

        usage = cost_tracker.track(input_text or "", output_text or "", model_name)
        in_tok = int(usage.input_tokens)
        out_tok = int(usage.output_tokens)
        cost_usd = float(usage.cost_usd)
        if (
            TIKTOKEN_AVAILABLE
            and not getattr(cost_tracker, "_tiktoken_disabled", True)
            and cost_tracker.encodings.get(model_name) is not None
        ):
            method = "tiktoken"
    except Exception as exc:
        log.debug("[Diagnostics] cost_tracker 记账降级为字符估算: %s", exc)
        in_tok = int(len(input_text or "") * 1.3)
        out_tok = int(len(output_text or "") * 1.3)
        cost_usd = 0.0
        method = "approx_1.3_per_char"

    ctx = _DIAG_CTX.get()
    if ctx is None:
        return
    ctx["llm_calls"] = int(ctx.get("llm_calls") or 0) + 1
    ctx["input_tokens"] = int(ctx.get("input_tokens") or 0) + in_tok
    ctx["output_tokens"] = int(ctx.get("output_tokens") or 0) + out_tok
    ctx["total_tokens"] = ctx["input_tokens"] + ctx["output_tokens"]
    ctx["cost_usd"] = float(ctx.get("cost_usd") or 0.0) + cost_usd
    ctx["token_method"] = method
    if model_name and model_name != "unknown":
        ctx["llm_model_raw"] = model_name[:80]


def _opt_float(val: Any, digits: int = 3) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        return round(float(val), digits)
    except (TypeError, ValueError):
        return None


def _short_source(raw: Any) -> str:
    txt = str(raw or "").strip()
    if not txt:
        return "未知"
    if "://" in txt:
        return txt[:64]
    name = Path(txt.replace("\\", "/")).name or txt
    return name[:64]


def _sanitize_refuse_reason(reason: str) -> str:
    try:
        from src.agents.query_analyzer import _sanitize_refuse_reason as _qa_sanitize

        return _qa_sanitize(reason)
    except Exception:
        raw = (reason or "").strip()
        if not raw:
            return ""
        if "(?:" in raw or "不可答模式" in raw or "|" in raw:
            return "检测到越权指令、系统内部信息探测或当前知识库无法核验的问题"
        return _sanitize_text(raw, 120)


def _compute_stage_deltas(
    stages: Optional[List[Dict[str, Any]]], elapsed_ms: int
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    prev = 0
    for idx, s in enumerate(stages or []):
        if not isinstance(s, dict):
            continue
        name = str(s.get("name") or "")
        label = str(s.get("label") or name)
        if s.get("delta_ms") is not None:
            delta = max(0, int(s.get("delta_ms") or 0))
        elif name == "generate":
            start_ms = int(s.get("elapsed_ms") or prev)
            delta = max(0, int(elapsed_ms or 0) - start_ms) if elapsed_ms else 0
            prev = start_ms
        else:
            cur_ms = int(s.get("elapsed_ms") or prev)
            delta = max(0, cur_ms - prev)
            prev = cur_ms
        out.append({"name": name, "label": label, "delta_ms": delta})
        if idx == 0 and s.get("elapsed_ms") is not None and name != "generate":
            prev = int(s.get("elapsed_ms") or prev)
    return out


def build_query_diagnostics(
    state: Dict[str, Any],
    *,
    stage_timings: Optional[List[Dict[str, Any]]] = None,
    elapsed_ms: int = 0,
    model_label: str = "",
    auto_downgraded: bool = False,
    profile: str = "",
    top_k: int = 0,
    run_checks: Optional[bool] = None,
    skip_reason: str = "",
    refuse_reason: str = "",
) -> Dict[str, Any]:
    """根据最终查询 state 与当前诊断上下文生成结构化透明诊断对象。"""
    from src.config import ENABLE_RERANKER, USE_LLM_PIPELINE_NODES

    ctx = _DIAG_CTX.get() or _new_ctx()
    retrieved = list(state.get("retrieved_docs") or [])
    graded = list(state.get("graded_docs") or [])
    source_list = graded if graded else retrieved

    fusion_paths: List[str] = []
    rerank_mode = ""
    bib_penalized_count = 0
    collapsed_by_src: Dict[str, int] = {}
    candidates: List[Dict[str, Any]] = []
    ambiguous_count = 0
    irrelevant_count = 0
    scores: List[float] = []

    for doc in source_list:
        if not isinstance(doc, dict):
            continue
        meta = doc.get("metadata") or {}
        if not isinstance(meta, dict):
            meta = {}
        grade = str(doc.get("grade") or "")
        if grade == "ambiguous":
            ambiguous_count += 1
        elif grade == "irrelevant":
            irrelevant_count += 1
        rel_score = _opt_float(doc.get("relevance_score"), 3)
        if rel_score is not None:
            scores.append(rel_score)
        for p in meta.get("fusion_paths") or []:
            sp = str(p)
            if sp and sp not in fusion_paths:
                fusion_paths.append(sp)
        if not rerank_mode and meta.get("rerank_mode"):
            rerank_mode = str(meta.get("rerank_mode"))
        if meta.get("bib_penalized"):
            bib_penalized_count += 1
        src_full = str(doc.get("source") or meta.get("source") or "未知")
        collapsed_n = meta.get("source_collapsed_count")
        if isinstance(collapsed_n, int) and collapsed_n > 0:
            collapsed_by_src[src_full] = max(
                collapsed_by_src.get(src_full, 0), collapsed_n
            )

        if len(candidates) < 8:
            matched_paths = [
                str(p)
                for p in (meta.get("matched_paths") or doc.get("matched_paths") or [])
            ]
            fp = meta.get("file_page")
            candidates.append(
                {
                    "source": _short_source(src_full),
                    "page": doc.get("page"),
                    "file_page": fp if isinstance(fp, int) and fp > 0 else None,
                    "grade": grade,
                    "relevance_score": rel_score,
                    "bm25_score": _opt_float(
                        (
                            meta.get("bm25_score")
                            if meta.get("bm25_score") is not None
                            else doc.get("_bm25_score")
                        ),
                        2,
                    ),
                    "vector_score": _opt_float(
                        (
                            meta.get("vector_score")
                            if meta.get("vector_score") is not None
                            else (
                                doc.get("_score")
                                if doc.get("_score") is not None
                                else doc.get("similarity")
                            )
                        ),
                        3,
                    ),
                    "rrf_score": _opt_float(
                        (
                            meta.get("rrf_score")
                            if meta.get("rrf_score") is not None
                            else doc.get("rrf_score")
                        ),
                        4,
                    ),
                    "rerank_score": _opt_float(
                        (
                            meta.get("rerank_score")
                            if meta.get("rerank_score") is not None
                            else doc.get("rerank_score")
                        ),
                        3,
                    ),
                    "matched_paths": matched_paths,
                    "bib_penalized": bool(meta.get("bib_penalized")),
                    "source_collapsed_count": (
                        int(collapsed_n) if isinstance(collapsed_n, int) else 0
                    ),
                    "reasoning": _sanitize_text(doc.get("reasoning") or "", 80),
                }
            )

    if not rerank_mode:
        rerank_mode = "enabled_no_score" if ENABLE_RERANKER else "off"

    no_knowledge = bool(state.get("no_knowledge"))
    fc_skipped = bool(state.get("fact_check_skipped"))
    clean_skip = _sanitize_text(skip_reason, 80)
    clean_refuse = _sanitize_refuse_reason(refuse_reason) if refuse_reason else ""
    if not clean_refuse and no_knowledge:
        if not source_list:
            clean_refuse = "未检索到可用文档片段，触发无据拒答保护"
        elif int(state.get("relevant_count") or 0) == 0:
            clean_refuse = "候选片段均未达到相关性阈值，已拒答防编造"
        else:
            clean_refuse = "回答未能引用可靠依据，触发拒答兜底"

    # 统计真正以确定性规则执行、从而避免调 LLM 的步骤（如实计账，不夸大）
    rule_nodes_executed: List[str] = []
    if clean_refuse and not retrieved:
        rule_nodes_executed = ["needs_rag_refuse"]
    elif clean_skip:
        rule_nodes_executed = ["needs_rag_skip"]
    elif not USE_LLM_PIPELINE_NODES and retrieved:
        rule_nodes_executed = ["analyze_query", "grade_documents"]
        if run_checks is None:
            checks_ran = not fc_skipped
        else:
            checks_ran = bool(run_checks)
        if checks_ran:
            rule_nodes_executed.extend(["check_facts", "resolve_conflicts"])

    skipped_nodes: List[str] = []
    if fc_skipped and retrieved and not no_knowledge:
        skipped_nodes.extend(["check_facts", "resolve_conflicts"])

    return {
        "retrieval": {
            "mode": str(state.get("mode") or ""),
            "collection": str(
                state.get("routed_collection") or state.get("collection_name") or ""
            ),
            "fusion_paths": sorted(fusion_paths),
            "single_path_degraded": len(fusion_paths) == 1,
            "rerank_mode": rerank_mode,
            "retrieved_count": len(retrieved),
            "relevant_count": int(state.get("relevant_count") or 0),
            "ambiguous_count": ambiguous_count,
            "irrelevant_count": irrelevant_count,
            "bib_penalized_count": bib_penalized_count,
            "source_collapsed_total": sum(collapsed_by_src.values()),
            "top_score": max(scores) if scores else None,
            "confidence_low": bool(state.get("need_human_review")),
            "candidates": candidates,
        },
        "guardrails": {
            "pipeline_nodes_mode": (
                "llm" if USE_LLM_PIPELINE_NODES else "offline_rules"
            ),
            "rule_nodes_executed": rule_nodes_executed,
            "llm_nodes_avoided": len(rule_nodes_executed),
            "skipped_nodes": skipped_nodes,
            "refuse_triggered": no_knowledge,
            "refuse_reason": clean_refuse,
            "skip_rag_reason": clean_skip,
            "auto_downgraded": bool(auto_downgraded),
            "profile": str(profile or ""),
            "top_k": int(top_k or 0),
            "fact_check_skipped": fc_skipped,
            "fact_check_passed": bool(state.get("fact_check_passed", True)),
            "hallucination_score": round(
                float(state.get("hallucination_score") or 0.0), 3
            ),
            "web_fallback_count": len(state.get("web_results") or []),
            "used_mock_web": bool(state.get("used_mock_web")),
            "offline_fallback": bool(ctx.get("offline_fallback")),
            "offline_reason": str(ctx.get("offline_reason") or ""),
            "failover_events": list(ctx.get("failover_events") or []),
        },
        "cost": {
            "llm_calls": int(ctx.get("llm_calls") or 0),
            "input_tokens": int(ctx.get("input_tokens") or 0),
            "output_tokens": int(ctx.get("output_tokens") or 0),
            "total_tokens": int(ctx.get("total_tokens") or 0),
            "cost_usd": round(float(ctx.get("cost_usd") or 0.0), 6),
            "token_method": str(
                ctx.get("token_method")
                or (
                    "none"
                    if int(ctx.get("llm_calls") or 0) == 0
                    else "approx_1.3_per_char"
                )
            ),
            "ttft_ms": ctx.get("ttft_ms"),
            "model": str(model_label or ctx.get("llm_model_raw") or ""),
        },
        "timings": {
            "elapsed_ms": int(elapsed_ms or 0),
            "stages": _compute_stage_deltas(stage_timings, elapsed_ms),
        },
    }


def merge_diagnostics(
    base: Optional[Dict[str, Any]],
    *,
    stage_timings: Optional[List[Dict[str, Any]]] = None,
    elapsed_ms: int = 0,
    model_label: str = "",
    auto_downgraded: bool = False,
    profile: str = "",
    top_k: int = 0,
) -> Dict[str, Any]:
    """在 API 出口补齐请求级耗时、速度档降级状态与最终活跃模型标签。"""
    if not isinstance(base, dict) or not base:
        return {}
    out = {
        "retrieval": dict(base.get("retrieval") or {}),
        "guardrails": dict(base.get("guardrails") or {}),
        "cost": dict(base.get("cost") or {}),
        "timings": dict(base.get("timings") or {}),
    }
    if model_label:
        out["cost"]["model"] = model_label
    if auto_downgraded:
        out["guardrails"]["auto_downgraded"] = True
    if profile:
        out["guardrails"]["profile"] = profile
    if top_k:
        out["guardrails"]["top_k"] = int(top_k)
    if elapsed_ms or stage_timings:
        out["timings"] = {
            "elapsed_ms": int(elapsed_ms or out["timings"].get("elapsed_ms") or 0),
            "stages": _compute_stage_deltas(stage_timings, elapsed_ms),
        }
    return out
