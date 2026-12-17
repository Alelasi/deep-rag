#!/usr/bin/env python3
"""DeepRAG 多维度实测评分（走真实 src.graph.query）

维度（约 30+ 项汇总）：
  准确率/关键词命中、完整性、相关性、引用质量、响应速度、
  幻觉分、事实校验通过率、拒识正确率、no_knowledge、
  检索相关文档数、延迟分位、分类/难度拆分、错误率等。

⚠️ 口径声明（对外引用本报告里任何数字之前必读）：
    本评测走**真实链路**（不是 mock），但**判分方式是离线启发式**——
    关键词子串命中、答案长度、标点符号，没有语义判分，也没有人工标注。
    因此：
      · 这些分数**不是**官方 RAGAS 云分数，也**不是**生产 SLA
      · 必须连同题集规模与学科分布一起说；单独抛一个百分比没有意义
      · 综合分的权重是人工设定的（见 score_case 的 weights），
        改权重就等于改口径，必须同步更新对外结论

用法：
  cd deep-rag
  set QDRANT_MODE=server
  .venv\\Scripts\\python.exe evaluation/run_multidim_eval.py
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("QDRANT_MODE", "server")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

REFUSE_MARKERS = (
    "未找到可靠依据",
    "无法基于证据",
    "知识库与外部检索均未找到",
    "无法回答",
    "没有相关",
    "未找到与",
    "不足以回答",
    "无法从知识库",
)

# 免费联网回退：DuckDuckGo 检索 + 项目 get_llm（Groq/Cerebras/硅基/智谱等）
# 不用 CPA grok-4.5（高成本高精度，留给人工/专项；评测默认走免费通道）


def free_web_answer(question: str, timeout: int = 90, max_results: int = 5) -> dict:
    """本地库无答案时：免费搜索 + 免费 LLM 总结。

    搜索：src.retrieval.web_fallback.web_search_fallback（默认 DuckDuckGo，无需 Key）
    生成：src.config.get_llm / get_llm_with_fallback（.env 里十几个免费模型链路）
    """
    # 1) 免费网页检索
    # 默认用 DuckDuckGo（不需要 Key）。可用 EVAL_WEB_ENGINE 环境变量换引擎，
    # 方便对比不同搜索源对评测结果的影响。
    hits: List[dict] = []
    engine = os.environ.get("EVAL_WEB_ENGINE") or "duckduckgo"
    try:
        from src.retrieval.web_fallback import web_search_fallback

        hits = web_search_fallback(question, max_results=max_results, engine=engine) or []
    except Exception as e:
        # 检索失败不中断评测：记为 search_err 继续往下走，
        # 让该题以"无联网证据"的形态被打分，而不是整题报错。
        # 这样评测能跑完全程，失败信息以字段形式留在结果里可供统计。
        hits = []
        search_err = str(e)
    else:
        search_err = None

    # 过滤 mock 假结果（无真实 URL 时也允许仅 LLM 常识答，但标记）
    # mock 结果必须挡在证据之外：拿占位文本当"检索到的网页"喂给 LLM，
    # 会产出一条看起来有据可查、实际全是编的答案——这是最坏的一类污染。
    real_hits = []
    for h in hits:
        meta = h.get("metadata") or {}
        if meta.get("engine") == "mock" or str(h.get("doc_id", "")).startswith("web_mock"):
            continue
        real_hits.append(h)

    snippets = []
    urls = []
    for i, h in enumerate(real_hits[:max_results], 1):
        title = (h.get("metadata") or {}).get("title") or ""
        body = (h.get("content") or h.get("metadata", {}).get("snippet") or "").strip()
        src = h.get("source") or ""
        if src:
            urls.append(src)
        snippets.append(f"[{i}] {title}\n{body[:500]}\n来源: {src}")

    context = "\n\n".join(snippets) if snippets else "（未检索到可用网页片段）"

    # 2) 免费 LLM 总结（走项目已有多后端）
    try:
        from src.config import get_llm, get_llm_with_fallback
        from langchain_core.messages import HumanMessage, SystemMessage
    except Exception as e:
        return {"ok": False, "error": f"import_llm_failed: {e}", "answer": "", "urls": urls}

    llm = None
    try:
        llm = get_llm_with_fallback(temperature=0.2)
    except Exception:
        try:
            llm = get_llm(temperature=0.2)
        except Exception as e:
            return {"ok": False, "error": f"get_llm_failed: {e}", "answer": "", "urls": urls}

    if llm is None:
        return {"ok": False, "error": "llm_unavailable", "answer": "", "urls": urls}

    sys_msg = (
        "你是严谨的学科助教。根据提供的【网页检索片段】回答问题；"
        "片段不足时，可补充公认基础知识，但必须标明哪些来自检索、哪些是常识。"
        "用简明中文，包含关键术语；尽量列出引用编号与URL。"
        "若完全无法作答，只输出 SEARCH_FAILED。"
    )
    user_msg = (
        f"问题：{question}\n\n"
        f"【网页检索片段】\n{context}\n\n"
        "请作答。"
    )

    try:
        # 部分后端不支持 timeout 参数，用线程超时由外层控制
        resp = llm.invoke([SystemMessage(content=sys_msg), HumanMessage(content=user_msg)])
        if isinstance(resp, str):
            answer = resp.strip()
        else:
            answer = (getattr(resp, "content", None) or str(resp)).strip()
        model_name = getattr(llm, "model_name", None) or getattr(llm, "model", None) or type(llm).__name__
        if not answer or answer.strip() == "SEARCH_FAILED":
            return {
                "ok": False,
                "error": search_err or "empty_or_search_failed",
                "answer": answer,
                "urls": urls,
                "hits": len(real_hits),
                "raw_model": model_name,
            }
        return {
            "ok": True,
            "answer": answer,
            "urls": urls,
            "hits": len(real_hits),
            "raw_model": model_name,
            "source": "free_web_llm",
            "engine": engine,
            "search_error": search_err,
        }
    except Exception as e:
        return {"ok": False, "error": str(e), "answer": "", "urls": urls, "hits": len(real_hits)}


def _need_web_fallback(case: dict, result: dict) -> bool:
    """本地无依据/拒答时启用联网回退；拒识金标题永不回退。

    两条**优先返回 False** 的短路判断，方向不能反：
        · expect_refuse —— 本题就该拒答。若允许它联网回退，
          评测就变成了"用网络绕过拒答能力考察"，会把拒识能力测虚高
        · web_fallback=False —— 题目显式声明"本题不许联网"，
          用于隔离考察纯本地检索能力
    只有这两条都不拦，且本地确实没答出东西（no_knowledge / 拒答 / 空答案），
    才认为需要回退。
    """
    if case.get("expect_refuse"):
        return False
    if case.get("web_fallback") is False:
        return False
    answer = (result.get("answer") or "") if result else ""
    no_knowledge = bool(result.get("no_knowledge")) if result else True
    refuse = _is_refuse(answer, no_knowledge)
    if no_knowledge or refuse or not answer.strip():
        return True
    return False


def _kw_hits(answer: str, keywords: List[str]) -> tuple[int, float]:
    """统计关键词命中数与命中率。

    纯子串匹配（不区分大小写），**不做同义词/词形归并**——这是本评测
    最大的口径局限：答案换一种说法说对了同一件事，这里仍算未命中。
    所以 97.4% 这类数字只能在"与题集预期措辞一致"的前提下解读。

    题目没给关键词时返回 (0, 1.0)：命中率给满分而不是 0，
    因为"没有期望关键词"不等于"答错了"。
    """
    if not keywords:
        return 0, 1.0
    text = answer or ""
    hits = sum(1 for k in keywords if k and k.lower() in text.lower())
    return hits, hits / len(keywords)


def _is_refuse(answer: str, no_knowledge: bool) -> bool:
    """判断这条回答是否属于"拒答"。

    两条判据取其一：链路自报 no_knowledge=True，或答案文本里出现
    REFUSE_MARKERS 里的拒答标志词。前者可靠但覆盖面窄（只有部分分支会设），
    后者覆盖广但可能把"部分回答里带了一句无法确定"也误判成整条拒答。
    """
    if no_knowledge:
        return True
    a = answer or ""
    return any(m in a for m in REFUSE_MARKERS)


def _time_score(sec: float) -> float:
    """把延迟映射成 0-10 的速度分（阶梯函数，不是线性）。

    分档而非连续的用意：用户对延迟的感知本来就是**台阶式**的——
    3 秒内都"很快"，10 秒就开始不耐烦。线性映射会把 1s 和 2s 的差别
    也当成质量差异，那是假的。

    当前阈值：<3s→10 / <6s→8 / <12s→6 / <20s→4 / 其余→2。
    注意本地 7B 链路的实测单条 86s，按这个表只能拿 2 分——
    这正是"延迟是已知短板"在评分里的体现。
    """
    if sec < 3:
        return 10.0
    if sec < 6:
        return 8.0
    if sec < 12:
        return 6.0
    if sec < 20:
        return 4.0
    return 2.0


def score_case(case: dict, result: dict, latency_s: float, err: str | None) -> dict:
    """对单道题打分，返回逐维明细 + 总分 + 通过与否。

    ⚠️ 这是全项目评测口径的**定义处**。对外说任何分数前，都要知道这里的
    判据是什么——它们大多是**离线启发式**（关键词命中、长度、标点），
    不是语义判分。引用时务必带上"离线启发式"这个限定词。

    评分结构分三层：

    【第一层】pass/fail（布尔，用于算通过率）
        按题目声明的期望分三种情况：
            expect_refuse   —— 题目本就该拒答，拒了才算过
            allow_refuse    —— 拒答或作答都算过（两种合理行为）
            其余            —— 关键词命中率 ≥0.34 且不是"该答却拒了"；
                               若题目给了关键词却一个没中，直接判不过

    【第二层】8 个维度各打 0-10 分
        accuracy        关键词命中率×10；宣告该拒答且真拒答给满 10；
                        该拒答却没拒只给 2（这是最严重的失败）
        completeness    长度分×0.45 + 准确率×0.55（长≠全，但短一定不全）
        relevance       问题词在答案中的复现率，命中给一点基础分
        citation_quality 有引用或引用标记给 9，无引用但非空给 3
        anti_hall       **反幻觉分**（越高越好）。由两部分组成：答案里的
                        不确定词（可能/也许/大概/不确定）各记 2 分罚分，
                        加上系统自报的 hallucination_score×10。
                        注意是 10 减去这个罚分——原始 hallucination_score
                        越低越好，这里翻转成正向指标，方向别弄反
        time            由 _time_score 按延迟分档
        format          有换行/句号/冒号/【】就算有结构，给 8
        fluency         按长度分档（>60 给 8.5 / >20 给 6 / 其余 3）

    【第三层】加权总分
        权重见下方 weights，accuracy 占 0.28 是绝对主导。
        权重是**人工设定**的，没有从数据拟合，改权重等于改口径——
        改了必须同步更新对外结论。

    Args:
        case:      题集里的一道题（含 expected_keywords / expect_refuse 等）
        result:    src.graph.query 的返回 dict；为 None 时按"失败"处理
        latency_s: 该题实测耗时（秒）
        err:       执行期异常信息，正常为 None

    Returns:
        逐题明细 dict，字段同时用于聚合与人工逐题审阅（保留完整 answer）。
    """
    answer = (result.get("answer") or "") if result else ""
    keywords = case.get("expected_keywords") or []
    allow_refuse = bool(case.get("allow_refuse"))
    expect_refuse = bool(case.get("expect_refuse"))
    no_knowledge = bool(result.get("no_knowledge")) if result else True
    refuse = _is_refuse(answer, no_knowledge)
    hits, kw_rate = _kw_hits(answer, keywords)

    # pass/fail
    if expect_refuse:
        ok = refuse
    elif allow_refuse and refuse:
        ok = True
    else:
        ok = (kw_rate >= 0.34) and not (refuse and not allow_refuse)
        if keywords and hits == 0 and not allow_refuse:
            ok = False

    # 8 维 0-10
    accuracy = 10.0 if expect_refuse and refuse else round(min(10.0, kw_rate * 10), 2)
    if expect_refuse and not refuse:
        accuracy = 2.0

    length_score = min(10.0, len(answer) / 80.0)
    completeness = round(length_score * 0.45 + accuracy * 0.55, 2)

    q_tokens = [t for t in case["question"].replace("？", " ").replace("?", " ").split() if len(t) > 1]
    rel_hits = sum(1 for t in q_tokens if t in answer)
    relevance = round(min(10.0, (rel_hits / max(len(q_tokens), 1)) * 10 + (3 if kw_rate > 0 else 0)), 2)

    citations = result.get("citations") or []
    has_cite_mark = any(m in answer for m in ("[1]", "[2]", "[来源", "来源", "参考"))
    # 引用质量只看"有没有引用痕迹"，不看引用内容对不对：
    # citations 非空，或答案文本里出现 [1]/【来源】/参考 之类的标记 → 9 分；
    # 有答案但无任何引用 → 3 分（不是 0，因为至少答了东西）；空答案 → 0。
    # 这是一个**存在性**判据，不是正确性判据——别把它读成"引用准确率"。
    citation_quality = 9.0 if (citations or has_cite_mark) else (3.0 if answer else 0.0)

    hall_sys = result.get("hallucination_score")
    try:
        hall_sys_f = float(hall_sys) if hall_sys is not None else None
    except Exception:
        hall_sys_f = None
    uncertainty = sum(1 for w in ("可能", "也许", "大概", "不确定") if w in answer)
    hall_heuristic = min(10.0, uncertainty * 2.0 + (0 if hall_sys_f is None else hall_sys_f * 10))
    # 越低越好；转换为“反幻觉分”
    anti_hall = round(max(0.0, 10.0 - hall_heuristic), 2)

    format_score = 8.0 if any(x in answer for x in ("\n", "。", "：", "【")) else (5.0 if answer else 0.0)
    fluency = 8.5 if len(answer) > 60 else (6.0 if len(answer) > 20 else 3.0)
    time_s = _time_score(latency_s)

    # 加权权重（总和 1.0）。accuracy 独占 0.28，是绝对主导项——
    # 其余七维加起来 0.72，任何单维都不足以左右总分。
    # 这些数字是**人工设定**的：改它们等于改口径，改完必须同步更新对外结论，
    # 否则会出现"报告变了但引用的话术没变"的不一致。
    weights = {
        "accuracy": 0.28,
        "completeness": 0.16,
        "relevance": 0.12,
        "citation_quality": 0.10,
        "time": 0.10,
        "anti_hall": 0.12,
        "format": 0.06,
        "fluency": 0.06,
    }
    total = (
        accuracy * weights["accuracy"]
        + completeness * weights["completeness"]
        + relevance * weights["relevance"]
        + citation_quality * weights["citation_quality"]
        + time_s * weights["time"]
        + anti_hall * weights["anti_hall"]
        + format_score * weights["format"]
        + fluency * weights["fluency"]
    )

    graded = result.get("graded_docs") or result.get("retrieved_docs") or []
    return {
        "id": case["id"],
        "question": case["question"],
        "category": case.get("category"),
        "difficulty": case.get("difficulty"),
        "collection": case.get("collection"),
        "ok": bool(ok),
        "expect_refuse": expect_refuse,
        "is_refuse": refuse,
        "keyword_hits": hits,
        "keyword_rate": round(kw_rate, 4),
        "accuracy": accuracy,
        "completeness": completeness,
        "relevance": relevance,
        "citation_quality": citation_quality,
        "time_score": time_s,
        "anti_hallucination": anti_hall,
        "format_score": format_score,
        "fluency": fluency,
        "total_score": round(total, 2),
        "latency_s": round(latency_s, 3),
        "answer_len": len(answer),
        "no_knowledge": no_knowledge,
        "fact_check_passed": bool(result.get("fact_check_passed")) if result else False,
        "hallucination_score": hall_sys_f,
        "citation_count": len(citations) if isinstance(citations, list) else 0,
        "retrieved_docs": len(graded) if isinstance(graded, list) else 0,
        "relevant_count": result.get("relevant_count"),
        "retrieval_decision": result.get("retrieval_decision"),
        "used_mock_web": bool(result.get("used_mock_web")) if result else False,
        "used_web_fallback": bool(
            result.get("used_web_fallback") or result.get("used_cpa_web")
        )
        if result
        else False,
        "used_cpa_web": bool(result.get("used_cpa_web")) if result else False,
        "answer_source": result.get("answer_source") or ("local_kb" if result else "none"),
        "regenerate_count": result.get("regenerate_count") or 0,
        "routed_collection": result.get("routed_collection") or result.get("collection_name"),
        "answer_preview": answer[:220],
        "answer": answer,  # 完整回答，便于逐题审阅
        "error": err,
        "discipline": case.get("discipline"),
        "subdiscipline": case.get("subdiscipline"),
    }


def percentile(xs: List[float], p: float) -> float:
    """线性插值分位数（与 numpy.percentile 默认口径一致）。

    为什么不用 statistics.quantiles：它要求至少两个数据点且分档固定，
    而这里要算 p50/p90 任意分位，且题数可能很少（如 20 题）。
    空列表返回 0.0 而不是抛错——报告生成不该因为某分组没数据就整个失败。
    """
    if not xs:
        return 0.0
    ys = sorted(xs)
    k = (len(ys) - 1) * p
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return ys[int(k)]
    return ys[f] * (c - k) + ys[c] * (k - f)


def aggregate(rows: List[dict]) -> dict:
    """把逐题明细汇总成报告用的指标字典（约 40 项）。

    汇总是**多口径并列**的，不是只给一个总分：既有 pass 通过率、也有综合分，
    既有 mean 也有 median，延迟同时给 mean/p50/p90/max 和各阈值内占比。
    这样做的原因是单一口径容易被误读——只报 mean 会被少数极慢样本拉偏，
    只报通过率则看不出答案质量。

    注意 n = len(rows) or 1 的兜底：空输入时用 1 当分母避免 ZeroDivisionError，
    但那样所有比率都会是 0——调用方应自己判断"空报告"是不是有效结果。
    """
    n = len(rows) or 1
    oks = [r for r in rows if r["ok"]]
    lats = [r["latency_s"] for r in rows]
    totals = [r["total_score"] for r in rows]
    by_cat: Dict[str, List[dict]] = defaultdict(list)
    by_diff: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r.get("category") or "na"].append(r)
        by_diff[r.get("difficulty") or "na"].append(r)

    def avg(key: str) -> float:
        """取某一维度在所有题上的均值；空列表返回 0.0。"""
        return round(sum(r[key] for r in rows) / n, 3)

    dims = {
        "准确率_pass": round(len(oks) / n, 4),
        "综合分_mean": round(statistics.mean(totals), 3) if totals else 0,
        "综合分_median": round(statistics.median(totals), 3) if totals else 0,
        "关键词命中率_mean": avg("keyword_rate"),
        "准确性_mean": avg("accuracy"),
        "完整性_mean": avg("completeness"),
        "相关性_mean": avg("relevance"),
        "引用质量_mean": avg("citation_quality"),
        "速度分_mean": avg("time_score"),
        "反幻觉_mean": avg("anti_hallucination"),
        "格式_mean": avg("format_score"),
        "流畅度_mean": avg("fluency"),
        "事实校验通过率": round(sum(1 for r in rows if r["fact_check_passed"]) / n, 4),
        "no_knowledge率": round(sum(1 for r in rows if r["no_knowledge"]) / n, 4),
        "拒识题正确率": _refuse_acc(rows),
        "mock_web率": round(sum(1 for r in rows if r["used_mock_web"]) / n, 4),
        "联网回退率": round(
            sum(1 for r in rows if r.get("used_web_fallback") or r.get("used_cpa_web")) / n, 4
        ),
        "cpa_web回退率": round(sum(1 for r in rows if r.get("used_cpa_web")) / n, 4),
        "错误率": round(sum(1 for r in rows if r.get("error")) / n, 4),
        "空答率": round(sum(1 for r in rows if r["answer_len"] == 0) / n, 4),
        "有引用率": round(sum(1 for r in rows if r["citation_count"] > 0 or r["citation_quality"] >= 8) / n, 4),
        "延迟_mean_s": round(statistics.mean(lats), 3) if lats else 0,
        "延迟_p50_s": round(percentile(lats, 0.5), 3),
        "延迟_p90_s": round(percentile(lats, 0.9), 3),
        "延迟_max_s": round(max(lats), 3) if lats else 0,
        "3秒内占比": round(sum(1 for x in lats if x <= 3) / n, 4),
        "10秒内占比": round(sum(1 for x in lats if x <= 10) / n, 4),
        "20秒内占比": round(sum(1 for x in lats if x <= 20) / n, 4),
        "平均答案长度": round(sum(r["answer_len"] for r in rows) / n, 1),
        "平均检索文档数": round(sum(r["retrieved_docs"] for r in rows) / n, 2),
        "平均相关文档数": round(
            sum((r.get("relevant_count") or 0) for r in rows) / n, 2
        ),
        "系统幻觉分_mean": round(
            statistics.mean([r["hallucination_score"] for r in rows if r["hallucination_score"] is not None])
            if any(r["hallucination_score"] is not None for r in rows)
            else 0.0,
            4,
        ),
        "按类别pass": {
            k: round(sum(1 for r in v if r["ok"]) / len(v), 4) for k, v in sorted(by_cat.items())
        },
        "按类别综合分": {
            k: round(statistics.mean([r["total_score"] for r in v]), 3) for k, v in sorted(by_cat.items())
        },
        "按难度pass": {
            k: round(sum(1 for r in v if r["ok"]) / len(v), 4) for k, v in sorted(by_diff.items())
        },
        "按难度综合分": {
            k: round(statistics.mean([r["total_score"] for r in v]), 3) for k, v in sorted(by_diff.items())
        },
        "按知识库pass": _by_field(rows, "collection"),
    }
    # 等级
    pass_rate = dims["准确率_pass"]
    overall = dims["综合分_mean"]
    if pass_rate >= 0.85 and overall >= 7.5:
        grade = "A"
    elif pass_rate >= 0.7 and overall >= 6.5:
        grade = "B"
    elif pass_rate >= 0.55 and overall >= 5.5:
        grade = "C"
    else:
        grade = "D"
    dims["等级"] = grade
    dims["说明"] = (
        "关键词+规则启发式评分，含系统 hallucination/fact_check 字段；"
        "非人工金标，也非官方 RAGAS 全量；勿当作通用 95% SLA 引用。"
    )
    return dims


def _refuse_acc(rows: List[dict]) -> float:
    """只针对「本应拒答」的题算正确率。

    单列这个指标是因为拒答能力**会被总体通过率掩盖**：若题集里只有少数几道
    该拒答的题，答错它们对总通过率影响很小，但那恰恰是最危险的错误
    （对不该答的问题强行作答 = 幻觉高危）。
    没有拒答题时返回 0.0——调用方需自行分辨"0 分"与"没有这类题"。
    """
    ref = [r for r in rows if r.get("expect_refuse")]
    if not ref:
        return 0.0
    return round(sum(1 for r in ref if r["ok"]) / len(ref), 4)


def _by_field(rows: List[dict], field: str) -> dict:
    """按某个字段分组，算每组各自的通过率（用于分类/难度/学科切片）。

    字段缺失的归到 "na" 组而不是丢弃——丢弃会让人以为"没有这个分组"，
    而实际是"有题但没标这个字段"，后者是需要修的数据问题。
    """
    g: Dict[str, List[dict]] = defaultdict(list)
    for r in rows:
        g[str(r.get(field) or "na")].append(r)
    return {k: round(sum(1 for r in v if r["ok"]) / len(v), 4) for k, v in sorted(g.items())}


def to_md(report: dict) -> str:
    """把聚合结果渲染成 Markdown 报告。

    报告要能**归档、能对比**，所以两个刻意的选择：
        1. 手写模板，不引模板引擎——依赖越少，几年后还跑得起来
        2. 数值保留固定小数位，避免不同批次的报告格式漂移导致难以 diff

    本函数只做展示，不做任何计算：所有指标在 aggregate() 阶段已算完。
    """
    m = report["metrics"]
    lines = [
        f"# DeepRAG 多维度实测报告",
        "",
        f"- 时间：{report['generated_at']}",
        f"- 样本数：{report['total']}",
        f"- 等级：**{m['等级']}**",
        f"- 准确率(pass)：**{m['准确率_pass']:.1%}**（{report['hit']}/{report['total']}）",
        f"- 综合分 mean/median：{m['综合分_mean']} / {m['综合分_median']}（满分 10）",
        f"- 说明：{m['说明']}",
        "",
        "## 核心指标",
        "",
        "| 指标 | 值 |",
        "|---|---:|",
    ]
    core_keys = [
        "准确率_pass",
        "综合分_mean",
        "关键词命中率_mean",
        "准确性_mean",
        "完整性_mean",
        "相关性_mean",
        "引用质量_mean",
        "速度分_mean",
        "反幻觉_mean",
        "事实校验通过率",
        "no_knowledge率",
        "拒识题正确率",
        "有引用率",
        "错误率",
        "空答率",
        "延迟_mean_s",
        "延迟_p50_s",
        "延迟_p90_s",
        "延迟_max_s",
        "3秒内占比",
        "10秒内占比",
        "20秒内占比",
        "系统幻觉分_mean",
        "平均检索文档数",
        "平均相关文档数",
        "平均答案长度",
        "mock_web率",
        "cpa_web回退率",
    ]
    for k in core_keys:
        v = m[k]
        if isinstance(v, float) and k.endswith(("率", "占比", "pass")):
            lines.append(f"| {k} | {v:.1%} |")
        else:
            lines.append(f"| {k} | {v} |")

    lines += ["", "## 分类 pass / 综合分", "", "| 类别 | pass | 综合分 |", "|---|---:|---:|"]
    for k, v in m["按类别pass"].items():
        lines.append(f"| {k} | {v:.1%} | {m['按类别综合分'].get(k, 0)} |")

    lines += ["", "## 难度", "", "| 难度 | pass | 综合分 |", "|---|---:|---:|"]
    for k, v in m["按难度pass"].items():
        lines.append(f"| {k} | {v:.1%} | {m['按难度综合分'].get(k, 0)} |")

    lines += ["", "## 知识库", "", "| collection | pass |", "|---|---:|"]
    for k, v in m["按知识库pass"].items():
        lines.append(f"| {k} | {v:.1%} |")

    lines += [
        "",
        "## 分题明细",
        "",
        "| id | ok | total | acc | lat_s | nk | fc | q |",
        "|---|---|---:|---:|---:|---|---|---|",
    ]
    for r in report["cases"]:
        lines.append(
            f"| {r['id']} | {r['ok']} | {r['total_score']} | {r['accuracy']} | "
            f"{r['latency_s']} | {r['no_knowledge']} | {r['fact_check_passed']} | {r['question'][:28]} |"
        )
    lines += ["", "## 失败样例（最多 12）", ""]
    fails = [r for r in report["cases"] if not r["ok"]][:12]
    if not fails:
        lines.append("- 无失败")
    for r in fails:
        lines.append(
            f"- **{r['id']}** `{r['question']}` total={r['total_score']} "
            f"kw={r['keyword_rate']} refuse={r['is_refuse']} preview={r['answer_preview'][:120]!r}"
        )

    # 完整 AI 回答逐题（用户审阅）
    lines += ["", "## 逐题完整回答", ""]
    for i, r in enumerate(report["cases"], 1):
        flag = "✅" if r["ok"] else "❌"
        ans = (r.get("answer") or r.get("answer_preview") or "").strip() or "（无正文）"
        lines += [
            f"### {i}. {flag} `{r['id']}` {r['question']}",
            "",
            f"- 类别/难度：{r.get('category')}/{r.get('difficulty')} · 库：{r.get('collection')}",
            f"- 综合分 **{r['total_score']}** · 准确 {r['accuracy']} · 关键词 {r['keyword_rate']} · 延迟 {r['latency_s']}s",
            f"- 拒识={r['is_refuse']} expect_refuse={r['expect_refuse']} · nk={r['no_knowledge']} · 事实校验={r['fact_check_passed']} · 幻觉分={r.get('hallucination_score')}",
            "",
            "```",
            ans,
            "```",
            "",
        ]
    return "\n".join(lines)


def main() -> int:
    """命令行入口：跑题集 → 逐题打分 → 聚合 → 落盘 JSON + Markdown 报告。

    三个关键参数：
        --cases    题集 JSON 路径（默认 evaluation/multidim_cases.json）
        --limit    只跑前 N 题，0 表示全部。调试用——全量跑一次很慢，
                   改完代码先用 --limit 3 验证通路，再跑全量
        --timeout  单题超时秒数（默认 90）

    报告文件名带时间戳（multidim_YYYYmmdd_HHMMSS.json），**不覆盖历史报告**：
    评测结果需要能对比不同版本的差异，覆盖掉就失去了回溯能力。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cases",
        default=str(ROOT / "evaluation" / "multidim_cases.json"),
    )
    ap.add_argument(
        "--out",
        default=str(
            ROOT
            / "evaluation"
            / "reports"
            / f"multidim_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        ),
    )
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 题，0=全部")
    ap.add_argument("--timeout", type=int, default=90, help="单题超时秒数")
    ap.add_argument(
        "--sleep",
        type=float,
        default=0.8,
        help="题间休眠，降低 API 限流",
    )
    ap.add_argument(
        "--web-fallback",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="本地库无依据时：免费网页检索(DuckDuckGo)+项目 get_llm 补答（默认开；拒识题永不回退）",
    )
    ap.add_argument(
        "--web-timeout",
        type=int,
        default=120,
        help="联网补答单题超时秒数（外层线程控制）",
    )
    args = ap.parse_args()

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))
    if args.limit and args.limit > 0:
        cases = cases[: args.limit]

    from src.graph import query

    rows = []
    print(
        f"=== DeepRAG multidim eval n={len(cases)} timeout={args.timeout}s "
        f"web_fallback={args.web_fallback} (free DDG+LLM) ===",
        flush=True,
    )
    for i, case in enumerate(cases, 1):
        q = case["question"]
        col = case.get("collection") or "proj_work"
        t0 = time.time()
        err = None
        result: Dict[str, Any] = {}
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(query, q, collection_name=col)
                result = fut.result(timeout=args.timeout) or {}
        except FuturesTimeout:
            err = f"timeout>{args.timeout}s"
            result = {"answer": "", "errors": [err], "no_knowledge": True}
        except Exception as e:
            err = str(e)
            result = {"answer": "", "errors": [err], "no_knowledge": True}

        # 本地无依据 → 免费联网 + LLM（拒识题不回退）
        if args.web_fallback and _need_web_fallback(case, result):
            with ThreadPoolExecutor(max_workers=1) as ex:
                fut = ex.submit(free_web_answer, q, args.web_timeout)
                try:
                    fb = fut.result(timeout=args.web_timeout + 15) or {}
                except Exception as e:
                    fb = {"ok": False, "error": f"web_timeout_or_err:{e}", "answer": ""}
            if fb.get("ok") and fb.get("answer"):
                local_ans = (result.get("answer") or "").strip()
                model = fb.get("raw_model") or "llm"
                engine = fb.get("engine") or "duckduckgo"
                # ⚠️ 2026-09-21 改（信息溯源铁律）：
                # 原写法是「【来源：免费联网(duckduckgo)+LLM(gpt-oss-120b)；本地知识库未命中或不足】」。
                # 它**长得像引用**，实际只是"这条答案怎么来的"——即**生成方式说明**，
                # 不是可核验的出处（DuckDuckGo 是检索通道，gpt-oss-120b 是生成模型，
                # 二者都不能证明答案里的任何事实）。
                # 该标记在公开报告里累计出现 177 次，被项目《信息溯源铁律》点名：
                # "不是真实外部来源，不能用于报告溯源"。
                # 现改为显式声明"此标记不是引用出处"，并把可追溯出处明确指向
                # 下方【网页链接】——那里的 URL 才是唯一可核验的来源。
                prefix = (
                    f"【⚠️ 生成方式：{engine} 联网检索 + LLM({model}) 生成，未经人工核验；"
                    f"**此标记不是引用出处**。可追溯来源见下方【网页链接】】\n"
                )
                merged = prefix + fb["answer"]
                if local_ans and not _is_refuse(local_ans, bool(result.get("no_knowledge"))):
                    merged = (
                        prefix
                        + fb["answer"]
                        + "\n\n---\n【本地库原文摘要】\n"
                        + local_ans[:500]
                    )
                urls = fb.get("urls") or []
                if urls:
                    merged += "\n\n【网页链接】\n" + "\n".join(f"- {u}" for u in urls[:5])
                result = {
                    **result,
                    "answer": merged,
                    "no_knowledge": False,
                    "used_web_fallback": True,
                    "used_cpa_web": False,
                    "answer_source": "free_web_llm",
                    "web_model": model,
                    "web_engine": engine,
                    "web_hits": fb.get("hits"),
                }
                print(
                    f"  -> free web+LLM OK model={model} hits={fb.get('hits')}",
                    flush=True,
                )
            else:
                result = {
                    **result,
                    "used_web_fallback": False,
                    "used_cpa_web": False,
                    "answer_source": "local_kb_or_empty",
                    "web_fallback_error": fb.get("error"),
                }
                print(f"  -> free web+LLM FAIL: {fb.get('error')}", flush=True)
        else:
            result.setdefault("answer_source", "local_kb")
            result.setdefault("used_web_fallback", False)
            result.setdefault("used_cpa_web", False)

        lat = time.time() - t0
        row = score_case(case, result, lat, err)
        rows.append(row)
        flag = "OK" if row["ok"] else "FAIL"
        src = "web" if row.get("used_web_fallback") else "kb"
        print(
            f"[{i}/{len(cases)}] {flag} {row['id']} total={row['total_score']} "
            f"acc={row['accuracy']} {lat:.1f}s nk={row['no_knowledge']} src={src} | {q[:36]}",
            flush=True,
        )
        # 增量落盘，避免中途挂掉全丢
        try:
            partial = {
                "partial": True,
                "done": i,
                "total": len(cases),
                "hit": sum(1 for r in rows if r["ok"]),
                "cases": rows,
            }
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(str(args.out) + ".partial.json").write_text(
                json.dumps(partial, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        except Exception:
            pass
        if args.sleep > 0:
            time.sleep(args.sleep)

    hit = sum(1 for r in rows if r["ok"])
    metrics = aggregate(rows)
    report = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "total": len(rows),
        "hit": hit,
        "accuracy_pass": round(hit / len(rows), 4) if rows else 0,
        "metrics": metrics,
        "cases": rows,
        "config_hint": {
            "QDRANT_MODE": os.getenv("QDRANT_MODE"),
            "web_fallback": bool(args.web_fallback),
            "web_fallback_mode": "free_duckduckgo_plus_project_llm",
            "note": "以运行时 src.config / .env 为准；本地无依据时免费联网+LLM",
        },
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md = out.with_suffix(".md")
    md.write_text(to_md(report), encoding="utf-8")

    print("\n======== SUMMARY ========", flush=True)
    print(f"pass={hit}/{len(rows)} ({report['accuracy_pass']:.1%}) grade={metrics['等级']}", flush=True)
    print(f"total_score_mean={metrics['综合分_mean']} p50_lat={metrics['延迟_p50_s']}s", flush=True)
    print(f"JSON: {out}", flush=True)
    print(f"MD:   {md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
