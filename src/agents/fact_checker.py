"""Self-RAG事实校验Agent — 检测生成内容中的幻觉（v2.9: Prompt模板化, v2.9.1: Constrained Decoding）"""

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm, get_temperature
from src.state import GradedDocument

# v2.9: 从PromptManager加载，失败时降级到硬编码
_FALLBACK_SYSTEM_PROMPT = """你是一个事实核查专家。对比生成的回答与源文档，检测是否存在幻觉（hallucination）。

逐句检查回答中的事实性断言是否在源文档中有支撑。

输出JSON：
{
  "hallucination_score": 0.15,
  "passed": true,
  "unsupported_claims": ["无法在源文档中找到支撑的断言1"],
  "reasoning": "整体评估说明"
}

hallucination_score评分标准：
- 0.0: 完全忠实于源文档，无任何幻觉
- 0.1-0.3: 轻微推断但合理
- 0.3-0.6: 有部分未被支持的断言
- 0.6-1.0: 严重幻觉，大量内容编造

passed标准：hallucination_score < 0.3
"""


def _get_system_prompt() -> str:
    """获取SYSTEM_PROMPT（v2.9: 优先从PromptManager加载）"""
    try:
        from src.tools.modules.prompt_manager import get_pipeline_prompt

        return get_pipeline_prompt("fact_check_system")
    except Exception:
        return _FALLBACK_SYSTEM_PROMPT


SYSTEM_PROMPT = _get_system_prompt()

# === 判定阈值与降级默认值（集中管理，避免散落魔法数字）===

# 幻觉分低于该值判定 passed（与 _FALLBACK_SYSTEM_PROMPT 里告知 LLM 的标准保持一致）
PASS_THRESHOLD = 0.3
# 校验不可用（LLM 异常 / 解析失败）时的保守幻觉分：不冤枉答案，但配合 confidence=0.0 标注"没检查成"
UNAVAILABLE_SCORE = 0.2
# hallucination_score 缺失时的兜底值（路由层依赖该字段，必须恒存在）
DEFAULT_SCORE = 0.2
# 正常完成校验时的置信度；校验不可用时为 0.0
CONFIDENCE_OK = 1.0
CONFIDENCE_UNAVAILABLE = 0.0
# 校验不可用的机器可读原因码，供下游区分「真的通过」与「没检查成」
REASON_UNAVAILABLE = "check_unavailable"

# --- 离线（无 LLM）词覆盖率近似的参数 ---
# 单句词覆盖率低于该值即计入 unsupported。
# 局限性：jieba 词级交集**不区分语序、否定与数值**，
#   例如「FastAPI 不支持异步」与源文「FastAPI 支持异步」词集几乎相同，覆盖率会很高但语义相反；
#   同理，源文的高频虚词也会抬高覆盖率。因此该近似**偏宽松**（倾向判 passed），
#   只适合当 LLM 不可用时的粗筛，不能作为幻觉判定的唯一依据。
OFFLINE_SENTENCE_COVERAGE_MIN = 0.2
# 参与统计的最短句长（字符），过短的句子词集太小导致覆盖率抖动
OFFLINE_MIN_SENTENCE_CHARS = 10
# 最多回报几条 unsupported 断言
OFFLINE_MAX_UNSUPPORTED = 5
# 离线模式的置信度上限：只是词面近似，不等同真校验
OFFLINE_CONFIDENCE = 0.4


def _normalize_result(data: dict, *, confidence: float, reason: str = "") -> dict:
    """统一出口：保证 hallucination_score / passed / confidence 等字段一定存在且类型正确。"""
    try:
        score = float(data.get("hallucination_score", DEFAULT_SCORE))
    except (TypeError, ValueError):
        score = DEFAULT_SCORE
    score = min(max(score, 0.0), 1.0)

    claims = data.get("unsupported_claims") or []
    if not isinstance(claims, list):
        claims = [str(claims)]

    return {
        "hallucination_score": score,
        "passed": score < PASS_THRESHOLD,
        "unsupported_claims": claims,
        "reasoning": str(data.get("reasoning", "") or ""),
        "confidence": float(confidence),
        "reason": reason,
    }


def check_facts(answer: str, source_docs: list[GradedDocument]) -> dict:
    """LLM事实校验

    当 LLM 不可用或解析失败时仍返回 ``passed=True``（避免误伤正常流程），
    但附带 ``confidence=0.0`` 与 ``reason="check_unavailable"``，
    让下游能区分「真的通过校验」和「未完成校验」。
    """
    if not answer or not source_docs:
        return _normalize_result(
            {
                "hallucination_score": 0.0,
                "unsupported_claims": [],
                "reasoning": "无内容需要校验",
            },
            confidence=CONFIDENCE_OK,
        )

    llm = get_llm(temperature=get_temperature("fact_check"))
    if llm is None:
        # 降级到离线模式
        return check_facts_offline(answer, source_docs)

    docs_text = "\n---\n".join(
        f"[{doc['source']}] {doc['content'][:600]}" for doc in source_docs[:5]
    )

    prompt = f"""## 生成的回答
{answer}

## 源文档
{docs_text}

请逐句检查回答中的事实性断言是否在源文档中有支撑。"""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    confidence = CONFIDENCE_OK
    reason = ""

    try:
        # v2.9.1: 使用Constrained Decoding替代手动JSON解析
        from src.llm.constrained_decoder import (
            HALLUCINATION_SCHEMA,
            get_structured_llm,
            safe_parse_json,
        )

        structured_llm = get_structured_llm(llm, HALLUCINATION_SCHEMA)
        data = structured_llm.invoke(messages)
        # 如果返回的是dict直接使用，否则尝试解析
        if isinstance(data, dict):
            pass  # 结构化输出成功
        elif isinstance(data, str):
            parsed = safe_parse_json(data)
            if parsed:
                data = parsed
            else:
                # 拿到了文本但解析不出结构 → 校验结果不可信
                data = {
                    "hallucination_score": UNAVAILABLE_SCORE,
                    "unsupported_claims": [],
                    "reasoning": "结构化输出降级，JSON 解析失败",
                }
                confidence, reason = CONFIDENCE_UNAVAILABLE, REASON_UNAVAILABLE
        else:
            # LangChain with_structured_output 返回的是Pydantic对象
            data = data.dict() if hasattr(data, "dict") else dict(data)
    except Exception as e:
        # 降级到手动JSON解析（v2.9.1: 保留fallback）
        try:
            response = llm.invoke(messages)
            content = response.content
            from src.llm.constrained_decoder import safe_parse_json

            parsed = safe_parse_json(content)
            if parsed:
                data = parsed
            else:
                data = {
                    "hallucination_score": UNAVAILABLE_SCORE,
                    "unsupported_claims": [],
                    "reasoning": "校验响应无法解析为 JSON，未实际完成校验",
                }
                confidence, reason = CONFIDENCE_UNAVAILABLE, REASON_UNAVAILABLE
        except Exception as e2:
            # 不改成 passed=False（避免误伤正常流程），但用 confidence=0.0 + reason 标注未实际校验
            data = {
                "hallucination_score": UNAVAILABLE_SCORE,
                "unsupported_claims": [],
                "reasoning": f"校验不可用（{type(e).__name__}/{type(e2).__name__}），默认放行但置信度为 0",
            }
            confidence, reason = CONFIDENCE_UNAVAILABLE, REASON_UNAVAILABLE

    return _normalize_result(data, confidence=confidence, reason=reason)


def check_facts_offline(answer: str, source_docs: list[GradedDocument]) -> dict:
    """离线版事实校验（词覆盖率近似）

    算法：逐句做 jieba 分词，与全部源文档词集求交集，交集占比即"覆盖率"；
    平均覆盖率越低，幻觉分越高（``score = 1 - avg_coverage``）。

    局限性见 ``OFFLINE_SENTENCE_COVERAGE_MIN`` 处注释：**词级近似不识别否定与语序**，
    结论偏宽松。因此本函数返回 ``confidence = OFFLINE_CONFIDENCE``（< 1.0），
    下游若需要严格判定应等待 LLM 校验可用后重跑。
    """
    if not answer or not source_docs:
        return _normalize_result(
            {
                "hallucination_score": 0.0,
                "unsupported_claims": [],
                "reasoning": "无内容",
            },
            confidence=CONFIDENCE_OK,
        )

    try:
        import jieba
    except Exception as e:
        # 连分词都不可用 → 明确标注未完成校验
        return _normalize_result(
            {
                "hallucination_score": UNAVAILABLE_SCORE,
                "unsupported_claims": [],
                "reasoning": f"离线校验依赖缺失（{type(e).__name__}），未实际校验",
            },
            confidence=CONFIDENCE_UNAVAILABLE,
            reason=REASON_UNAVAILABLE,
        )

    # 提取答案中的关键句（按句号/换行分割，剥离格式标签与引用编号以免污染词覆盖率）
    import re

    from src.agents.citation_extractor import to_simp as _to_simp

    def _tokenize(text: str) -> set[str]:
        return {
            t.strip().lower()
            for t in jieba.cut(text)
            if t.strip() and re.search(r"[\u4e00-\u9fffA-Za-z0-9]", t)
        }

    cleaned_answer = re.sub(r"【[^】]{1,12}】", " ", answer)
    cleaned_answer = re.sub(r"\[\d+(?:\s*[,，]\s*\d+)*\]", " ", cleaned_answer)
    sentences = re.split(r"[。\n.！？]", cleaned_answer)
    sentences = [
        s.strip() for s in sentences if len(s.strip()) > OFFLINE_MIN_SENTENCE_CHARS
    ]

    # 合并所有源文档文本（统一转简体，解决百科繁体语料与简体回答交集失真）
    all_source_text = " ".join(
        str(doc.get("content", doc.get("text", "")) or "")
        for doc in source_docs
        if isinstance(doc, dict)
    )
    source_simp = _to_simp(all_source_text)
    source_tokens = _tokenize(source_simp)
    # 提取源文档中的数字实体（含小数与百分比），拦截数字篡改
    _num_re = re.compile(r"\b\d+(?:\.\d+)?%?\b")
    _neg_re = re.compile(
        r"(?:不是|并非|不能|不得|禁止|不会|没有|无须|无需|严禁|不再|未)"
    )
    source_nums = set(_num_re.findall(source_simp))

    # 逐句检查覆盖率 + 数字实体 + 否定极性反差
    unsupported = []
    numeric_mismatches = 0
    negation_conflicts = 0
    total_coverage = 0.0
    for sent in sentences:
        sent_simp = _to_simp(sent)
        sent_tokens = _tokenize(sent_simp)
        overlap = sent_tokens & source_tokens
        coverage = len(overlap) / max(len(sent_tokens), 1)
        flagged = False
        # 1) 数字实体未在源文档出现（排除单字符编号如 1/2/3）
        bad_nums = [
            n
            for n in _num_re.findall(sent_simp)
            if len(n) >= 2 and n not in source_nums
        ]
        if bad_nums:
            numeric_mismatches += 1
            coverage = min(coverage, 0.35)
            flagged = True
        # 2) 否定极性检测：句内含否定词但源文实词重合高却无否定词
        if _neg_re.search(sent_simp) and len(sent_tokens) >= 3:
            content_toks = [
                t for t in sent_tokens if len(t) >= 2 and not _neg_re.fullmatch(t)
            ]
            if content_toks:
                hit_ratio = sum(1 for t in content_toks if t in source_tokens) / len(
                    content_toks
                )
                if hit_ratio >= 0.6 and not _neg_re.search(source_simp):
                    negation_conflicts += 1
                    coverage = min(coverage, 0.4)
                    flagged = True
        total_coverage += coverage
        if coverage < OFFLINE_SENTENCE_COVERAGE_MIN or flagged:
            unsupported.append(sent[:50])

    avg_coverage = total_coverage / max(len(sentences), 1)
    # 覆盖率越低，幻觉分越高
    hallucination_score = round(max(0.0, 1.0 - avg_coverage), 3)

    extra_notes = []
    if numeric_mismatches:
        extra_notes.append(f"数字不符 {numeric_mismatches} 句")
    if negation_conflicts:
        extra_notes.append(f"否定极性差异 {negation_conflicts} 句")
    extra_str = ("，" + "、".join(extra_notes)) if extra_notes else ""

    return _normalize_result(
        {
            "hallucination_score": hallucination_score,
            "unsupported_claims": unsupported[:OFFLINE_MAX_UNSUPPORTED],
            "reasoning": (
                f"[离线词覆盖率+实体/极性] 平均覆盖率: {avg_coverage:.2%}, "
                f"{len(unsupported)}/{len(sentences)} 句低于 {OFFLINE_SENTENCE_COVERAGE_MIN:.0%}{extra_str}"
            ),
        },
        confidence=OFFLINE_CONFIDENCE,
        reason="offline_approximation",
    )
