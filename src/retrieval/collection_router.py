"""查询域 → 知识库路由，避免「论文库答 INTJ」类错库问题

策略：
1. 规则关键词匹配（零 LLM、毫秒级）
2. 返回推荐 collection 列表（按优先级）
3. 可选：检测用户所选库是否与问题域冲突
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

# 域 → 关键词（小写匹配前会 lower；中文保持原样）
DOMAIN_KEYWORDS = {
    "psychology": [
        "mbti",
        "intj",
        "intp",
        "entj",
        "entp",
        "infj",
        "infp",
        "enfj",
        "enfp",
        "istj",
        "isfj",
        "estj",
        "esfj",
        "istp",
        "isfp",
        "estp",
        "esfp",
        "九型",
        "人格",
        "认知功能",
        "主导功能",
        "功能堆栈",
        "依恋",
        "荣格",
        "外倾",
        "内倾",
        "ni",
        "ne",
        "si",
        "se",
        "ti",
        "te",
        "fi",
        "fe",
        "心理",
        "投射",
        "阴影",
        "防御机制",
        "依恋类型",
        "安全型",
        "焦虑型",
        "四个维度",
        "八个认知",
        "维度",
        "外向",
        "内向",
        "感觉",
        "直觉",
        "判断",
        "知觉",
        "功能排序",
        "类型学",
    ],
    "thesis": [
        "论文",
        "实验",
        "准确率",
        "数据集",
        "基线",
        "消融",
        "损失函数",
        "过拟合",
        "类别不平衡",
        "召回率",
        "f1",
        "深度学习",
        "神经网络",
        "训练",
        "验证集",
        "混淆矩阵",
        "采样",
        "真正例",
        "假正例",
        "假负例",
        "tp",
        "fp",
        "fn",
        "tn",
        "分类",
        "评估",
    ],
    "work": [
        "deeprag",
        "rag",
        "langchain",
        "langgraph",
        "文档",
        "架构",
        "评测",
        "agent",
        "向量库",
        "chroma",
        "qdrant",
        "ollama",
    ],
    "social": [
        "社会",
        "制度",
        "政治",
        "经济史",
        "社会学",
    ],
    "ideas": [
        "奇思",
        "脑洞",
        "科幻设定",
    ],
}

# 域 → 优先 collection（与 build 脚本一致）
# general_kb 放每个域的首位：当前单库部署（本地 qdrant_storage 与 Qdrant Cloud
# 演示实例）只有这一个库，不含 proj_* 系列。若不放首位，任何域问题都会被
# 路由到不存在的 proj_xxx，检索为空后触发"域不匹配"拒答。
# 多库部署时把 general_kb 从这里移除、恢复 proj_* 顺序即可。
DOMAIN_COLLECTIONS = {
    "psychology": ["general_kb", "proj_psychology", "proj_work"],
    "thesis": ["general_kb", "proj_thesis", "proj_work"],
    "work": ["general_kb", "proj_work", "proj_zhesi"],
    "social": ["general_kb", "proj_social", "proj_work"],
    "ideas": ["general_kb", "proj_ideas", "proj_work"],
}

# 明显「人格类型代码」单独加强（避免被误判为普通英文）
_TYPE_CODE = re.compile(
    r"\b(I[NST][FT][JP]|E[NST][FT][JP])\b",
    re.I,
)


def detect_domains(question: str) -> List[str]:
    """返回匹配到的域列表（按命中强度从高到低）。

    打分规则（纯规则、零 LLM，毫秒级）：
        · 命中人格类型码（INTJ/ENFP…）→ psychology 直接 +5
          单列一条是因为这类问题最容易被误路由——"INTJ" 在通用关键词表里
          只是几个字母，但对人格领域是决定性信号。
        · ASCII 关键词命中 → 长度 ≤4 的 +2，更长的 +1
          （短码如 mbti/intj/ni/te 是领域的核心标识，权重给高些；
           长词组多为顺带提及，给 +1）
        · 中文关键词命中 → 一律 +2（中文没有词边界问题，命中即较可信）

    中英文用不同匹配方式：ASCII 走 lower() 后子串匹配，中文直接子串匹配。
    不做词边界判断，宁可过度命中——路由错了还有下游的
    collection_conflicts_with_query 和 _guard_domain_mismatch 兜底。
    """
    if not question:
        return []
    q = question.strip()
    q_lower = q.lower()
    scores = {}

    if _TYPE_CODE.search(q):
        scores["psychology"] = scores.get("psychology", 0) + 5

    for domain, kws in DOMAIN_KEYWORDS.items():
        s = 0
        for kw in kws:
            if kw.isascii():
                if kw.lower() in q_lower:
                    s += 2 if len(kw) <= 4 else 1
            else:
                if kw in q:
                    s += 2
        if s:
            scores[domain] = scores.get(domain, 0) + s

    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])]


def recommend_collections(
    question: str, available: Optional[List[str]] = None
) -> List[str]:
    """推荐 collection 顺序；无域命中则返回 available 原序或默认 work。"""
    domains = detect_domains(question)
    ordered: List[str] = []
    for d in domains:
        for c in DOMAIN_COLLECTIONS.get(d, []):
            if c not in ordered:
                ordered.append(c)
    if available:
        # 只保留实际存在的库，再拼上其余有数据的库
        avail_set = set(available)
        ordered = [c for c in ordered if c in avail_set]
        for c in available:
            if c not in ordered:
                ordered.append(c)
        return ordered
    return ordered or ["proj_work", "proj_psychology"]


def collection_conflicts_with_query(
    question: str, collection: str
) -> Tuple[bool, str, Optional[str]]:
    """用户手选库是否与问题域冲突。

    Returns:
        (冲突?, 说明, 建议 collection)
    """
    domains = detect_domains(question)
    if not domains:
        return False, "", None

    primary = domains[0]
    preferred = DOMAIN_COLLECTIONS.get(primary, [])
    if not preferred:
        return False, "", None

    # 选中的库在推荐列表里 → 不冲突
    if collection in preferred:
        return False, "", preferred[0]

    # 强冲突：心理问题却选了 thesis
    if primary == "psychology" and (
        "thesis" in collection or collection == "proj_social"
    ):
        return (
            True,
            f"问题偏「{primary}/人格心理」，当前库「{collection}」不匹配，易答非所问",
            preferred[0],
        )
    if primary == "thesis" and "psychology" in collection:
        return (
            True,
            f"问题偏论文/实验，当前库「{collection}」偏心理",
            preferred[0],
        )
    # 仅在已知跨域错库场景强制改路；自定义/测试库不强行劫持
    if preferred[0] != collection:
        return (
            False,
            f"更推荐使用「{preferred[0]}」（检测到域={primary}）",
            preferred[0],
        )
    return False, "", preferred[0]


def docs_match_query_domain(question: str, docs: list, min_hits: int = 1) -> bool:
    """粗检：检索到的文档是否至少沾边问题域关键词。

    这是 _guard_domain_mismatch 判"是否答非所问"的唯一依据，所以两个方向的
    误判都要防：
        · 判太严 → 正常问题被拒答（伤害体验）
        · 判太松 → 论文库答人格问题照样放行（伤害正确性，这才是它存在的理由）

    因此设计了三条宽松处理：
        1. 问题域识别不出（domains 为空）→ 直接放行，不拒
           （判不了就不罚，拒答成本高于放行）
        2. 只取前 2 个域 × 每域前 20 个关键词，避免关键词表过宽导致
           "随便什么文档都能命中"
        3. 只看文档前 8 篇、正文整体做子串匹配——够用即可，不必精确

    类型码问题额外补一组词（人格/功能/MBTI…）：因为文档里往往写的是
    "主导功能"而不是 "INTJ"，只按类型码匹配会全数落空。
    """
    domains = detect_domains(question)
    if not domains:
        return True  # 无法判断则放行
    # 收集该域关键词
    kws = []
    for d in domains[:2]:
        kws.extend(DOMAIN_KEYWORDS.get(d, [])[:20])
    if _TYPE_CODE.search(question or ""):
        kws.extend(["人格", "功能", "MBTI", "mbti", "认知"])

    if not docs:
        return False
    blob = " ".join(
        (d.get("content") if isinstance(d, dict) else getattr(d, "content", "")) or ""
        for d in docs[:8]
    )
    blob_l = blob.lower()
    hits = 0
    for kw in kws:
        if not kw:
            continue
        if kw.isascii():
            if kw.lower() in blob_l:
                hits += 1
        elif kw in blob:
            hits += 1
        if hits >= min_hits:
            return True
    return False
