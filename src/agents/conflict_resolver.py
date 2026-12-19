"""多源冲突解决Agent — 检测和标注文档间的矛盾"""

import json

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import get_llm
from src.state import ConflictInfo, GradedDocument

SYSTEM_PROMPT = """你是一个信息冲突分析专家。检查多个文档之间是否存在事实矛盾。

如果存在矛盾，输出JSON：
{
  "has_conflict": true,
  "conflicts": [
    {
      "topic": "冲突主题",
      "positions": [
        {"source": "来源A", "claim": "A的说法", "evidence": "原文片段", "confidence": 0.8},
        {"source": "来源B", "claim": "B的说法", "evidence": "原文片段", "confidence": 0.6}
      ],
      "resolution": "基于证据强度，建议采纳A的说法，因为..."
    }
  ]
}

如果无矛盾：
{"has_conflict": false, "conflicts": []}
"""


def resolve_conflicts(question: str, docs: list[GradedDocument]) -> list[ConflictInfo]:
    """检测和解决多源冲突（LLM版）。

    为什么值得单独做一个 Agent：多来源 RAG 的典型风险是"两份文档对同一指标
    给了不同数字"，而生成模型会**悄悄挑一个**讲出来，用户完全不知道存在分歧。
    冲突检测的价值不是自动裁决谁对，而是把分歧**显式暴露**给用户。

    规模上限（刻意的成本取舍）：
        · 少于 2 篇直接返回空——单篇文档谈不上"冲突"
        · 最多取前 6 篇、每篇正文截断 500 字符——冲突检测是"锦上添花"环节，
          不该为了它把上下文撑爆；真正的长尾冲突允许漏检

    LLM 不可用时降级到离线版（resolve_conflicts_offline），保证这个环节
    在离线环境下依然有输出，而不是整条链路断掉。
    """
    if len(docs) < 2:
        return []

    llm = get_llm(temperature=0)
    if llm is None:
        # 降级到离线模式
        return resolve_conflicts_offline(question, docs)

    docs_text = "\n---\n".join(
        f"[来源: {doc['source']}, 第{doc['page']}块]\n{doc['content'][:500]}"
        for doc in docs[:6]
    )

    prompt = f"""问题：{question}

以下多个文档片段可能包含矛盾信息，请检查：

{docs_text}

是否存在文档间的事实矛盾？"""

    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=prompt),
    ]

    try:
        response = llm.invoke(messages)
        content = response.content
        # 剥离 markdown 代码围栏：模型即使被要求"输出JSON"，仍习惯性包一层
        # ```json ... ```。这里手工剥而不是直接用 safe_parse_json，
        # 属于历史遗留写法——新增解析点请统一用 src/llm/constrained_decoder.safe_parse_json。
        if "```json" in content:
            json_str = content.split("```json")[1].split("```")[0]
        elif "```" in content:
            json_str = content.split("```")[1].split("```")[0]
        else:
            json_str = content
        data = json.loads(json_str.strip())
    except Exception:
        # 解析失败一律当"无冲突"处理，不向上抛：
        # 冲突检测是附加信息，解析炸掉不该让整个问答失败。
        return []

    if not data.get("has_conflict"):
        return []

    conflicts = []
    for c in data.get("conflicts", []):
        conflicts.append(
            ConflictInfo(
                topic=c.get("topic", ""),
                positions=c.get("positions", []),
                resolution=c.get("resolution", ""),
            )
        )
    return conflicts


def resolve_conflicts_offline(
    question: str, docs: list[GradedDocument]
) -> list[ConflictInfo]:
    """离线版冲突检测（无 LLM，纯正则启发式）。

    思路：**只盯着数值断言**。文档间真正有杀伤力的矛盾，绝大多数是
    "同一个指标给了不同数字"（准确率 92% vs 95%），而不是措辞差异。
    于是用「中文词组 + 数字」的正则把每篇的数值断言抽出来，
    同一关键词出现多个不同数值、且来自不同来源，就判为一条冲突。

    能力边界要说清楚：它只能发现**表述形式相近**的数值矛盾，
    同义不同词（"准确率" vs "精确率"）会漏；语义层面的矛盾（一件事两种说法
    但不带数字）完全发现不了。所以它是降级方案，不是等价替代。
    """
    # 简化实现：如果多个来源有同一个关键词但数值不同，标记冲突
    if len(docs) < 2:
        return []

    import re

    # 提取每个文档中的数值断言（如 "准确率95%"）
    # 正则 [一-鿿] 是 CJK 统一汉字区间，\d+\.?\d* 覆盖整数与小数，
    # 末尾 % 可选（"95%" 和 "95 分" 两种写法都能吃到）
    number_claims = {}  # {source: [(keyword, value)]}
    for doc in docs:
        numbers = re.findall(r"([一-鿿]+)\s*[:：]?\s*(\d+\.?\d*)\s*%?", doc["content"])
        for keyword, value in numbers:
            if keyword not in number_claims:
                number_claims[keyword] = []
            number_claims[keyword].append(
                {
                    "source": doc["source"],
                    "value": value,
                    "context": doc["content"][:100],
                }
            )

    # 找有冲突的（同一关键词不同数值）
    # 两个条件缺一不可：数值要不止一种（否则没有分歧），来源也要不止一个
    # （同一份文档自己前后写了两个数字，那是文档内部的事，不算多源冲突）。
    conflicts = []
    for keyword, claims in number_claims.items():
        values = set(c["value"] for c in claims)
        sources = set(c["source"] for c in claims)
        if len(values) > 1 and len(sources) > 1:
            positions = [
                {
                    "source": c["source"],
                    "claim": f"{keyword}: {c['value']}",
                    "evidence": c["context"],
                    "confidence": 0.5,
                }
                for c in claims
            ]
            conflicts.append(
                ConflictInfo(
                    topic=keyword,
                    positions=positions,
                    resolution=f"多个来源对'{keyword}'给出不同数值，需人工确认",
                )
            )

    return conflicts[:3]
