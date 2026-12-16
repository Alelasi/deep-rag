"""LangGraph 状态定义 — 7层Pipeline的数据流"""
from typing import TypedDict, Optional, Literal


class Document(TypedDict):
    """检索到的文档片段"""
    doc_id: str
    content: str
    source: str           # 来源文件名
    page: int             # 页码/块号
    metadata: dict        # 额外元数据


class GradedDocument(TypedDict):
    """经过Corrective RAG评分的文档"""
    doc_id: str
    content: str
    source: str
    page: int
    grade: Literal["relevant", "ambiguous", "irrelevant"]
    relevance_score: float   # 0-1 相关度
    reasoning: str           # 评分理由
    metadata: dict           # 保留检索侧元信息（分数/章节路径/折叠标记）


class Citation(TypedDict, total=False):
    """引用溯源"""
    text: str             # 引用的原文片段
    source: str           # 来源文件
    page: int             # 页码
    index: int            # 在 prompt 中的文档编号（[n] 标记）
    doc_id: str           # 对应文档 ID
    score: float          # 相关度分数
    method: str           # 引用识别方式: marker | filename | fallback
    char_start: int       # 匹配片段在源文档中的起始字符下标
    char_end: int         # 匹配片段在源文档中的结束字符下标
    match_score: float    # 片段定位匹配度（0.0-1.0）
    vector_score: float   # 向量相似度得分
    bm25_score: float     # BM25 词面得分
    rrf_score: float      # RRF 融合得分
    heading_path: str     # 章节路径（如 "八个认知功能 > 判断功能"）
    file_page: int        # 物理页码
    source_collapsed_count: int  # 同源折叠的额外片段数
    bib_penalized: bool   # 是否命中参考文献降权
    matched_paths: list[str]     # 命中的召回路径（bm25 / vector）


class ConflictInfo(TypedDict):
    """多源冲突信息"""
    topic: str            # 冲突主题
    positions: list[dict] # [{source, claim, evidence, confidence}]
    resolution: str       # 解决方案/建议


class RAGState(TypedDict):
    """DeepRAG Pipeline全局状态"""

    # --- 输入 ---
    question: str                          # 用户提问
    collection_name: str                   # 知识库名称
    prior_context: str                     # 相关前轮摘要 + 一致性硬约束（可空）

    # --- 1.Query分析 ---
    question_type: Literal["factual", "reasoning", "comparison", "open_ended"]
    rewritten_query: str                   # 改写后的查询
    search_queries: list[str]             # 拆分的多个子查询

    # --- 2.检索 ---
    retrieved_docs: list[Document]         # 原始检索结果

    # --- 3.Corrective RAG文档评分 ---
    graded_docs: list[GradedDocument]      # 评分后文档
    relevant_count: int
    irrelevant_count: int

    # --- 4.路由决策 ---
    retrieval_decision: Literal["generate", "rewrite", "web_search"]

    # --- 5.生成 ---
    answer: str                            # 生成的答案
    citations: list[Citation]              # 引用列表

    # --- 6.事实校验(Self-RAG) ---
    hallucination_score: float             # 幻觉评分 0-1 (0=无幻觉)
    fact_check_passed: bool
    # 校验可信度：1.0=真做了 LLM 校验 / 0.4=离线词覆盖粗筛 / 0.0=压根没检查成
    # 2026-09-21 补：此前 fact_checker 产出但 build.py 未传递，导致「没校验成」
    # 在 UI 上被 default=True 渲染成 ✅ 并通过 1-hallucination_score 显示高可信度。
    fact_check_confidence: float
    fact_check_reason: str                 # 机器可读原因码（如 check_unavailable）
    unsupported_claims: list[str]          # 未被文档支持的断言
    regenerate_count: int                  # Self-RAG 重新生成次数（与 Corrective retry_count 分离）

    # --- 7.冲突解决 ---
    conflicts: list[ConflictInfo]

    # --- Web Fallback ---
    web_results: list[Document]
    used_mock_web: bool                    # Web 结果是否为 mock 占位
    no_knowledge: bool                     # 知识库+真实 Web 均无可用证据
    used_web_fallback: bool

    # --- 流程控制 ---
    current_step: str
    retry_count: int
    max_retries: int
    need_human_review: bool                 # 是否需要人工审核（Human-in-the-Loop）
    errors: list[str]
    history: list[str]

    # --- ReAct Agent 循环（v2.4新增）---
    next_action: str                        # Agent决策的下一步操作
    agent_reason: str                       # Agent决策理由
    retrieval_round: int                    # 当前检索轮次
    used_tools: list[str]                   # 已使用的工具列表
