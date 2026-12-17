# 四指标审计：离线启发式实现公式说明

这份文档把 `src/evaluation/ragas_evaluator.py` 与 `src/evaluation/metrics.py` 里的四个指标算法逐条写明。目的有两个：一是让评测口径可复现、可审计，不依赖任何外部 API；二是说明这四项离线启发式指标的精确计算方式与局限。

这些指标与官方 RAGAS 同名，但**不是** `pip install ragas` 的实现。命名对齐是为了便于对照，算法是本项目自有的离线启发式（中文 jieba / 字符 bigram）。官方 ragas 双轨尚未接入，属增量计划；接入后本文档并列两轨数值。

## 指标一：Answer Relevancy（答案相关性）

- **输入**：question（问题）、answer（答案）、context（上下文，当前未参与计算）。
- **算什么**：问题分词与答案分词的覆盖率，衡量答案是否围绕问题。
- **分词**：`_tokenize_zh` 先用 jieba 切词，再补英文词正则，最后加中文字符 bigram 兜底（避免英文 `split()` 导致中文 Relevancy 恒为 0）。
- **公式**：`overlap = |question_tokens ∩ answer_tokens| / |question_tokens|`，再 `score = min(1.0, overlap * 1.2) * length_penalty`。
- **长度惩罚**：答案 >1000 字 ×0.8，>500 字 ×0.9。
- **拒答特判**：答案含"不知道/无法回答/没有相关"等词，固定返回 0.25（允许 no_knowledge 场景，不判 0）。
- **边界**：答案 <8 字且 overlap <0.1 判 0；question 为空判 0。
- **局限**：纯词面重叠，不理解语义；同义改写可能低分。

## 指标二：Context Precision（上下文精确度）

- **输入**：contexts（文档列表，每项含 grade 字段）、ground_truth（未使用）。
- **算什么**：检索到的文档里标记为 relevant 的比例。
- **公式**：`precision = count(ctx.grade == "relevant") / len(contexts)`。
- **边界**：contexts 为空返回 0。
- **依赖**：依赖上游 `graded_docs` 的 grade 标注质量；标注若有偏差，此指标继承偏差。

## 指标三：Context Recall（上下文召回率）

- **输入**：contexts、ground_truth（可选）、answer（可选）。
- **算什么**：检索上下文对标准答案或生成答案的覆盖程度。三分支：
  1. 有 ground_truth：`|gt_tokens ∩ context_tokens| / |gt_tokens|`；
  2. 无 ground_truth 有 answer：`|answer_tokens ∩ context_tokens| / |answer_tokens|`（答案词有多少能在上下文找到）；
  3. 两者都无：按 relevant 文档数估算 `min(1.0, relevant_count / 3)`（假设需 3 篇相关文档）。
- **边界**：contexts 为空返回 0。
- **局限**：分支 3 是粗略假设，不是真实召回；引用时须说明走了哪个分支。

## 指标四：Faithfulness（忠实度）

- **输入**：answer、contexts、hallucination_score（可选）。
- **算什么**：答案是否忠实于检索上下文，无幻觉。
- **公式**：有 hallucination_score 时 `1.0 - hallucination_score`；否则用答案词与上下文词的覆盖率（停用词过滤后）。
- **分词差异**：此指标的 fallback 用 `answer.lower().split()`（英文空格切分），中文效果弱于指标一；这是已知实现不一致，后续统一。
- **边界**：answer 或 contexts 为空返回 0；答案词全被过滤返回 0.5。

## 综合分

`ragas_score = 四指标算术平均`（0–1）。另有 `src/evaluation/metrics.py` 的 `evaluate_pipeline` 给出 0–100 综合分，权重为：precision 30 / faithfulness 40 / citation_density 15 / completeness 15。两者口径不同，不要混用。

## 复现

```bash
# 单条 / 批量调用示例见 src/evaluation/ragas_evaluator.py
# evaluate_single_query(...) 与 evaluate_batch(...)
python -c "from src.evaluation.ragas_evaluator import RAGASEvaluator; print(RAGASEvaluator().evaluate_batch([]))"
```

## 官方 ragas 双轨（pending）

`pyproject.toml` 已保留官方 ragas 的可选依赖注释。接入步骤：锁版本 → golden-60 转 `SingleTurnSample` → 接 judge LLM → 跑四指标 → 产物落 `evaluation/reports/ragas_official_<date>.json`。接入前此轨所有数值标 pending，不估造。
