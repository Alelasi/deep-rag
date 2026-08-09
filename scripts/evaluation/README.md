# 评测脚本套件（scripts/evaluation）

本目录提供三个**真正能跑、基于活路径、有客观指标**的 RAG 评测脚本，弥补此前全仓
只有「关键词命中 N/20」端到端评测、缺乏语料级 recall@k / MRR 的缺口。

| 脚本 | 作用 | 是否调 LLM | 是否写库 |
|------|------|-----------|---------|
| `build_qrels.py` | 半自动标注 qrels（问题→相关文档集合）基准 | 否 | 否（只读检索） |
| `run_retrieval_eval.py` | 纯检索指标评测 + BM25修复前后对比 | 否 | 否（只读检索） |
| `verify_e2e.py` | 真机端到端验收 8 项（写好，由主流程真跑） | 否 | 仅临时集合，不动 proj_* |

> 旧的 `rag_evaluation_v3.py` 已被标记为 **DEPRECATED**（见文件头）。它因
> `src/ui/evaluation_engine.py` 仍通过 importlib 动态加载 `evaluate_detailed()` 而
> 不能直接删除，保留仅供 UI 评测链路兼容，新流程请勿使用。

## 依赖前提

- **Qdrant 必须已启动**（本地 server 或远程），且目标集合已索引。
- 运行这些脚本必须用项目 venv 的 python（PowerShell）：
  `& ".\.venv\Scripts\python.exe" scripts/evaluation/xxx.py ...`
  ⚠ **绝不要在 Bash 里跑 venv 的 python.exe**（会 segfault exit 139）。
- 纯语法校验可用 managed python：`"...\binaries\python\versions\3.13.12\python.exe"`。
- `build_qrels.py` / `run_retrieval_eval.py` 依赖 `jieba`、`rank_bm25`，均在 venv 中。
- `verify_e2e.py` 造 .docx/.xlsx 依赖 `python-docx` / `openpyxl`（已装）；.pdf 依赖
  `reportlab`（可能未装，未装则自动 SKIP，不会让脚本崩溃）。

## 典型用法

### 1) 半自动标注 qrels
```powershell
& ".\.venv\Scripts\python.exe" scripts/evaluation/build_qrels.py `
    --collection proj_zhesi --top-n 20 `
    --output scripts/evaluation/qrels.json

# 导出易读中文复核清单 + 可编辑 JSON
& ".\.venv\Scripts\python.exe" scripts/evaluation/build_qrels.py `
    --collection proj_zhesi --review

# 人工改完 qrels.manual.json 后合并
& ".\.venv\Scripts\python.exe" scripts/evaluation/build_qrels.py `
    --collection proj_zhesi --merge-manual scripts/evaluation/qrels.manual.json
```

### 2) 检索指标评测（含 BM25 修复前后对比）
```powershell
& ".\.venv\Scripts\python.exe" scripts/evaluation/run_retrieval_eval.py `
    --collection proj_zhesi --qrels scripts/evaluation/qrels.json --top-k 10
```
输出：控制台中文摘要 + `检索评测结果.json` + `检索评测报告.md`。
两种配置：`fusion_bm25`（注入 BM25 的混合检索，修复态）vs `vector_only`
（强制 bm25=None，复现 BM25 断链回归态），差值即修复收益。

### 3) 真机端到端验证
```powershell
& ".\.venv\Scripts\python.exe" scripts/evaluation/verify_e2e.py
# 调试保留临时集合：追加 --keep
```
8 项验收：富格式索引 / 增量跳过 / 变更更新 / BM25断链修复 / payload透传 /
老库只读兼容 / 写保护闸 / 引用提取。全 PASS→退出码 0，有 FAIL→1。

## 指标说明

`run_retrieval_eval.py` 顶部提供纯函数（零 src 依赖，可被单测直接 import）：
`recall_at_k` / `mrr_at_k` / `ndcg_at_k` / `hit_rate_at_k`。
- recall@k：top-k 内召回的相关文档比例。
- MRR@k：首个相关文档排名倒数的均值。
- nDCG@k：折扣累积增益归一化（相关文档等权）。
- hit_rate@k：top-k 是否至少命中一个相关文档。

## ⚠ 自动标注 qrels 的局限性（请诚实对待）

`build_qrels.py` 的自动标注**不是人工金标准**。它用参考答案与候选文档的
「字符 bigram Jaccard + 分词 token 召回率」客观重叠信号打标，超过阈值判为相关。
这是**启发式代理信号**，存在已知偏差：

1. **召回偏差**：重叠高 ≠ 真相关；重叠低 ≠ 真不相关（表述不同但语义相关会被漏标）。
2. **仅覆盖被检索器召回的候选**：top-N 之外真正的相关文档不会被标出，qrels 天然不完整。
3. **阈值敏感**：阈值高低直接影响相关集合大小，进而影响召回率绝对值。
4. **域依赖**：在 MBTI/九型人格这类短答案、术语密集的数据上信号较稳；换长文/多跳问答需重新评估。

因此：
- 自动条目 `method="auto"`，**仅用于不同检索配置之间的相对对比**（如修复前后），
  **不可直接当作绝对准确率对外引用**。
- 评测报告会区分 `auto` 与人工确认的 `manual`；正式结论应以人工复核（review→merge）
  后的 `manual` 条目为准。
- 本套件不调用 LLM/API，指标完全可复现、客观，但"相关性真值"仍需人工兜底。
