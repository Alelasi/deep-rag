# DeepRAG：能说「不知道」的文档问答引擎

> 大多数 RAG 演示都在展示答得有多顺；这个项目重点打磨三件上线前绕不开的事：**依据不足主动拒答**、**提示注入前置短路**，以及**可复现的离线评测与诚实口径**。

**给谁用**：需要查跨站技术文档、且不想被流畅幻觉误导的开发者（我自己就是第一个用户）
**为什么做**：官方文档分散在 4 个站点、版本迭代快，查一个问题平均要花 **10–30 分钟**，普通问答还缺「无据拒答」与「可溯源出处」
**核心做法**：用 LangGraph 串联混合检索（Qdrant + SQLite FTS5 BM25 + RRF k=10 等权融合）、文档评分与事实校验；检索不到时直接说「依据不足」，不硬编答案；遇到提示注入在进检索前直接短路拦截

| 口径 | 值 | 说明 |
|---|---|---|
| 端到端主路径回归 | **20 题 · 单次最好 0.95（2026-07-22，19/20）· 最近重跑 12/20（2026-10-04）** | 需向量库在跑 [^1] |
| 多学科自建题集 | **39 题 · 97.4%**（单次结果，无复现支撑） | 题集非默认 [^2] |
| 意图专项 | **150 题 · L1≈72%** | 另有更高结果 [^3] |
| 端到端延迟 | **中位数 1.25s（19 非拒答样本；全 20 题含拒答 1.24s） / 慢题 60–122s** | 双峰，非单一值 [^4] |

[^1]: `python evaluation/run_e2e_20.py` **需先启动向量库并建好索引**；裸跑（无库）实测 **1/20**（2026-09-23 本机确认）。
[^2]: 出自 `evaluation/reports/multidim_20260718_B_97pct.md`；题集是 `multidim_cases_psych_heavy_backup.json`（39 条），而脚本**当前默认**跑的是 `multidim_cases.json`（**197 条**），照默认跑得不到这个数。
[^3]: 仅为意图分类，**不是**系统准确率。同题集另有 77.3% / **78.7%** 两份结果（后者对应 `use_llm=True`，即当前默认），**哪个权威待重跑确认**，见 `docs/审计真相表_P0.md` 复核段。
[^4]: 原始数据 `evaluation/reports/e2e_20_20260722_qdrant_up.json`（20 题）：12 题 0.96–2.16s，7 题 60.6–122.0s（占全 20 题 35.0%、占 19 题非拒答 36.8%），1 题 0s（`e2e_17` 拒答）。此前只写「86s」，那是**某个慢题的单个样本**，既非中位数也非最慢。

> **这个项目想验证的差异，不在"用了什么技术"，而在"数字敢不敢被复现"。**
> 所有对外指标都绑定可复现命令；无复测支撑的历史数字（`95% 准确率` / `99.5% 可用性` /
> `成本 -64%` / `幻觉率 5%`）已从本仓库**清除**，原因与过程见 [审计真相表_P0](docs/审计真相表_P0.md)。
>
> ⚠️ **`docs/` 下的历史技术文档**（多为 2026-06 前后所写）**保留原貌、未逐篇改**，
> 其中出现的指标数字（如 `85%` / `92%` / `66 倍`）**属当时的旧口径，不代表当前状态**。
> **当前可用口径只认一处**：[审计真相表_P0](docs/审计真相表_P0.md)。
> 四指标评测是**离线启发式**（中文 jieba/bigram），**不是**官方 `ragas` 包。

**定位**：开源实验项目 · 能力版本 **v2.9.x** / 包版本 **0.2.9**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![CI](https://github.com/Alelasi/deep-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Alelasi/deep-rag/actions/workflows/ci.yml)

> **个人项目（2025.11 本地启动，2026.05 首个公开提交，1 人，AI 编程工具辅助实现）**：DeepRAG 可靠性实验台（RAG 拒答护栏、离线回归与检索评测）。
> 指标口径以 `docs/审计真相表_P0.md` 与实测报告为准，本 README 只声明本项目自身的状态。

---

##  项目背景

### 真实场景：学习 LangChain 的痛点

**问题来源**：
在学习 LangChain/LangGraph 期间，发现官方文档分散在多个站点（Python 文档、JS 文档、API Reference、GitHub），版本更新快（0.1→0.2→0.3），同学经常遇到以下问题：

**核心痛点**：
-  **查找困难**：同一个概念在 4-5 个页面分散，需要人工整合
-  **耗时严重**：查一个问题平均花费 10-30 分钟（打开多个标签页、比对版本差异）
-  **重复劳动**：同一类问题反复查（如"如何配置 API Key"、"LCEL 语法怎么写"）
-  **学习效率低**：花大量时间查文档，真正写代码时间不到 50%

**实际效果**（学习场景，非生产 SLA）：
-  响应：**实测中位数 1.25s（19 非拒答样本；全 20 题 1.24s）**，慢题（需完整 LLM 链路，7 题占 35.0%）60–122s，「秒级」是早期设想，已删
-  评测：主 golden **60** 条；意图专项集 150 条（L1≈**72%**，非系统 95%）
-  演示知识：`data/sample_docs/` + 可自建索引

---

### 技术价值与潜在应用场景

**本项目定位**：开源技术文档问答实验项目，聚焦检索可溯源与无证据拒答能力验证

**技术特点**：混合检索 + Self-RAG 自我纠错 + 动态工具路由。不做速度声明，实测中位数 1.25s（19 非拒答样本；全 20 题 1.24s）、慢题 60–122s（本地 7B，7/20），本项目价值在「有依据 / 会拒答」，不在快。

> 早期版本此处有一段关于企业应用的理论推算，含未复测的推测性表述，已按本仓库诚实约定移除。真实性能口径见下方「性能与评测口径」与「Known Limitations」。

---

### 技术解决方案：Agentic RAG 智能问答系统

**系统定位**：技术文档智能助手，自动回答常见问题，复杂问题提供多源综合答案

**核心能力**：
1. **动态工具路由**：Agent 自动选择最佳检索策略
   -  本地文档查询：Vector Search Tool
   -  实时信息查询：GitHub API Tool
   -  外部资源查询：Web Search Tool

2. **混合检索**：向量检索（语义理解）+ BM25（关键词匹配）+ RRF
   - 主实现：`src/retrieval/hybrid.py` 的 `HybridRetriever(indexer)`

3. **Self-RAG 事实校验与质量兜底**
   - 默认 `ENABLE_SELF_RAG_LOOP=false` 关闭底层配置回环；主图仍会在校验失败、非无知识拒答且尚未重生成时，允许一次重新生成。
   - 开启 `ENABLE_SELF_RAG_LOOP=true` 后，底层按校验结果、幻觉阈值与 `SELF_RAG_MAX_REGENERATE` 路由；该上限默认 1。主图另保留上述一次失败兜底。

**传统方案 vs Agentic RAG**：
```
问题："LangChain 0.3 有什么新特性？有没有已知 bug？"

 传统 RAG：只能查本地文档库 → 无法回答实时信息
 Agentic RAG：
   ├─ 识别查询意图：新特性（文档）+ 已知 bug（实时）
   ├─ 并行调用工具：Vector Search + GitHub Issues API
   └─ 综合答案：完整回答两个子问题
```

---

##  项目规模与指标

### 代码规模（2026-12-27 磁盘快照）

```python
# 在仓库根目录执行；包含未跟踪文件与 __init__.py，不代表提交态
import ast
from pathlib import Path

src_files = sorted(Path("src").rglob("*.py"))
test_files = sorted(Path("tests").rglob("test_*.py"))
print("src Python files:", len(src_files))
print("src physical lines:", sum(len(p.read_text(encoding="utf-8-sig").splitlines()) for p in src_files))
print("test files:", len(test_files))
print("test functions (AST):", sum(
    1 for p in test_files
    for n in ast.walk(ast.parse(p.read_text(encoding="utf-8-sig")))
    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test_")
))
```

- **源码快照**：`src/` **109 个 Python 文件 / 30,509 物理行**（2026-12-28 核查；含 17 个 `__init__.py`，不含 `__init__.py` 为 92 个文件 / 30,148 行）。说明文字与代码后续修改会改变行数，引用前重跑。
- **测试函数**：`tests/` **62 个测试文件 / 679 个 AST 测试函数**（`pytest -m L1` 离线单测实测 **618 passed, 2 skipped**）。
- **用例与函数分开计数**：pytest 参数化会展开用例，执行数还受标记筛选与跳过影响。历史 443 是 grep 宽口径命中数，不能与 AST 函数数直接相减；全仓总行数本轮未统计，不沿用旧总数。

>  **旧统计已废弃**：原文写「核心业务 7,600+ 行 / 完整项目 17,800+ 行 /
> 60+ 源码文件 / 17 个测试文件 / 113 用例」，那是 2026-06 的口径，
> 与实测不符（且当时的统计命令过滤方式也不同）。
> **报数字必须连统计命令一起说**，这是唯一能让对方复现的方式。

### 版本演进（以 git 提交可核验的节点为准）

> 早期迭代发生在首次提交之前，无独立提交记录可锚定具体日期，故不写死月份与准确率阶梯。
> 本仓库 git 首提交为 **2026-05-28**（`7f51aa3`，起始即 v2.1 混合检索），与"2026 年 5 月开始开发"一致。

- **本地开发期（首提交前）**：简单 RAG → Corrective RAG → Self-RAG → 混合检索的能力迭代。
  该阶段无早期 commit 锚点，版本号与时间线仅按能力里程碑对齐。
- **v2.1**（2026-05-28，首提交 `7f51aa3`）：混合检索，项目首次进入 git。
- **v2.2 / v2.3**：增强检索、LLMOps 工程化。这两个节点在 git 中无独立提交（夹在 05-28 与 07-25 之间），只作能力里程碑叙述。其 2026.06.07 / 2026.06.08 的日期锚于 [CHANGELOG [0.2.1] - 2026-06-08](CHANGELOG.md)（包版本 0.2.x 与能力版本 v2.x 为双编号，日期同源）。
- **v2.4–v2.8**（2026-06~07）：ReAct Agent、多模型路由、Reranker API 模式、Ollama 优化。
- **v2.9.x**（2026-07-25，提交 `08b8337` 起）：GitHub 上线 + 展示网站 + CI/CD + Railway 部署配置。

历史版本的具体行数与准确率数字（如 111/300/500 行、60%/75%/82%/88%）**无评测产物支撑，不作数**；
当前可引用口径见下方「性能与评测口径」。

### 性能与评测口径（复现与边界说明）

| 项 | 当前可证明口径 |
|----|----------------|
| 包版本 / 能力版本 | **0.2.9** / **v2.9.x** |
| Golden 集 | `evaluation/golden_test_set.json` **60** 条 |
| 端到端回归 | `evaluation/e2e_20.json` + `python evaluation/run_e2e_20.py` |
| 意图 L1 | 专项 150 条约 **72%**（≠「系统准确率 95%」） |
| 离线四指标 | `src/evaluation/ragas_evaluator.py` **启发式**（非官方 `ragas` 包） |
| Self-RAG 回环 | 配置默认 **关**，主图校验失败仍可重生成一次；配置上限见 `SELF_RAG_MAX_REGENERATE`（默认 1） |
| 历史报告中的 95% / 99.5% / -64% / 100% 覆盖 | **未与本仓库最新 pytest 绑定**，仅作历史实验叙述 |

### 评估体系

- **主路径评测**：e2e_20（强制 `src.graph`）+ golden 60
- **意图专项**：150 条，L1≈72%（规则/本地模型上限需诚实说明）
- **四指标**：Answer Relevancy / Context Precision / Recall / Faithfulness（离线启发式，中文 jieba/bigram）

#### 指标审计表（Metric Audit Table）

每个对外披露的指标一行。数值、日期、入口全部取自 `evaluation/reports/` 实盘报告；官方 ragas 轨道尚未接入，标 pending。复现前先读「Reproduce」。

| 指标 | 数值 | 数据集 | 实现轨道 | 评测日期 | 复现入口 |
|---|---|---|---|---|---|
| e2e 主路径 | 19/20 (95.0%) 单次最好；最近重跑 12/20 (60.0%) | e2e-20 | 启发式关键词 | 2026-07-22 / 2026-10-04 | `python evaluation/run_e2e_20.py` |
| 多学科 | 97.4% (38/39) | multi-39（197 题子集） | 启发式 | 2026-07-18 | `python evaluation/run_multidim_eval.py` |
| 意图 L1 | ≈72% | intent-150 | 规则/本地模型 | 见 `docs/审计真相表_P0.md` 复核段 | 意图专项脚本 |
| faithfulness | 离线启发式（公式见下） | golden-60 | 离线启发式 / 官方 ragas pending | — | `src/evaluation/ragas_evaluator.py` |
| answer_relevancy | 离线启发式（公式见下） | golden-60 | 离线启发式 / 官方 ragas pending | — | 同上 |
| context_precision | 离线启发式（公式见下） | golden-60 | 离线启发式 / 官方 ragas pending | — | 同上 |
| context_recall | 离线启发式（公式见下） | golden-60 | 离线启发式 / 官方 ragas pending | — | 同上 |

> e2e「95%」是单次最好结果（19/20，2026-07-22），最近一次重跑为 12/20（2026-10-04），两次都列，不挑好看的单个写。同一天还有一次首跑（6/20，无知识率 85%，空库），性质等同裸跑，已作废不采用。四指标公式文档化见 [evaluation/METRIC_AUDIT.md](evaluation/METRIC_AUDIT.md)。

#### Reproduce（复现入口）

```bash
# 1. 环境：Python 3.11+，安装依赖并配置 .env（填入自己的 key）
pip install -r requirements.txt && cp .env.example .env

# 2. 启动向量库（Qdrant），详见「快速开始 → 启动向量库」

# 3. 复跑各 suite（需向量库在跑；裸跑无库会得到极低分，非缺陷）
python evaluation/run_e2e_20.py        # e2e-20
python evaluation/run_multidim_eval.py # 多学科
python evaluation/run_evaluation.py    # 基础题集
```

各指标的精确入口见「指标审计表」复现列。评测产物为 JSON + Markdown 双格式，落在 `evaluation/results/` 与 `evaluation/reports/`。仓库无统一 `make eval-all` 入口，按上方三条命令分别跑。

#### Known Limitations（诚实约定的延伸）

- **四指标非官方 ragas**：当前为离线启发式实现（中文 jieba / 字符 bigram，公式见 `evaluation/METRIC_AUDIT.md`）。官方 `ragas` 包轨道未接入，`pyproject.toml` 保留了可选项注释；接入属增量计划，不影响现有指标可用性。
- **延迟长尾**：中位数 1.25s（19 非拒答样本；全 20 题 1.24s），慢题 60–122s（7/20，rerank 开启 + 长上下文题），已做 rerank on/off 对比，见 `evaluation/reports/e2e_20_rerank_on.md` / `e2e_20_rerank_off.md`。
- **决策链追踪**：`@trace_node` 追踪链路已验证可用，headless 环境以结构化导出替代 UI 截图，证据见 `docs/trace_summary_*.md`（由 `python evaluation/verify_trace.py` 生成，五个核心节点 analyze_query / retrieve / grade_docs / generate / fact_check 各一条真实 emit 的结构化 trace）。Langfuse 云端 trace 未在本次验证范围：`.env` 未配置 `LANGFUSE_PUBLIC_KEY/SECRET_KEY`，tracer 按设计降级为 console 输出；配置 key 后可另验云端回放。向量库未启动时只能验证追踪链路本身，不跑真实 RAG pipeline。
- **企业应用价值**：原「理论推算」段已按诚实约定移除，本仓库只声明自身可复现状态。
- **样本规模**：多学科 97.4% 为 39 题子集结果（源题集 197 题），意图 72% 为专项分类准确率（非系统准确率），引用时须带这些口径。

**评估集示例**：
```markdown
【简单】"LangChain 是什么？"
→ 意图：知识查询-概念解释
→ 工具：Vector Search
→ 难度：简单

【中等】"LangChain 0.3 版本和 0.2 版本的 LCEL 语法有什么区别？"
→ 意图：知识查询-版本对比
→ 工具：Vector Search + Filtering
→ 难度：中等

【困难】"我想用 LangChain 实现一个 RAG 系统，支持 Qdrant 向量库和 FastAPI 接口，有完整示例吗？最新版本有哪些坑？"
→ 意图：知识查询 + 实时查询（混合）
→ 工具：Vector Search + GitHub Issue API + Web Search
→ 难度：困难（多跳推理 + 多工具编排）
```

---

##  最新更新

### v2.3 - LLMOps工程化（2026.06.08）⭐

**工程化能力**：可观测性（LangFuse 追踪 + P50/P90/P99）、离线四指标评测、失败降级与重试。均为本仓库已实现模块，能力边界见 Known Limitations。

1. **可观测性（Observability）**
   - LangFuse分布式追踪（280行tracer.py）
   - 追踪 5 个核心节点：analyze_query（查询分析）/retrieve（检索）/grade_docs（评分）/generate（生成）/fact_check（校验），见 `src/pipeline/build.py` 的 `@trace_node` 装饰器
   - 性能监控：P50/P90/P99延迟分布
   - 成本追踪：Token消耗实时监控

2. **评估体系（Evaluation）**
   - 离线启发式四指标：Faithfulness / Answer Relevancy / Context Precision / Context Recall（非官方 `ragas` 包）
   - 意图专项 150 题；主 golden 集 60 题、端到端主路径回归 20 题，分别报告
   - `src/evaluation/metrics.py` 另有分层评分：检索与生成分别评估，再拼加权 overall；与上述四指标独立命名

3. **可靠性（Reliability）**
   - 3 层降级策略：缓存 → 本地模型 → 人工兜底
   - 熔断器机制：防止级联失败
   -  可用性原写「99.5%」，**属废弃口径**（未与最新 pytest 绑定），已删

4. **成本控制（Cost Control）**
   - Token 追踪：识别最慢节点（350 行）
   - 瓶颈优化：定位 doc_grader 为耗时节点并优化

**技术指标**：
- 核心代码：810 行（observability / reliability / cost_control 模块）

>  原文「整体成本降低 **64%**」「响应时间 **<1.5s**（P50 1.2s / P90 2.0s）」
> 「可用性 **99.5%**」均属**废弃口径**，无复测支撑，已删。
> 当前可证明的延迟口径：**双峰分布**，中位数 **1.25s**（19 非拒答样本；全 20 题 1.24s），慢题 **60–122s**（7/20，本地 7B 链路）。
>  此前写「86s」是把某个慢题当成了代表值，2026-09-23 按 20 题原始数据更正。

---

### v2.2 - 增强检索模块（2026.06.07）⭐

**核心创新**：5 个增强检索机制

1. **问题拒识（QueryValidator）**
   - 4 层过滤规则：长度检查 + 恶意检测 + 闲聊检测 + 有效查询识别
   - 防护 prompt injection 攻击
   -  原写「拒识准确率 **85%**」，废弃口径，已删（讲机制即可）

2. **多路推理（MultiPathRetriever）**
   - 3 路径并行检索：simple（向量）+ smart（查询优化）+ expanded（查询扩展）
   - RRF 融合排序
   -  原写「召回率提升 **88% 到 92%**」，废弃口径，已删

3. **精排（Reranker）**
   - **Cross-Encoder 精排（BGE / `bge-reranker-v2-m3`）**
   -  原文写的是「**ColBERT** 重排」，**本仓从未实现 ColBERT**
     （`colbert_rerank` 全仓无定义，import 必然失败）。
   -  原写「Top-5 准确率 **88% 到 95%**」，废弃口径，已删

4. **Web 兜底（WebSearchFallback）**
   - 检索失败时自动 Web 搜索
   -  原写「覆盖率 **100%**」，绝对化表述，已删

5. **模式切换（3 种模式）**
   - simple 模式：速度优先
   - smart 模式：平衡模式
   - expanded 模式：准确率优先
   -  原写的 ~10ms / ~15ms / ~25ms 为**设计目标值，非实测**，已删

**技术指标**：
- 核心代码：560 行（enhanced_knowledge_retrieval.py）
- 集成代码：183 行（集成到主 Pipeline）
- CodeAgent：450 行（自动代码生成 Agent）
- 总计：1,867 行

>  原文「性能提升」列出的 准确率 88%→95% / 召回率 88%→95% /
> 成本节省 64% / 缓存命中率 45%，**全部属废弃口径**，已整段删除。
> **可信的评测口径见上文「性能与评测口径」表**（e2e_20 / golden 60 /
> 意图 150 题 L1≈72%），引用时**必须连题集规模一起说**。

---

## ✨ 核心特性

###  Agentic RAG（v2.1 核心创新）

**动态工具路由**：Agent 根据查询类型自动选择最佳检索策略
```python
from src.retrieval.agentic_tools import create_toolbox
from src.retrieval.agent_router import RuleBasedRouter, AgenticRetriever

# 4 种检索工具
toolbox = create_toolbox(hybrid_retriever)
# 工具1：精确查询（Exact Match Tool）- 查特定版本号/订单号
# 工具2：向量搜索（Vector Search Tool）- 语义检索
# 工具3：图检索（Graph RAG Tool）- 知识图谱（预留接口）
# 工具4：网络搜索（Web Search Tool）- 实时信息

# 智能路由器（规则 or LLM）
router = RuleBasedRouter(default_tool="vector_search")
retriever = AgenticRetriever(toolbox, router)

# Agent 自主决策
results = retriever.retrieve("LangChain 最新版本是多少？")
# → 路由到 Web Search Tool 或 GitHub API
```

**核心优势**：
-  纯 KB 查询（概念、代码示例）：Vector Search
-  实时信息（最新版本、Issue 状态）：GitHub API / Web Search
-  混合场景（既要文档又要实时信息）：多工具组合

###  向量数据库支持

| 数据库 | 状态 | 说明 |
|--------|------|------|
| **Qdrant** |  **当前默认** | 生产后端（稠密 + 稀疏向量） |
| **ChromaDB** |  早期后端 | 历史使用；HNSW 索引曾累计损坏 **5–6 次**，故迁至 Qdrant |
| **FAISS** |  预留 | `src/config.py` 有配置项，`src/retrieval/` 下**无实现类** |
| **LanceDB** |  预留 | 同上，**未实测** |
| **pgvector** |  预留 | 同上，**未实测** |

>  **旧版此表列有写入速度**（Chroma 673 / Qdrant 2,035 / FAISS 1,709K /
> LanceDB 40K / pgvector 354 docs/s）及一套「FAISS 热缓存：LanceDB 冷数据」
> 的**分层存储方案**（号称内存降低 90%、28ms 查询），**这些均已删除**：
> 它们是早期孤立实验的数字，**与当前仓库状态对不上**（LanceDB/pgvector
> 没有实现类，谈不上分层存储）。
> 选择 Qdrant 的真实原因见 `docs/审计真相表_P0.md`：ChromaDB 在
> 本项目使用强度下**反复出现 HNSW 索引损坏**。

###  两阶段检索（混合召回 + 精排）

**阶段 1：混合召回**
```python
from src.retrieval.hybrid import HybridRetriever

# BM25（关键词）+ Vector（语义） + RRF 融合
retriever = HybridRetriever(indexer)
docs = retriever.retrieve(query, k=20)  # 召回 20 个候选
```

**阶段 2：精排（Reranker）**
```python
from src.retrieval.reranker import Reranker

# Cross-Encoder 精排（BGE cross-encoder；API 优先，CPU 降级）
reranker = Reranker()
final_docs = reranker.rerank(query, docs, top_k=5)  # 精排到 Top-5
```

>  **原示例写的 `CrossEncoderReranker` 在本仓不存在**，
> `src/retrieval/reranker.py` 只导出 `Reranker` 类
> （`grep -rn "CrossEncoderReranker" src/`：0 命中），照抄必然 ImportError。
>
>  原有「效果对比」列的 78% / 88% / 92% 三档准确率**属废弃口径**，已删。
> 当前可证明口径见上文「性能与评测口径」表。

###  Self-RAG 自我反思

**9 节点 LangGraph 状态机**：
```
Query Analysis → Retrieval → Doc Grading → (路由)
    ├─ 需人工审核 → Human Review（节点前暂停，恢复后走评分路由）
    ├─ 无相关文档且 retry_count<1 → Query Rewrite → Retrieval
    ├─ 无相关文档且改写已耗尽 → Web Search → Generation
    └─ 相关文档命中 → Generation → Fact Checking
                                      ├─ regenerate 回边 → Generation
                                      └─ check_conflicts → Conflict Detection → END
```

**核心机制**：
1. **Corrective RAG**：文档评分不相关：改写查询重试：Web 搜索兜底
2. **Self-RAG**：事实校验失败：重新生成：冲突检测
3. **幻觉检测**：答案包含检索上下文没有的信息：触发兜底

>  **原「实测效果」三行已删除**，均属废弃口径：
> 「幻觉率 **8%**（12/150）」「幻觉检测准确率 **92%**（11/12）」
> 「自动纠错成功率 **82%**」。
>
> **为什么不给替代数字**：幻觉**不可归零、只能管理**，且本项目**未做过
> 同批次的幻觉率复测**，给出任何比率都是无据的。**讲机制即可**：
> 无证据拒答 + 生成后逐句事实校验 + 冲突检测。**底层配置回环默认关闭，主图校验失败仍允许一次质量兜底重生成**
> （非无知识拒答且 `regenerate_count<1`，见 `src/pipeline/build.py`）。

###  GPU 加速检索

>  **原文的示例命令跑不通**：`src/retrieval/gpu_accelerator.py`
> **在本仓不存在**（`ls src/retrieval/ | grep gpu`：无结果），
> 照抄必然报 FileNotFoundError。原写的「66x 提速 / 80：5,280 docs/s」
> 也无本仓测量支撑，已删。
>
> **实际的 GPU 使用情况**：本地构建知识库时使用 RTX 4060 Laptop（8GB）
> 做批量嵌入加速，但**该路径不在 `src/` 内**，属构建脚本层，
> 且受显存约束（7B 模型下必须关闭 Reranker，否则互相驱逐）。

---

##  系统架构

### 9 节点 Pipeline 流程图

```mermaid
graph TD
    Start([用户查询]) --> A[analyze_query]
    A --> B[retrieve]
    B --> C[grade_docs]
    C --> D{评分后路由}
    D -->|need_human_review| M[human_review<br/>进入前暂停]
    D -->|正常分流| R{检索路由}
    M --> R
    R -->|有相关文档| E[generate]
    R -->|无相关且 retry_count 小于 1| F[rewrite_query]
    F --> B
    R -->|Web 决策或改写耗尽| G[web_search]
    G --> E
    E --> H[fact_check]
    H --> I{校验后路由}
    I -->|配置回环或首次失败质量兜底| E
    I -->|通过、拒答或达到上限| J[check_conflicts]
    J --> End([END / 输出结果])

    style A fill:#e1f5ff
    style E fill:#fff4e1
    style H fill:#ffe1e1
    style J fill:#e1ffe1
    style F fill:#f0f0f0
    style G fill:#f0f0f0
    style M fill:#f5e1ff
```

**Corrective RAG 纠错循环**：检索评分后无相关文档且 `retry_count<1` 时改写，再检索；否则转 Web 兜底。当前路由硬编码允许一次改写。

**Self-RAG 生成回环**：`fact_check` 通过回边重新进入 `generate`，没有独立 Regenerate 节点。底层配置回环默认关闭、`SELF_RAG_MAX_REGENERATE` 默认 1；主图另保留非无知识拒答的首次校验失败兜底。

---

### Agentic RAG工具路由图

```mermaid
graph LR
    Q([查询]) --> R[Agent Router<br/>智能路由]
    R --> S{决策逻辑}

    S -->|精确查询<br/>版本号/订单号| T1[Exact Match Tool<br/>精确匹配]
    S -->|语义查询<br/>概念/原理| T2[Vector Search Tool<br/>向量检索]
    S -->|关系查询<br/>依赖/对比| T3[Graph Search Tool<br/>图检索]
    S -->|实时查询<br/>最新信息| T4[Web Search Tool<br/>网络搜索]

    T1 --> U[Result Aggregation<br/>结果汇总]
    T2 --> U
    T3 --> U
    T4 --> U

    U --> V{质量评估}
    V -->|达标| W([返回结果])
    V -->|不达标| R

    style R fill:#e1f5ff
    style T1 fill:#fff4e1
    style T2 fill:#fff4e1
    style T3 fill:#fff4e1
    style T4 fill:#fff4e1
    style V fill:#ffe1e1
```

**ReAct循环**：Reasoning（选择工具）：Acting（执行）：Observation（评估）：Reflection（决定继续或结束）

---

### LangGraph 状态机代码（src/pipeline/build.py）

```python
from langgraph.graph import StateGraph

# 9 节点 Pipeline（对齐 src/pipeline/build.py:757）
graph = StateGraph(RAGState)

# 节点定义
graph.add_node("analyze_query", node_analyze_query)     # 查询分析
graph.add_node("retrieve", node_retrieve)              # 检索
graph.add_node("grade_docs", node_grade_docs)          # 文档评分
graph.add_node("rewrite_query", node_rewrite_query)    # 查询改写（纠错重检）
graph.add_node("web_search", node_web_search)          # Web 兜底
graph.add_node("generate", node_generate)              # 生成答案
graph.add_node("fact_check", node_fact_check)          # 事实校验
graph.add_node("check_conflicts", node_check_conflicts) # 冲突检测
graph.add_node("human_review", node_human_review)      # 人工介入（可选）

# 条件路由（Corrective RAG + Self-RAG）
graph.add_conditional_edges("grade_docs", route_after_grading)
graph.add_conditional_edges("fact_check", route_after_fact_check)

# 编译
app = graph.compile(checkpointer=InMemorySaver())
```

### 目录结构

```
deep-rag/
├── src/                          # 源码（2026-12-28 磁盘快照：109 个 .py / 30,509 物理行）
│   ├── retrieval/                # 检索模块（31 个文件，递归）
│   │   ├── agentic_tools.py      # 4 种检索工具
│   │   ├── agent_router.py       # 动态路由器
│   │   ├── hybrid.py             # 混合检索（BM25 + Vector + RRF）
│   │   ├── reranker.py           # Cross-Encoder 精排
│   │   ├── qdrant_retriever.py   # Qdrant 集成
│   │   ├── hybrid_retriever.py   # 并行版 ParallelHybridRetriever
│   │   └── web_fallback.py       # Web 兜底（无 Key 时 is_mock）
│   ├── agents/                   # analyze / grade / generate / fact_check ...
│   ├── evaluation/               # 离线启发式四指标（非官方 ragas 包）
│   │   └── ragas_evaluator.py
│   ├── reliability/              # 延迟守卫 latency_guard.py（degrade 死模块已移出）
│   ├── security/                 # api_auth / rate_limiter / input_guard / audit
│   ├── tools/mcp_server.py       # MCP 主实现（git 首现 2026-05-28）
│   ├── graph.py                  # 状态机转发层（实现见 pipeline/build.py）
│   └── config.py                 # 配置 / Self-RAG 开关
├── app.py                        # Streamlit 主入口
├── start_mcp_server.py           # MCP 启动入口
├── scripts/api.py                # FastAPI
├── scripts/mcp_server.py         # LEGACY MCP
├── evaluation/e2e_20.json        # 20 题主路径回归
├── tests/
└── README.md
```

> `src/security/` 含 `api_auth` / `rate_limiter` / `input_guard` / `audit` 四模块，**且已接在主链路上**（`app.py` / `scripts/api.py` / `src/tools/mcp_server.py` 均有 import）。
>
>  原 `src/reliability/degrade.py` 已于 `d186446` 移出 `src/` 归档。真正生效的熔断逻辑在 `src/llm/model_router.py`，且受 `ENABLE_MODEL_ROUTING` 门控（**默认 false**）。详见 `docs/审计真相表_P0.md`。
>
> GPU 加速和分层存储为实验性功能，非默认集成。

---

##  快速开始

### 在线 Demo

- **展示网站**: [https://alelasi.github.io/deep-rag/](https://alelasi.github.io/deep-rag/)（免登录直开，`HTTP 200`）
- **在线 API / 问答台**: [https://deep-rag-api.onrender.com/health](https://deep-rag-api.onrender.com/health)（Render Free 实例，`/health` 实测 `HTTP 200`；默认 `multidisc_lite_m3` 量化精简库，冷启可能有延迟）
- **源码仓库**: [https://github.com/Alelasi/deep-rag](https://github.com/Alelasi/deep-rag)

### 安装依赖

```bash
# 1. 克隆仓库
git clone https://github.com/Alelasi/deep-rag.git
cd deep-rag

# 2. 安装依赖（推荐使用 Python 3.11+）
pip install -e ".[llm,api,ui,qdrant]"
pip install langchain-openai langchain-ollama psutil

# 3. 配置环境变量
cp .env.example .env
# 智谱示例：LLM_BACKEND=zhipu, LLM_MODEL=glm-4.5-flash, ZHIPU_API_KEY=your-key
# 本地 Ollama：LLM_BACKEND=ollama；配置回环：ENABLE_SELF_RAG_LOOP=true
# 免费资格、余额与限流以所选账户和模型实测为准，不保证零成本或始终可用
# auto 依次检查 anthropic / zhipu / openrouter / openai，再判断本地后端
# 运行时兜底按后端区分：智谱只轮换智谱模型，Cerebras 显式后端另包跨厂商链
# get_llm_with_fallback 的跨后端回退处理构建失败，不等于所有调用均有运行时跨厂商兜底
```

### 启动向量库（Qdrant）

`bin/` 与 `qdrant_storage/` 都在 `.gitignore` 里，**clone 下来没有向量库**，需自己起一个：

```bash
# 方式 A：Docker（推荐；服务端模式允许多客户端并发）
# 挂载路径用 Windows 形式的绝对路径（Docker Desktop on Windows 不认 $(pwd)）
docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
  -v "C:/your/path/deep-rag/qdrant_storage:/qdrant/storage" \
  qdrant/qdrant:v1.12.0

# 方式 B：官方二进制（无 Docker 时）
# 从 github.com/qdrant/qdrant/releases 取对应平台的可执行文件放进 bin/，然后：
#   cmd:  set QDRANT__STORAGE__STORAGE_PATH=%cd%\qdrant_storage && bin\qdrant.exe

# 验证（能看到 collections 列表即为就绪）
curl http://127.0.0.1:6333/collections
```

库起好后把文档索引进去（`--status` 可先看各库点数，`--dry-run` 只列清单不写库）：

```bash
python scripts/build_all_projects_qdrant.py --status
python scripts/build_all_projects_qdrant.py --mode server --project work --dry-run
python scripts/build_all_projects_qdrant.py --mode server --project work
```

> ⚠️ **别拿 `--mode local` 跟已起的服务并存**：local 模式在**进程内**独占数据目录，
> 同一目录并发写可能损坏数据。日常一律用 server 模式。
>
> 空库直接提问会**拒答**，那是"无证据不答"的拒答机制在生效，不是故障。

### 运行演示

**方式 1：Streamlit Web UI**
```bash
streamlit run app.py --server.port 8501
```
访问 `http://localhost:8501`

**方式 2：FastAPI 接口**
```bash
python scripts/api.py
```
访问 `http://localhost:8000/docs`

**方式 3：MCP 协议**
```bash
python start_mcp_server.py
# 或：python -m src.tools.mcp_server
```
配置到 Claude Desktop 的 `claude_desktop_config.json`

---

##  测试

### 运行全部测试

```bash
# Self-RAG 路由 + 中文 Relevancy
pytest tests/test_self_rag_route.py -v

# 全量（部分依赖外部服务，以实际输出为准，勿写死 100% 覆盖）
pytest tests/ -v --tb=short

# 20 题主路径 E2E
python evaluation/run_e2e_20.py --out evaluation/reports/e2e_20_latest.json
```

### 测试覆盖率

```bash
pytest tests/ --cov=src --cov-report=html
# 查看报告：open htmlcov/index.html
```

**测试统计（诚实口径）**：
- 用例数量随仓库演进变化，以最新 `pytest` 输出为准
- 历史「100% 覆盖 / 113 全过」**未与当前代码绑定**
- 优先保证 `test_self_rag_route` 与可运行 demo

---

##  性能对比

>  **本章原有两个数字表，已整体删除**：
>
> 1. **向量数据库写入速度表**（FAISS 1,709,372 / LanceDB 40,391 /
>    Qdrant 2,035 / ChromaDB 673 / pgvector 354 docs/s），
>    其中 **LanceDB、FAISS、pgvector 在本仓是预留后端、未实测**，
>    拿它们的速度做横向对比会让读者以为项目真的用了这些库。
> 2. **检索准确率表**（78% / 88% / 92%），**废弃口径**，且未与最新
>    pytest / e2e 绑定。
>
> **当前可引用的评测口径**（详见上文「性能与评测口径」表）：
>
> | 项 | 口径 |
> |----|------|
> | 端到端主路径回归 | `evaluation/run_e2e_20.py`，**20 题**，离线启发式 |
> | Golden 集 | `evaluation/golden_test_set.json`，**60** 条 |
> | 意图专项 | **150** 题，L1≈**72%** |
> | 端到端延迟 | **中位数 1.25s（19 非拒答样本；全 20 题 1.24s） / 慢题 60–122s**（20 题实测，双峰，7/20） |
>
> 引用任何一项都**必须连题集规模与测量方式一起说**。

---

##  项目创新点

### 技术创新与工程重点

1. **Agentic RAG 动态路由**：将 Agent 决策机制引入 RAG 检索，根据查询类型动态选择工具（纯 KB 查询 vs 实时信息 vs 混合场景）
2. **两阶段混合检索**：BM25 + 向量检索 + RRF 融合 + **Cross-Encoder 精排（BGE）**
3. **Self-RAG 自我反思**：文档评分 + 事实校验 + 冲突检测（配置回环默认关闭；主图校验失败仍可重生成一次）
4. **工程化治理**：ChromaDB HNSW 索引累计损坏 5–6 次后，改用 **Qdrant** 并确立
   「仅 HttpClient 服务器模式」红线（详见本文件《Chroma 红线》与 `docs/审计真相表_P0.md`）

### 工程化亮点

- **测试结构**：`2026-12-28` 核查为 **62 个测试文件 / 679 个 AST 测试函数**（`pytest -m L1` 离线单测实测 **618 passed, 2 skipped**；安全与守卫 3 套件 **90/90**）。早期 `2026-12-13` L2/L3 补测记录留档于 `docs/审计真相表_P0.md`。
- **云端扩库流水线**（`8fd27d1` 新增）：`scripts/export_tier_b_corpus.py` 导出档 B 去重语料包（`.jsonl.gz`），支持 `.github/workflows/cloud-reindex.yml`（Cloudflare 免费额每日自动续跑）与 `scripts/kaggle_reindex_tier_b.py`（Kaggle `T4×2` 全精度批算直传 Qdrant）两条离线扩库路线；`scripts/reindex_fts5_ab.py` 支持本地试跑、通道探针与断点续传。
-  **全量通过/失败数待重测**：既有记录「427 通过 / 17 失败 / 36 跳过 / 1 错误」
  测于 **2026-09-21**，此后 **2026-09-24 修正了 24 个用例的判据**
  （此前它们「无断言 + return 值」，pytest 丢弃返回值：怎么跑都报通过）。
  判据接上后，本机实测 `tests/test_app_features.py` 为 **7 通过 / 4 失败**
  （失败的 4 个都依赖 Qdrant / LLM，属环境依赖）。
  **在全量重测完成前，427 这个数不再代表当前代码**（2026-09-24 已补全 24 个空判据用例的真实断言）。
- **2026-12-10 离线筛选结果**：`pytest -m "not requires_internet and not L2 and not L3 and not ui"` 得 **335 passed / 18 skipped / 0 failures / 0 errors**，共 353 例、50.015 秒。JUnit suite timestamp 为 16:06:01+08:00，工件 `temp/_cruise1550_l1.xml`。18 个跳过含环境依赖 13 个、硬编码演示模拟 5 个；此筛选与 `-m L1` 不同，不能称全量已通过。
- **历史 L1 离线层口径**：`python -m pytest -m L1` 实测 **328 passed / 4 skipped / 188 deselected**（2026-11-22 禁网哨兵启用，exit=0，证据见 [style_audit_2026-11-22](docs/style_audit_2026-11-22.md)）。此为 L1 子集口径；L2/L3（188 个）依赖外部服务，全量套件重测仍待做。
-  **安全**：沙箱隔离 + Prompt 注入防护 + 审计日志
-  **多种接入方式**：FastAPI / MCP / Streamlit
- **评测分工**：意图专项 150 题、golden 60 题、主路径 20 题；离线启发式四指标与 `metrics.py` 分层加权评分分别报告，官方 ragas 轨道未接入

---

##  相关项目

> **2026-09-29 更正**：本节此前列有若干关联项目（部分未公开，且**非本人所写**）。
> 在 README 里宣称他人项目易造成误解，**已整节移除**。
>
> 本 README 只声明本仓库自身的状态与实测口径。

---

##  贡献指南

欢迎贡献！请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)

---

##  许可证

MIT License - 详见 [LICENSE](LICENSE)

---

##  参考与出处

核心方法与协议可回溯到公开文献或官方文档；系统指标不引外部文献，一律引内部评测产物（见上方脚注与 [审计真相表_P0](docs/审计真相表_P0.md)）。

- **Self-RAG**（生成阶段自反思）— Asai et al., *Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection*, ICLR 2024 · [arXiv 2310.11511](https://arxiv.org/abs/2310.11511)
- **Corrective RAG**（检索阶段纠错）— Yan et al., *Corrective Retrieval Augmented Generation* · [arXiv 2401.15884](https://arxiv.org/abs/2401.15884)
- **BGE Reranker**（Cross-Encoder 精排）— `BAAI/bge-reranker-v2-m3`（Apache 2.0）· [Hugging Face](https://huggingface.co/BAAI/bge-reranker-v2-m3)
- **RRF 融合排序** — Cormack, Clarke & Büttcher, *Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods*, SIGIR 2009
- **MCP 协议** — [modelcontextprotocol.io](https://modelcontextprotocol.io/)
- **LangGraph**（状态机编排） — [langchain-ai.github.io/langgraph](https://langchain-ai.github.io/langgraph/)
- **LangChain 版本史** — [GitHub Releases](https://github.com/langchain-ai/langchain/releases)

> 以上链接于 2026-11-23 逐一验证：可访问、标题与主张一致。RRF 论文的 ACM 页面受 Cloudflare 拦截，故只列文献信息、不给链接。

---

##  联系方式

- **维护者**：Alelasi
- **联系**：项目问题请提 [GitHub Issues](https://github.com/Alelasi/deep-rag/issues)
- **GitHub**：https://github.com/Alelasi

---

**最后更新**：2026-12-27（同步 GitHub About 描述、展示站多页重构、线上 Demo 实测状态、代码规模与 L1 离线测试快照；历史性能数字保留原测量日期）
