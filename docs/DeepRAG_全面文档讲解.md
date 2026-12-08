# DeepRAG 全面文档讲解

> 这是 deep-rag 项目的**权威讲解**，一份顶三份：既帮你把代码读透，也给你面试能扛追问的讲述脚本。
> 读这份前先记住一条：本项目最被看重的不是"用了什么技术"，而是"数字敢不敢被复现"。所有指标都绑定可复现命令，讲的时候必须连题集规模和测量方式一起说。
> 本文件**取代**已自我标注为禁用的 `DeepRAG_面试完整讲解_简历素材.md`（那篇数字全废、禁止翻阅）。当前口径以 `审计真相表_P0.md` 为准。

两种读法：
- 想读懂代码、知道每个模块在哪 → 直接看**第二章 架构讲解**。
- 想准备面试、被追问不慌 → 直接看**第三章 面试讲述脚本**，重点背 3.1 三分钟版和 3.2 深挖四问。

---

## 一、这项目到底是什么

一句话：一个**Agentic RAG 技术文档问答系统**，专门解决"查 LangChain / LangGraph 官方文档太慢、答案还常常没依据"的痛点。它按问题类型自动选检索策略，检索不到时**主动说"不知道"**，而不是编一个。

为什么会有这个项目：作者自己学 LangChain 时被官方文档折磨。文档分散在 4 个站点（Python 文档、JS 文档、API Reference、GitHub），版本从 0.1 迭代到 0.3，同一个概念要在 4–5 个页面之间拼。查一个问题平均花 10–30 分钟，真正写代码的时间不到一半，而且查到的答案没有出处、不敢信。

项目定位：**本科毕业设计 / 求职作品**。能力版本 v2.9.x，包版本 0.2.9。从 2025.11 起持续迭代，版本从 v0.1（2025.11）走到 v2.9.x（2026.07）。

规模（2026-09-30 实测，引用时请连命令一起说）：
- 交付代码 `src/`：**119 个文件 / 30,812 行**。复现：`find src -name "*.py" ! -name "__init__.py" | wc -l` 与 `find src -name "*.py" -exec cat {} + | wc -l`
- 测试 `tests/`：**45 个文件 / 440 个 test 函数**（要递归数，否则漏掉 `tests/unit/`）
- 全仓含 tests / scripts / evaluation 在内一万七千余行

它能做什么、不能做什么（诚实边界）：
- 能：本地文档问答、按意图选检索工具、混合检索 + 精排、无证据拒答、Web 兜底、带引用的答案、LangFuse 链路追踪。
- 不能（或默认不做的）：Self-RAG 自我反思闭环**默认关闭**（开环省 5–7s）；Agentic 动态路由**默认关闭**；Reranker 精排**默认关闭**；多 Agent 并发不是主链路。这些不是"没做"，是"有实现但默认不走"，讲的时候要带这层限定。

---

## 二、架构讲解（读懂代码看这章）

### 2.1 模块全景与一次问答的路径

deep-rag 的代码按"层"组织，一次问答从入口到最后答案会穿过这些层：

```
入口层   app.py(Streamlit) / scripts/api.py(FastAPI) / start_mcp_server.py(MCP)
  │
LLM 网关层   src/llm/  gateway · model_router · failover · rate_limiter · semantic_cache · prompt_cache
  │
编排层   src/graph.py(薄转发) → src/pipeline/build.py(真节点) → src/pipeline/run.py(入口: query/stream_query)
  │
检索层   src/retrieval/  hybrid · reranker · qdrant_* · agentic_tools · agent_router · web_fallback
  │
智能体/节点层   src/agents/  query_analyzer · doc_grader · generator · fact_checker · conflict_resolver · dual_agent
  │
评测层   src/evaluation/  ragas_evaluator(启发式) · intent_classifier · llm_judge
安全层   src/security/  api_auth · rate_limiter · input_guard · audit   （已接主链）
可观测   src/observability/  tracer · cost_tracker · pii
```

关键认知：`src/graph.py` 是**薄转发层**，真正的节点函数（node_analyze_query、node_retrieve、node_grade_docs …）和图的构建都在 `src/pipeline/build.py`。想改流程逻辑看 `build.py`，别在 `graph.py` 里找实现。

### 2.2 主链路：9 节点 LangGraph 状态机

这是整个系统的骨架，对应 `src/pipeline/build.py` 里的节点和 `build_graph()`。一次标准问答的顺序：

```
1. analyze_query   查询分析
2. retrieve        检索文档（混合召回）
3. grade_docs      文档评分（判断相关性）
   ├─ 有相关文档 → 4
   ├─ 无相关 → rewrite_query → 回到 2（最多 3 次，这是 Corrective RAG 纠错循环）
   └─ 重试耗尽 → web_search(Web 兜底) → 4
4. generate        生成答案（带引用）
5. fact_check      事实校验（逐句比对源文档）
   ├─ 通过 → 6
   └─ 失败 → regenerate → 回到 4（最多 2 次，这是 Self-RAG 反思循环，默认关闭）
6. check_conflicts 冲突检测
7. human_review    人工介入（可选）
8. final_answer    最终答案
```

两个循环是面试高频点：
- **Corrective RAG 循环**：文档评分不相关 → 改写查询 → 重新检索，最多 3 次。解决"问法刁钻导致召回失败"。
- **Self-RAG 反思循环**：事实校验失败 → 重新生成 → 再校验，最多 2 次。**默认关闭**（`ENABLE_SELF_RAG_LOOP=false`），开着会多花 5–7s。

状态机用 `graph.compile(checkpointer=InMemorySaver())` 编译，带条件边（`route_after_grading` / `route_after_fact_check`），支持断点重入。

### 2.3 检索子系统（两阶段）

检索是本项目技术含量最高的部分，分"混合召回"和"精排"两段。

**阶段 1：混合召回** —— `src/retrieval/hybrid.py` 的 `HybridRetriever(indexer)`
- BM25（关键词匹配）+ Vector（语义向量）+ RRF 融合排序，一次召回 top_k=15 个候选。
- 三个可调参数（都在 `src/config.py`，默认值）：`RRF_K=60`（排名平滑常数）、`HYBRID_BM25_WEIGHT=0.4`、`HYBRID_VECTOR_WEIGHT=0.6`。
- 还支持 HyDE（假设答案检索）：用查询先生成假设答案，再拿假设答案去向量检索，`HYDE_TOP_K=10`。

**阶段 2：精排** —— `src/retrieval/reranker.py` 的 `Reranker` 类
- 用 Cross-Encoder 对候选重排，从 15 → 8 → 5（`RERANK_INPUT_K=8`、`RERANK_TOP_K=5`）。
- **三模式自动降级**：有 `SILICONFLOW_API_KEY` 走 API（SiliconCloud `bge-reranker-v2-m3`，~200ms，不占本地显存）→ 否则本地 CPU 加载 `bge-reranker-base`（~500ms–1s）→ 都不行就 `none` 跳过原样截断。
- **关键事实**：`ENABLE_RERANKER` 默认 **false（关）**。也就是说默认链路里精排是不生效的，召回靠 BM25+Vector+RRF 直接出 top-k。这一点面试必考（见 3.2 第二问）。
- 注意类名是 `Reranker`，**不是** `CrossEncoderReranker`（后者全仓不存在，照抄会 ImportError）。

**Embedding / 向量库 / 索引**
- Embedding 默认 precise 模式 → `BAAI/bge-base-zh-v1.5`（768 维）；fast 模式 → `bge-small-zh-v1.5`（512 维）。维度映射见 `config.py` 的 `EMBEDDING_DIM_MAP`。
- 向量库：**Qdrant 是当前默认后端**（稠密 + 稀疏向量）。ChromaDB 是早期后端，因本项目使用强度下 HNSW 索引累计损坏 5–6 次，已迁 Qdrant。FAISS / LanceDB / pgvector 在 `config.py` 有配置项但 `src/retrieval/` 下**无实现类**，属预留。
- 索引构建：`CHUNK_SIZE=500`、`CHUNK_OVERLAP=50`、`INDEX_BATCH_SIZE=100`、`INDEX_MAX_WORKERS=4`。增量索引默认不清已删向量（`INDEX_PRUNE_DELETED=false`），防误删老库。

### 2.4 Agentic 路由（动态工具选择）

`src/retrieval/agentic_tools.py` + `src/retrieval/agent_router.py` 实现"按查询类型选工具"：
- 4 种工具：Exact Match（查版本号/订单号）、Vector Search（语义）、Graph Search（知识图谱，**预留接口，未实装**）、Web Search（实时信息）。
- 路由器两种：`RuleBasedRouter`（零延迟规则）和 `LLMRouter`（LLM 智能决策）。
- **关键事实**：`ENABLE_AGENTIC_RAG` 默认 **false（关）**。另外还有 ReAct Agent 循环（`src/rag/react.py`）和原生 Function Calling 模式（`src/rag/function_calling.py`），由 `RETRIEVAL_MODE` 切换，当前默认 `enhanced`（增强检索：拒识 + 多路推理 + 重排）。

### 2.5 生成与校验

- 生成 `src/agents/generator.py`：送进 prompt 的文档数 `GEN_CONTEXT_DOC_K=2`、压缩到 `GEN_CONTEXT_MAX_TOKENS=400`；引用识别 `CITATION_MODE=hybrid`（既认 `[n]` 标记也认文件名）。
- 事实校验 `src/agents/fact_checker.py`：算出幻觉分，低于 `SELF_RAG_MIN_HALLUCINATION=0.5` 判不可信 → 触发 regenerate。
- 辅助：`conflict_resolver`（冲突检测）、`citation_validator` / `citation_extractor`（引用校验）。
- `dual_agent.py` 的**双 Agent 精准模式是真实实现**，`src/pipeline/run.py:748` 和 `:892` 真有调用（作为可选精准路径，非默认主链）。可放心讲，但要点明"是增强路径、不是默认链路"。

### 2.6 配置开关一览（面试常考，全部来自 config.py 默认值）

| 开关 | 默认值 | 含义 |
|------|--------|------|
| `ENABLE_HYBRID_SEARCH` | **true** | BM25+向量混合召回，主链路默认开 |
| `ENABLE_RERANKER` | **false** | Cross-Encoder 精排，默认关（开了才生效） |
| `ENABLE_AGENTIC_RAG` | **false** | 动态工具路由，默认关 |
| `ENABLE_WEB_FALLBACK` | **true** | 检索失败走 Web 兜底，默认开 |
| `ENABLE_GRAPH_SEARCH` | **false** | 知识图谱检索，预留未实装 |
| `ENABLE_SELF_RAG_LOOP` | **false** | Self-RAG 反思闭环，默认关（开环省 5–7s） |
| `USE_LLM_PIPELINE_NODES` | **false** | 节点用规则离线版（零 Key 可跑）；true 才用 LLM 版 |
| `RETRIEVAL_MODE` | **enhanced** | 检索模式：enhanced/agentic/hybrid/agentic_react/function_calling |
| `ENABLE_MODEL_ROUTING` | **false** | 多候选 + 熔断路由，默认关（真实熔断在 model_router，受此门控） |
| `ENABLE_SEMANTIC_CACHE` | **false** | 语义缓存，默认关（Redis 后端是 stub，未接入） |

记这组默认值就够应付"为什么默认这样配"的追问：**默认优先"零 Key 能跑 + 低延迟"**，精排、Agentic、Self-RAG 闭环这些重活都默认关，需要质量时再开。

### 2.7 评测体系

讲评测必须连题集规模一起说，否则就是空话：
- **e2e_20**：20 题主路径回归，命令 `python evaluation/run_e2e_20.py`，**需先起向量库并建索引**（裸跑无库实测 1/20）。
- **golden 60**：`evaluation/golden_test_set.json`，60 条。
- **意图专项**：150 题，意图分类 L1≈**72%**（注意：这只是意图分类准确率，**不是**系统准确率 95%）。
- **四指标**：Answer Relevancy / Context Precision / Recall / Faithfulness，来自 `src/evaluation/ragas_evaluator.py`，是**离线启发式**（中文 jieba/bigram），**不是**官方 `ragas` 包。
- 端到端延迟：**中位数 1.2s / 慢题 60–122s**（双峰分布，本地 7B 链路），不是单一值。

### 2.8 已接主链 vs 有文件未接主链（诚实边界，最容易翻车）

这部分是项目诚实度的最高频翻车点，讲之前先定性：

**已接主链（可当"系统能力"讲）：**
- 安全四模块 `src/security/`（api_auth / rate_limiter / input_guard / audit）—— `app.py` / `scripts/api.py` / `src/tools/mcp_server.py` 都有 import。
- LLM 网关、混合检索、LangGraph 编排、评测。

**有实现文件、但未接主链（必须带限定讲，别讲成"已在跑"）：**
- **A2A 协议**（`src/agents/a2a_protocol.py` 等）：文件存在，主链无任何引用。讲法："写了 A2A 实现文件，没接进主链路"。
- **知识图谱 Graph Search**：`ENABLE_GRAPH_SEARCH=false`，预留接口未实装。
- **语义缓存**：`ENABLE_SEMANTIC_CACHE=false`，Redis 后端是 stub，从未接入。
- **reliability/CircuitBreaker**（`src/reliability/degrade.py`）：模块存在但**无人 import**；真正的熔断逻辑在 `src/llm/model_router.py`，且受 `ENABLE_MODEL_ROUTING`（默认 false）门控。

一句话原则：**有代码 ≠ 在跑**。被追问"这个在你问答流程里什么时候触发"答不上来的，就是没接主链的，老实说"有实现、没接链"。

---

## 三、面试讲述脚本（扛追问看这章）

### 3.1 三分钟版（背这条主线）

> "我做的是一个 Agentic RAG 技术文档问答系统，毕设，主要解决查 LangChain 文档慢、答案没依据的问题。
>
> 链路分三段。前面是检索：BM25 关键词 + 向量语义双路召回，RRF 融合，默认链路里 Reranker 精排是关的。中间是 LangGraph 状态机编排，带条件边和 checkpoint：检索不达标会改写查询重试（Corrective RAG），再不行走 Web 兜底；生成带引用，无证据就拒答。后面是校验：事实校验逐句比对源文档，不过就 regenerate。
>
> 工程上两件事我比较得意：一是评测做成固定题集回归（e2e_20 主路径 20 题、golden 60、意图 150 题 L1≈72%，这些数字都绑可复现命令）；二是诚实——很多模块（Reranker、Agentic 路由、Self-RAG 闭环）我默认关着换低延迟，有实现但讲清没接主链，不吹。
>
> 规模：`src/` 119 个文件、三万行出头，测试 440 个函数。延迟中位数 1.2s，慢题 60–122s，这是本地 7B 的已知短板，我主动暴露。"

这条主线的要点：用"三段式"把架构讲顺，顺手把诚实口径亮出来，比背一堆准确率数字更加分。

### 3.2 深挖四问（带项目实例，对应四象限行动索引的 PM 讲述脚本）

**问一：为什么 RAG 不微调？**

要点：RAG 要解决的不是"模型能力不够"，是"知识不在模型里、在文档里"。本项目场景是 LangChain 文档，版本 0.1→0.3 迭代快，知识随时变。

- 微调改的是模型权重里的"能力/风格/表达"，改不了"某份最新文档里的事实"。知识外置到向量库后，更新只需重建索引（`scripts/build_all_projects_qdrant.py`），不动权重、不重训、无灾难性遗忘。
- 微调适合"固定领域的表达和格式"（比如固定模板抽取），不适合"易变的事实型知识库问答"。
- 权衡：RAG 多一次检索延迟、质量依赖向量库和分块；换来的好处是可更新、可溯源（每个答案带引用）、可拒答（没检索到就直说）。这个项目里"可拒答、不编"比"快"更重要。

**问二：命中率不够，先动哪？**

先定位掉在哪一环（召回 / 排序 / 生成），别盲调。第一杠杆按优先级：

1. **开 Reranker**：默认 `ENABLE_RERANKER=false`，精排是关的。打开它（BGE cross-encoder，API 优先 ~200ms）直接提升 top-k 相关性，这是最先动的，因为成本最低、收益最直接。
2. **调混合权重**：`HYBRID_BM25_WEIGHT=0.4` / `HYBRID_VECTOR_WEIGHT=0.6` / `RRF_K=60`。遇到"关键词型问题"召回差，调高 BM25 权重；纯语义问题调高 vector 权重。
3. **分块参数**：`CHUNK_SIZE=500` / `OVERLAP=50`。块太大噪声多、块太小丢上下文，先用 golden 60 看命中再调。
4. **漏斗宽度**：`RETRIEVE_TOP_K=15` → `RERANK_INPUT_K=8` → `RERANK_TOP_K=5`。漏斗太窄会漏，先放宽召回量看是否回来。
5. **Embedding 模型**：precise（`bge-base-zh` 768 维）vs fast（`bge-small` 512 维），质量敏感场景换 precise。
- 用 e2e_20 + golden 60 量化定位，哪一环掉分就动哪一环，不能凭感觉全开。

**问三：bad case 怎么归因？**

分三类，对症不同：
- 检索不到（recall 问题）：query 太刁或分块不对，doc_grader 评分低。
- 检索到但排错（ranking 问题）：Reranker 没开或权重偏，top-5 里对的被压下去。
- 检索对但答错（generation / 幻觉）：fact_checker 算出的幻觉分高（`SELF_RAG_MIN_HALLUCINATION=0.5` 阈值），或 citation_validator 报告孤儿断言多（答案里的事实源文档没有）。

归因工具链：
- LangFuse 链路追踪 5 个核心节点（查询分析 / 检索 / 评分 / 生成 / 校验），看每步延迟和 token，定位是哪一节点掉的。
- 评测四指标（Answer Relevancy / Context Precision / Recall / Faithfulness，启发式 jieba/bigram）量化是召回还是忠实度的问题。
- 每个 bad case 归到具体配置项（权重 / 分块 / reranker / prompt 模板），改完加进 e2e_20 或 golden 60 当回归，防止同一个坑再犯。

**问四：多 Agent 何时是过度设计？**

本项目的**主链路是单图状态机（9 节点 LangGraph），不是多 Agent 并发**。多 Agent 是"增强"不是"必需"：
- 真正用上多 Agent 的地方是双 Agent 精准模式（`dual_agent.py`，`run.py` 真有调用，作为可选精准路径）——它做的是两个 Agent 并行出答案、交叉矛盾检测、再仲裁，只在"需要多视角验证、怕单路幻觉"时才值得。
- A2A 协议我有实现文件但**没接主链**，因为它在这个场景里没有非接不可的理由。
- 过度设计的信号：Agent 之间只传最终结果、没有真正的信息互补；Orchestrator 成了瓶颈；延迟翻倍但质量没显著提升。
- 原则：单 Agent + 工具调用（Function Calling / MCP）能解决，就别上多 Agent。多 Agent 适合"子任务异构、需要并行独立推理、且结果要交叉验证"的场景——本项目的精准模式算一个，但默认主链路不需要。

### 3.3 数字怎么讲（防翻车）

只讲带口径的，下面这些**一律不说**（属废弃口径，无同批次复测支撑）：
- 不说裸 "准确率 95%" → 要说 "e2e_20 主路径回归 0.95（20 题，离线启发式）"。
- 不说 "幻觉率 5%" / "成本 -64%" / "可用性 99.5%" / "覆盖率 100%" → 这些已从仓库清除，只讲机制不讲比率。
- 不说 "响应 <2s" → 要说 "中位数 1.2s / 慢题 60–122s（双峰，本地 7B）"。
- 代码规模说 "src 119 文件 / 30,812 行（2026-09-30 实测）"，别用旧的 "7,600 行"。
- 意图说 "150 题 L1≈72%，是意图分类不是系统准确率"，别让它被听成 "系统 95%"。

被追问具体数字答不上来时，直接说"这个我没在同批次复测过，按机制讲"，比报一个无据数字安全得多。

---

### 3.4 现场演示脚本（诚实版，3 分钟怎么走）

目标：3 分钟内让面试官看到"能问答、有依据、检索不到会拒答"。现有 `演示脚本_deep-rag_3分钟版.md` 已标过期（含 85%/92%/66 倍等废弃数字），**以本段为准**。

准备：演示前必须起好 Qdrant 并建好索引——空库提问会拒答，那是"无证据不答"机制，不是故障，但现场演示要库里有数据才走得动。打开 Streamlit 界面（`streamlit run app.py`）。

流程：
- **0:15 开场**：一句话定位——"Agentic RAG 技术文档问答，解决查 LangChain 文档慢、答案没依据"。
- **1:00 演示1 概念问答**：问"LangChain 是什么 / LCEL 怎么写"，展示答案带引用，展开来源看 top-k 相似度分数。顺带提一句这是 BM25+向量+RRF 混合召回（**默认 Reranker 是关的**，质量模式才开）。
- **1:00 演示2 拒答与纠错**：问一个库里没有的实时问题（如"最新版有什么已知 bug"），展示无证据拒答或 Web 兜底；再演示查询改写重试（Corrective RAG 循环）。这一幕比"答得对"更加分，因为它证明系统"不编"。
- **0:30 演示3 工具路由**（需开 `ENABLE_AGENTIC_RAG=true`）：问"最新版本号是多少"，展示路由到 Web / GitHub 而非只查本地库。
- **0:15 收尾**：点出规模（src 119 文件 / 三万行出头）和诚实短板（延迟中位 1.2s、慢题 60–122s，本地 7B，主动暴露）。

注意：被问"准确率多少"时主动报 "e2e_20 主路径 0.95（20 题，离线启发式）"，别报任何裸百分比。

### 3.5 简历 STAR（毕设怎么写）

- **S 背景**：学 LangChain 时官方文档分散在 4 个站点、版本迭代快，查一个问题平均 10–30 分钟，答案还常常没依据。
- **T 任务**：做一个技术文档问答系统，要求有依据、检索不到会拒答、评测可复现。
- **A 行动**（挑 2–3 个讲，别全列）：
  - 用 LangGraph 把流程编排成 9 节点状态机，带 Corrective RAG（改写重试）和 Web 兜底，无证据主动拒答。
  - 两阶段检索：BM25+向量+RRF 融合召回，Cross-Encoder 精排（默认关，质量模式开）。
  - 评测做成固定题集回归：e2e_20（20 题）、golden 60、意图 150 题 L1≈72%，四指标离线启发式。
  - 诚实工程：默认关掉重活换低延迟；有实现但没接主链的模块（A2A、图谱、语义缓存）讲清边界，不吹。
- **R 结果**（数字都带题集规模）：`src/` 119 文件 / 30,812 行；测试 440 函数；e2e_20 主路径 0.95（20 题，离线启发式）；延迟中位数 1.2s / 慢题 60–122s。

写法注意：写"毕业设计 / 个人项目"，**不写"独立开发"**（禁用词）；每个数字连测量方式一起说，别裸报百分比。

---

## 四、跑起来看效果（快速开始要点）

想亲眼看到系统行为，按这个顺序：

1. 起向量库（Qdrant，Docker 推荐）：
   ```
   docker run -d --name qdrant -p 6333:6333 -p 6334:6334 \
     -v "C:/your/path/deep-rag/qdrant_storage:/qdrant/storage" \
     qdrant/qdrant:v1.12.0
   curl http://127.0.0.1:6333/collections   # 能看到 collections 即为就绪
   ```
2. 建索引：`python scripts/build_all_projects_qdrant.py --status` 先看点数，`--dry-run` 只列清单，确认后跑 `--mode server --project work`。
   - 别用 `--mode local` 跟已起的服务并存（local 进程内独占数据目录，并发写会损坏）。
   - 空库直接提问会**拒答**——那是"无证据不答"机制生效，不是故障。
3. 三种运行方式：Streamlit `streamlit run app.py --server.port 8501`；FastAPI `python scripts/api.py`；MCP `python start_mcp_server.py`。
4. 跑评测：20 题主路径 `python evaluation/run_e2e_20.py --out evaluation/reports/e2e_20_latest.json`。

配置入口都在 `.env`（读 `src/config.py`）。想体验质量模式：设 `ENABLE_RERANKER=true`、`ENABLE_SELF_RAG_LOOP=true`；想看降级：不设 `SILICONFLOW_API_KEY` 时 Reranker 自动走 CPU 本地模式，再不行跳过重排。

---

## 附：关键文件地图（按职责查代码）

| 想看什么 | 去哪 |
|---------|------|
| 主流程编排 / 节点 | `src/pipeline/build.py`、`src/pipeline/run.py`、`src/graph.py`(薄转发) |
| 混合检索 | `src/retrieval/hybrid.py` |
| 精排 | `src/retrieval/reranker.py` |
| 向量库集成 | `src/retrieval/qdrant_*.py`、`src/retrieval/indexer.py` |
| 动态路由 | `src/retrieval/agentic_tools.py`、`src/retrieval/agent_router.py` |
| Web 兜底 | `src/retrieval/web_fallback.py` |
| 查询分析 / 评分 | `src/agents/query_analyzer.py`、`src/agents/doc_grader.py` |
| 生成 / 事实校验 | `src/agents/generator.py`、`src/agents/fact_checker.py` |
| 双 Agent 精准 | `src/agents/dual_agent.py` |
| LLM 网关 / 路由 / 降级 | `src/llm/gateway.py`、`src/llm/model_router.py`、`src/llm/failover.py` |
| 配置与所有默认开关 | `src/config.py` |
| 评测（启发式四指标） | `src/evaluation/ragas_evaluator.py`、`src/evaluation/intent_classifier_v2.py` |
| 安全（已接主链） | `src/security/` |
| 可观测 | `src/observability/tracer.py` |
| 口径真相 | `docs/审计真相表_P0.md` |

*最后更新：2026-10-24。本文件口径以 `审计真相表_P0.md` 与 README「性能与评测口径」表为准；报任何数字请连题集规模与测量命令一起说。*
