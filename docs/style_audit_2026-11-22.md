# 风格 / 注释 / 审查分包 汇总报告（2026-11-22）

本轮按用户要求做四件事：光环词清理、注释率核对、分层测试、生成跨模型审查分包。结论先行，逐项给证据。

## 一、recon 掀翻的三个规格前提

外部规格（智谱清言，基于过期快照）有三处与实盘冲突，全部以实盘为准：

1. **注释率已达标，不需要补 2300 行**。规格信了我上一轮用 `grep '^#'` 测的 7.3%，那是错口径——漏算 docstring。改用 tokenize + AST 脚本（`scripts/measure_comment_coverage.py`）实测：src 28.8%、scripts 25.0%、evaluation 22.3%，整体 **27.0%**，已在健康区 15–25% 上方。低于 10% 的 5 个文件里 4 个是空 `__init__.py`（0 行代码，补注释无意义），第 5 个是测量脚本本身。补 2300 行会制造复述型噪音注释，反而拉低准确率，故不做。
2. **"企业级等 42 文件全清"与"历史文档保留原貌"冲突**。裁决：只清活跃门面（README、evaluation/README.md、docs/index.md 索引标题），docs/ 历史归档保留原貌，仅在索引加过时说明。
3. **"全套测试通过才 commit"物理上达不到**。收集阶段 4 个 error 全是 qdrant 相关，向量库未启动。这个门槛需用户起库后重跑，见第四节。

## 二、T1 光环词清理（完成）

| 文件 | 原句 | 改后 | 依据 |
|---|---|---|---|
| README.md:212 | 生产级LLMOps能力，可观测性+评估+可靠性 | 工程化能力：可观测性（LangFuse追踪+P50/P90/P99）、离线四指标评测、失败降级与重试，均为已实现模块 | 替换为实物证据，无实物则删 |
| evaluation/README.md:149 | 卓越目标（生产级） | 卓越目标（长期目标，当前未达成） | 该节已有"目标值非实测"说明，档位名去掉光环 |
| docs/index.md:121 | 企业级特性完善总结.md（索引标题） | 标题保留（文件名是历史归档不动），描述加"企业级是历史用词、无实物证据，以 README 口径为准" | 历史文档只加说明不改 |

**保留未改的**（非光环词）：`完美主义者`（九型人格专有名词）、`人工智能/智能路由/智能压缩`（技术术语）、`优雅降级`（graceful degradation 标准术语）、evaluation/reports/ 里的逐题回答原文（评测产物，改了就不是真实产物）。破折号 4 处均在历史原有内容，不在本轮新增段落，按"不顺手润色无关内容"不动。

## 三、T2 注释率核对（完成，未补）

测量脚本 `scripts/measure_comment_coverage.py` 落盘，报告 `docs/comment_coverage_2026-11-22.md`。口径：注释率 =（纯注释行 + docstring 行）/（代码行 + 注释行 + docstring 行），空行不计。整体 27.0%，各目录均达标。**本轮未新增任何注释**——目标已达成，强补违反最小增量原则。

## 四、T4 分层测试（L1 部分完成，L2/L3 待用户起库）

| 层 | 内容 | 状态 |
|---|---|---|
| L1 无外部依赖 | 单测、离线四指标、verify_trace.py | 单文件抽检 40 passed；全量跑因混入 qdrant 依赖测试卡住，已中止（见下） |
| L2 依赖 qdrant | 集成测试 | **跳过**：本机无 qdrant 二进制（bin/ 只有空初始化标记）、docker 无响应、6333 端口无服务。4 个 collection error 全是这个原因 |
| L3 依赖 LLM key | agent 全链路 | 未跑：.env 有 key 但需向量库配合 |

全量 `pytest --continue-on-collection-errors` 跑了 7 分钟无输出（卡在需外部服务的测试），已中止，不为凑全绿 skip 或改断言。序列不变：用户起库 → 重跑全套 + agent 测试 → 绿 → commit。

## 五、T5 审查分包（完成）

给读不到本机文件系统的外部模型（智谱清言/其他 window AI）用的带行号源码材料，落盘 `docs/review_packages/`：

- **包 A**（54.7KB）：README.md、evaluation/README.md、METRIC_AUDIT.md、trace_summary
- **包 B1–B7**（60–80KB）：src/ 下 pipeline/retrieval/rerank/generation/router 相关 .py，按 80KB 拆 7 包
- **包 C1–C2**（45–50KB）：evaluation/*.py + verify_trace.py
- 共 10 包 + MANIFEST.md，全部 ≤80KB（已按 CRLF 膨胀留 4% 预算，落盘实测合规）

格式：每文件带 `=== FILE: 路径（行号区间）===` 头，每行 `L<n>: ` 前缀。生成脚本 `scripts/build_review_packages.py`，只读源文件、未改任何源码。**审查完成后整个 `docs/review_packages/` 归档或删除，防孤儿件。**

## 六、待决事项

1. **matt skill**：本机 `.codebuddy/skills/` 下无名为 matt / mattpocock 的独立 skill。mattpocock 只作为 teach-eli5 的引用方法论出现（SKILL.md 提到"融合 mattpocock teach 方法论"）。用户需给准确路径或名字；未给之前按监察 skill 执行审查。
2. **commit**：本轮所有写操作（README/index/evaluation 改动、测量脚本、分包脚本、审查分包）均未 commit。按 hook 红线，git add/commit/push 由用户本人执行。
3. **push 另议**：改动多为文档与脚本，是否影响 Pages 部署路径未验，不顺手推。

## 七、本轮新增文件清单

- `scripts/measure_comment_coverage.py`（注释率测量）
- `scripts/build_review_packages.py`（分包生成）
- `docs/comment_coverage_2026-11-22.md`（测量报告）
- `docs/review_packages/`（10 包 + MANIFEST，临时审查材料，用完归档/删除）
- `docs/style_audit_2026-11-22.md`（本报告）

本轮未改动核心 agent 逻辑与评测逻辑。

---

## 第二轮：对外部审查报告的对账与修复（2026-11-22 下午）

### 体积算账（更正上一轮口误）

上一轮报「分包约 5MB」被问「整个 deep-rag 只有 5MB 吗」。实测更正：

- **整个目录（排除 .venv/.git/cache）：915.13 MB**
- 其中 qdrant_storage 592MB + storage 146MB + 根目录 81MB（含 faiss_hotcache.index 58MB）+ data 48MB + benchmark_chroma 31MB = **约 898MB 是向量库/缓存二进制**，不是代码。
- **真正的「字与代码」**：src 1.09MB + evaluation 1.23MB + docs 1.69MB + scripts 0.85MB + tests 0.34MB ≈ **5.2MB**。上一轮的 5MB 是分包后文本口径，恰好对应这个子集；说成「整个 deep-rag 只有 5MB」是错的。
- 那 898MB 二进制被 .gitignore 排除，不在 git 工作区变更里，commit 不会带上。

### 对账结论（外部审查断言逐条核实，全部属实才动手）

| 断言 | 核实 | 动作 |
|---|---|---|
| README L512 旧规模 55 文件/11450 行 vs L110 的 119/30812 | 属实 | 已改为 119/30812 实测值 |
| README L736 / CLAUDE.md L544 时间戳停在 2026-06-05 | 属实 | 已改为 2026-11-22 |
| README L216 五节点与 trace 六节点对不上 | 属实 | 已改为六节点 route/retrieve/grade/rewrite/generate/verify |
| README L226 降级策略冒号 | 属实 | 已改箭头 |
| CLAUDE.md L165-186 伪精确评分 | 属实 | 已删分数，改定性 + 自测占位 |
| CLAUDE.md L471-499 无源市场数字 | 属实 | 已删，标注无来源，改「用本人实测数据」 |
| docs/index.md L88/138/152/250 摘要回传旧口径 | 属实 | 四条已改为带口径中性描述 |
| docs/test_results_100.md 孤儿报告（总耗时 0.0s） | 属实 | 已加「不作数」横幅 |
| docs/trace_summary L4「LANGfUSE」拼写 | 属实 | 已改 LANGFUSE |
| .venv/Scripts 残留 python.exe + python313.dll | 属实（我本轮错误复制） | 已删除两个残留 |
| 分包漏 34 个 .py | 属实但分类：28 个 temp/ 故意排除、6 个空 __init__.py、1 个本轮新建脚本真漏 | 新建脚本已补 package_X_supplement.md |

### 验证发现（未改代码，记入待决）

- **P1-2/P1-8 mock 过滤未闭合**：`filter_real_web_results` 在 `enhanced_knowledge_retrieval.py` 与 `run_multidim_eval.py` 均未命中，只有 web_fallback 自有 `_is_mock_item`。CHANGELOG 说的修复在 run.py，未覆盖 enhanced 链路。属代码改动，按「不动核心逻辑」约束不擅自改。
- **P1-6 拒答常量未闭合**：`run_e2e_20.py` 无 REFUSE_MARKERS，`ragas_evaluator.py` 有自己的 refuse_words（L82）。两套并存属实。同上，记待决。

### 测试状态

- 全量 pytest：4 个 qdrant collection error 根因是 Anaconda3 的 qdrant_client 空壳包（已用 `pip install --user qdrant-client==1.18.0` 补全，import 恢复）。
- 排除 4 个 server 测试后跑 L1：仍 180 秒超时（exit=124），日志停在早期进度，说明有测试卡在外部依赖（网络/未启动的 qdrant server）。**全套测试「绿」仍未达成**。
- 环境副作用记录：Anaconda3 base 已被 `--user` 补装 qdrant-client 1.18.0（测试用临时手段）；用户目录有 `Ignoring invalid distribution ~orch` 警告（疑似 torch 残骸，非本轮所致）。

### 仍未做的（审查者列出，需用户裁决）

- venv 正规重建（`python -m venv --upgrade` 或按 requirements.lock.txt 重建）——本轮只清了残留，未重建。
- pytest `requires_internet` marker 化 5 个外网测试文件——未做。
- session-digests 移出公开 docs/（含金融台账/投递计划隐私）——未做，需确认 Pages 部署范围。
- 评测学 P2（work_10 allow_refuse、work_12 关键词、multidim 重跑对比、fc 不判定注释）——未做。
- 能力断点表补执行物链接——未做（审查者评价「价值不大」）。

本轮所有改动均为文档/注释/脚本层，核心 agent 逻辑与评测逻辑零改动，git 写操作由用户本人执行。

---

## 第三轮：Qdrant 启动尝试 + 分层测试（2026-11-22 晚）

### 测试分层实际执行

项目已注册 L1/L2/L3/L4 marker（`pyproject.toml` L83 + `tests/conftest.py`），无需新增 `requires_internet`。直接用 `-m L1` 跑纯离线层：

```
python -m pytest -m L1 --tb=no -p no:warnings
→ 328 passed, 4 skipped, 188 deselected in 16.17s   (exit=0)
```

**L1 离线层全绿**。L2/L3（188 个）依赖外部服务，本轮无法达成，原因见下。

### Qdrant 启动：三条路全部物理受阻

用户要求"启动 Qdrant 重跑全套"，recon 结论是本机起不来：

1. **server 模式**：`bin/qdrant.exe` 不存在（只有空的 `.qdrant-initialized` 标记）；Docker Desktop 引擎未启动（named pipe 找不到）；`temp/start_qdrant_local.py` 指向的 exe 也不在。无 server 二进制可起。
2. **local 嵌入式模式**：qdrant-client 1.18 装好后，`QdrantClient(path=...)` 触发 `portalocker.redis` 与 `redis` 包版本冲突（`module 'redis' has no attribute 'client'`）。环境依赖冲突，非代码问题。
3. **pip 安装路径**：Anaconda3 base 的 qdrant_client 原是空壳包（`cannot import QdrantClient`）——这是之前 4 个 collection error 的真正根因，已用 `pip install --user qdrant-client==1.18.0` 补全，import 恢复，但 local 模式仍卡在 portalocker/redis 冲突。

结论：L2/L3 的"绿"在本机当前环境下物理上不可达。诚实记录，不为凑全绿 skip 或改断言。真要跑绿需：下载 qdrant server 二进制（联网+用户授权），或修复 portalocker/redis 依赖冲突（动依赖）。

### trace 节点名纠错（认账）

外部审查自纠一条、经 recon 属实：我上轮把 README L216 改成"六节点 route/rewrite/verify"是错的——那是 `verify_trace.py` 自造的名字。真实节点是 `src/pipeline/build.py` 的 `@trace_node`：`analyze_query / retrieve / grade_docs / generate / fact_check`（五个）。

- README L216 已改回真实五节点。
- `verify_trace.py` 节点名已改为真实五个，重跑覆盖 `docs/trace_summary_2026-11-22.md`（5 行真实节点名）。
- 上轮那份"六节点 trace 已验证"的证据因节点名失真已作废，本轮重跑的是修正版。

### 本轮未处理的审查发现（用户未授权改代码）

外部审查列出 6 个 P0/P1 + 13 个 P2 代码问题（RETRIEVAL_MODE 四模式不可达、similarity 合成、scroll 截断、max_retries 失效、MCP collections 走 Chroma、ReAct 三连、QueryValidator 误伤、2 字母子串误路由、UI 动态加载、.env 语义相反等）。全部属代码改动，按"不动核心 agent 逻辑 + 用户未逐条授权"约束，本轮不擅自修，记入待决清单。**外部审查原文在协作对话存档，未全文入库**；本报告的"对账表"已承载"发现→核实→动作"精华，保持证据链可追。

## 第四轮：marker 化 + 负例测试 + 分包更新（2026-11-22 深夜）

- **requires_internet marker**：外部审查曾建议新增，实盘反驳——项目已有 L1/L2/L3/L4 四层 marker + 外部服务自动 skip 机制。本轮仍按用户令注册 `requires_internet`，但**只标真发 HTTP 的 2 个文件**（test_lm_studio_models httpx→11434、test_intent_comparison httpx→11434），不误标 mock/注释/import 检查的 6 个。集中注入在 `tests/conftest.py`，复用了现有 `pytest_collection_modifyitems`。
- **verify_trace 负例测试**：新增 `--check-names` 模式，交叉校验脚本节点清单与 build.py 的 `@trace_node` 装饰器。正例 OK（五节点一致）、负例（故意写错 route）报 FAIL 并指出漂移。这修的是"验证器曾对自造节点名返回通过"的机理漏洞。
- **Qdrant redis 遮蔽根因**：审查报告推测 local 模式失败是空 redis namespace package 遮蔽真包。实盘验证：`import redis` 得 `__file__=None`、`hasattr(client)=False`，假说成立。属动依赖，未擅自修。
- **review_packages 更新**：全量分包重新生成（63 包，≤100KB），新增 `docs/DIAGNOSTIC_LOGS_2026-11-22.md`（测试与 Qdrant 启动关键日志汇总）纳入 A 组，verify_trace 修改版进 E 组，STRUCTURE_MAP 进 A 组。
- **CC 未使用的说明**：agent-bus 无 CC inbox（只有六个窗口），CC 不在可用 Agent 工具类型内；LEDGER 中 CC 记录全是配置运维史，无派活记录。用户指令全程为"CodeBuddy 执行"，未授权派活给 CC。
