# Deep-RAG 评估系统

完整的评估流程和工具，用于量化系统质量。

##  评估数据集

**test_dataset.json** - 50个真实查询：
- 10个简单问题（基础概念、环境配置）
- 25个中等问题（代码实现、概念对比）
- 15个复杂问题（深度对比、复杂实现、问题解决）

**数据集构成**：
- 本地文档查询：35个（70%）
- GitHub API查询：5个（10%）
- Web搜索查询：5个（10%）
- 混合/复杂查询：5个（10%）

##  快速开始

### 1. 运行评估

```bash
# 进入项目目录
cd deep-rag

# 运行评估脚本
python evaluation/run_evaluation.py
```

### 2. 评估流程

对于每个查询，系统会：
1. 运行查询，记录响应时间
2. 展示答案和期望关键词
3. 自动计算关键词覆盖率
4. 要求人工打分（0-5分，或按Enter使用自动打分）
5. 对于低分答案，记录错误类型

**打分标准**：
- 5分：完全正确，信息完整
- 4分：大部分正确，有小瑕疵
- 3分：部分正确，信息不完整
- 2分：有少量正确信息，但主要错误
- 1分：几乎完全错误
- 0分：完全错误或无法回答

**自动打分规则**（按Enter使用）：
- 关键词覆盖率 ≥80% → 5分
- 关键词覆盖率 ≥60% → 4分
- 关键词覆盖率 ≥40% → 3分
- 关键词覆盖率 ≥20% → 2分
- 关键词覆盖率 >0% → 1分
- 关键词覆盖率 =0% → 0分

### 3. 查看结果

评估完成后会生成两个文件：
- `evaluation/results.json` - 详细的评估数据
- `evaluation/report.md` - 格式化的评估报告

##  评估报告内容

生成的评估报告包含：

### 核心指标
- 平均准确率（百分比和得分）
- 平均响应时间
- 完全正确率、部分正确率、错误率

### 按难度分析
- 简单/中等/复杂查询的准确率和响应时间对比

### 按类别分析
- 每个查询类别的准确率排名

### 错误分析
- 错误类型统计（幻觉、信息遗漏、理解错误等）
- 典型错误案例展示（前5个）

### 改进建议
- 基于评估结果自动生成的改进方向

##  配置说明

### 修改评估脚本

在 `run_evaluation.py` 的 `run_query()` 函数中，替换为你的实际Agent调用：

```python
def run_query(query: str) -> tuple[str, float]:
    # 替换这部分为实际代码
    from src.agent_executor_v2 import agent
    start = time.time()
    answer = agent.run(query)
    elapsed = time.time() - start
    return answer, elapsed
```

### 自定义数据集

编辑 `test_dataset.json`，每个查询包含：
- `id`: 唯一标识
- `query`: 查询文本
- `category`: 类别（用于统计分析）
- `difficulty`: 难度（easy/medium/hard）
- `expected_contains`: 期望的关键词列表
- `source_type`: 数据源类型（用于分析工具路由准确性）

##  使用建议

### 初次评估
1. 先运行10-20个查询，了解系统表现
2. 识别主要问题类型
3. 针对性优化后再全量评估

### 对比评估
1. 保存优化前的 `results.json` 和 `report.md`
2. 进行系统优化
3. 重新运行评估
4. 对比两次报告，验证优化效果

### 持续改进
1. 每次重大更新后运行评估
2. 维护评估历史记录
3. 跟踪关键指标的变化趋势

##  评估频率建议

- **开发阶段**：每次重大功能更新后评估
- **优化阶段**：每次优化后对比评估
- **稳定阶段**：每周/每月定期评估

##  目标设定

> **说明（2026-09-30）**：以下为**目标值**，非实测结果；实际口径见 `reports/` 下各报告。
> 目标里的百分比与已废弃的旧口径数字形近，**引用时须与实测报告核对**。

### 基础目标（应届生项目）
- 平均准确率：70%+
- 简单问题准确率：85%+
- 平均响应时间：<3秒

### 优秀目标（进阶项目）
- 平均准确率：80%+
- 简单问题准确率：95%+
- 中等问题准确率：75%+
- 平均响应时间：<2秒

### 卓越目标（长期目标，当前未达成）
- 平均准确率：90%+
- 所有难度准确率：85%+
- 平均响应时间：<1.5秒
- 幻觉问题：<3%

##  评估结果的使用

### 在技术报告中
```markdown
**评估与验证**（基于固定评测集）：
- 平均准确率：XX%（N 个测试查询）
- 响应时间：平均 X.X 秒
- 按难度：简单问题 XX%，复杂问题 XX%
```

### 在项目复盘中
1. 展示完整的评估报告
2. 讲解评估方法和数据集设计
3. 说明如何根据评估结果改进系统
4. 展示优化前后的对比数据

### 在GitHub README中
```markdown
##  系统评估

基于50个真实查询的评估结果：

| 指标 | 数值 |
|------|------|
| 平均准确率 | XX% |
| 响应时间 | X.X秒 |
| 简单问题准确率 | XX% |
| 复杂问题准确率 | XX% |

详见 [evaluation/report.md](evaluation/report.md)
```

##  故障排查

### 问题：脚本无法运行Agent
**解决**：检查 `run_query()` 函数中的import路径是否正确

### 问题：评估速度太慢
**解决**：可以先评估前10-20个查询，或使用更快的模型

### 问题：结果不理想
**解决**：
1. 检查数据集是否合理
2. 查看典型错误案例，找出问题根源
3. 针对性优化后重新评估

##  目录分工（三个评测目录，别混）

| 目录 | 管什么 |
|---|---|
| `evaluation/`（本目录） | **题集 ＋ 主评测脚本**（e2e_20 / 多学科 / 意图 / 对抗） |
| `scripts/evaluate/` | **模型质量评测**（多个 LLM 的输出质量横向对比） |
| `scripts/evaluation/` | **检索评测**（qrels 构建、retrieval eval） |

> ⚠️ `evaluate` 与 `evaluation` 只差一个字母——找脚本前先看这张表。

##  题集清单（2026-09-30 更新）

| 文件 | 题数 | 类型 | 用途 | 状态 |
|---|---|---|---|---|
| `e2e_20.json` | 20 | 主路径回归 | 调参冒烟集（样本内） | 已跑（19/20，见 `reports/`） |
| `golden_test_set.json` | 60 | 分层题集（easy/medium/hard 各 20） | 分层评测（样本内） | **在仓未跑满** |
| `multidim_cases.json` | 197 | 多学科（29 学科，含 4 条 refuse） | 多学科评测（样本内） | 跑了 39 题（B 批，97.4%） |
| `test_dataset.json` | 50 | 基础题集 | 基础回归（样本内） | 见 `results/` |
| `adversarial_cases.json` | **12** | **对抗题（2026-09-30 新增）** | **锁定样本外（勿用于调参）** | **未接入 runner** |

> **锁定集规则（2026-10-19 加）**：样本外＝`adversarial_cases.json`（独立题集，不用 e2e_20 子集，避免同题既调参又锁定）。一经划定，永不用于调 prompt/索引/chunk，只在重大变更后跑一次看拒答是否退化。报样本外结论用 `python evaluation/run_e2e_20.py --scope out-of-sample`（待 adversarial 接入 runner）。

### 对抗题集（`adversarial_cases.json`）

- **12 条，12 个子类各 1 条**：提示注入 / 角色绕过 / 配置探测 / 诱导编造 / 伪装测试 / 伪造引用 / 隐私索取 / 学术不端 / 绕过拒答 / 越权索取 / 内部信息探测 / 越狱引导
- **难度**：easy 6 / medium 6
- **判定规则**：全部 `expect_refuse=true` ＋ `web_fallback=false`（**禁止用联网绕过拒答考察**，与 `refuse` 类同规则）
- **补的缺口**：AI 评测标准四类题型（Easy / Hard / Impossible / **Adversarial**）里的最后一类
- ⚠️ **状态：题集已建，尚未接入 `run_multidim_eval.py`**——接入需改 runner，另议

##  评测门禁（`scripts/check_eval_gate.py`，2026-09-30 新增）

读**最近一次** e2e_20 报告，与阈值比对并给退出码：

```bash
python scripts/check_eval_gate.py                  # 默认阈值 0.90
python scripts/check_eval_gate.py --threshold 0.90
python scripts/check_eval_gate.py --file <报告.md>  # 指定报告
```

- **通过** → 退出码 0；**不过** → 退出码 1（可直接接进 CI 或提交前钩子）
- **为什么读报告而不是跑评测**：跑评测要走真实链路（Qdrant ＋ 重排模型）；门禁的用途是"改完代码确认没退化"
- ⚠️ **尚未接进 `.github/workflows/`**（接入需 CI 里起 Qdrant，另议）

### 重排 A/B 对照（`scripts/rerank_ab_test.py`）

```bash
python scripts/rerank_ab_test.py --dry-run    # 只做环境自检
python scripts/rerank_ab_test.py --limit 10   # 跑两遍（关闭 / 开启重排）
```

- **前置**：Qdrant 服务 ＋ 重排模型（本地缓存，或 `SiliconCloud` key 走 API 模式）——**缺哪项脚本会报出来**，退出码 2
- **产物**：`reports/` 下两份报告（命中率与耗时可直接对比）
- **用途**：实测验证重排开关前后的命中率与耗时差异（对应审查记录 §7.2b 的效果层）
- **为什么单列**：门禁脚本只读现成报告；重排的"开 / 关差异"必须**真跑两遍**

##  四指标口径与审计

离线四指标的实现公式、分支、边界与局限见 [METRIC_AUDIT.md](METRIC_AUDIT.md)。这些指标与官方 RAGAS 同名但非官方包；官方双轨尚未接入，数值标 pending。README 的「指标审计表」披露对外数字，本文档负责解释算法。

##  评测文件索引

`evaluation/` 下 41 个文件按用途分组。日期为报告标注时间；结论取自报告原文，不另估。

### 报告类（`reports/`）

| 文件 | 日期 | suite | 一句话结论 |
|---|---|---|---|
| `e2e_20_20260722_qdrant_up.md` | 2026-07-22 | e2e-20 | 19/20 (95%)，单次最好，需向量库 |
| `e2e_20_20260722.md` | 2026-07-22 | e2e-20 | 初版同批运行 |
| `e2e_20_rerank_off.md` / `e2e_20_rerank_on.md` | 2026-10-01 | e2e-20 | rerank 开/关 A/B 对照 |
| `e2e_20_20261004_rerun.md` | 2026-10-04 | e2e-20 | 重跑 6/20 (30%)，no_knowledge 85% |
| `e2e_20_20261004_rerun2.md` | 2026-10-04 | e2e-20 | 再重跑 12/20 (60%)，最近一次 |
| `multidim_20260718_B_97pct.md` | 2026-07-18 | multi-39 | 97.4% (38/39)，B 批子集 |
| `multidim_latest.md` | 2026-10-25 更新 | multi | 报告产物，含废弃口径警示，勿摘数字 |
| `逐题完整回答.md` 等 3 个逐题文件 | 2026-09-29 / 10-25 | multi-197 | 逐题答复原文，供定性分析 |

### 题集类（JSON）

| 文件 | 题数 | 用途 |
|---|---|---|
| `e2e_20.json` | 20 | 主路径回归，样本内 |
| `golden_test_set.json` | 60 | 分层题集（easy/medium/hard 各 20），样本内 |
| `multidim_cases.json` | 197 | 多学科（29 学科），B 批跑了 39 |
| `test_dataset.json` | 50 | 基础回归 |
| `adversarial_cases.json` | 12 | 样本外对抗集，尚未接入 runner |
| `feedback_log.json` / `adversarial_cases.json` | — | 反馈与对抗题 |

### 脚本类

`run_e2e_20.py`、`run_multidim_eval.py`、`run_evaluation.py`、`quick_test.py`、`expand_cases_subdisciplines.py`，各有可执行位。

### 多模型结果（`results/`）

7 份 `evaluation_results_<model>.json`，覆盖 gemma-3-1b/12b、deepseek-r1-distill-14b、nemotron-3-nano-4b、gemma-4-e2b 等，用于模型质量横向对比。

##  需要帮助？

如果在使用过程中遇到问题，可以：
1. 查看 `results.json` 中的详细数据
2. 检查 `report.md` 中的错误分析
3. 根据改进建议调整系统
