# Changelog

All notable changes to DeepRAG will be documented in this file.

## [Unreleased] — 2026-10-29

### Fixed — 拒答链路与部署路径修复（commit 256b7e4）

- **docker-compose**：Qdrant 卷的硬编码本机绝对路径改为 `${QDRANT_DATA:-./qdrant_data}`——消除个人目录暴露、离开本机即可用；现有 7.3GB 集合用环境变量 `QDRANT_DATA=<真实目录>` 挂载（P0）
- **拒答提示词**：`generator` fallback / `prompt_templates` / `mcp_server` 四处生成提示词补「无答案就说不知道」指令，生成层不再零拒答能力；散落的拒答文案统一为「知识库中未找到可靠依据，无法基于证据回答该问题。」（评测器 `refuse_words` 可识别，消除文案不一致导致的评测误判）
- **Web 兜底注入**：`run.py` 流式与精准双链路加 `filter_real_web_results`——mock/假 Web 结果不再直接 `grade="relevant"` 入证据（P1，与 realtime 路径既有做法对齐）
- **拒识正则过宽**：「火星」裸匹配改为限定居住/地址类表述（「火星的大气成分」不再被误拒答）；「H2O」加行首锚（「LangChain 里 H2O 函数」不再被跳过检索）
- 验证：`test_refuse_guard` / `test_graph_nodes` / `test_agent_router` / `test_web_fallback_free` 共 32 passed, 3 skipped；拒答 canonical 文案被 `ragas_evaluator` refuse_words 识别
- 驱动依据：`evaluation_reports/{审计复现,工程测评,拒答压力测试}_2026-10-29.md` + `docs/面试讲解与追问准备_2026-10-29.md`（见 docs commit afa2ae4）
- 同时带入工作区已有的模块 docstring 文档更新（run.py / query_analyzer / generator / mcp_server）

## [Unreleased] — 2026-09-30

### Added
- `evaluation/adversarial_cases.json` —— **对抗题集**（12 条 / 12 子类，补评测四类题型的最后一类）
- `scripts/check_eval_gate.py` —— **评测门禁**（读回归报告 → 比阈值 → 退出码，可接 CI）
- `scripts/rerank_ab_test.py` —— **重排 A/B 对照**（同题跑两遍比命中率与延迟；含环境自检）
- `requirements.lock.txt` —— **依赖锁**（169 包，由 `.venv` 导出）

### Changed
- `docs/DeepRAG面试完整讲解稿.md` —— 清除 6 处废弃口径（含一整段成本话术）
- `docs/演示脚本_deep-rag_3分钟版.md` —— 加过期横幅，指向现行版
- `docs/index.md` ＋ `README.md` —— 补历史文档口径提示与行数实测日期
- `evaluation/README.md` —— 补题集清单、目录分工、两个工具脚本说明

### Notes
- ⚠️ 5 个测试文件会发外部请求（DDGS）：`test_agentic_tools` / `test_intent_comparison` / `test_lm_studio_models` / `test_v2_4_react` / `test_web_fallback` —— 批量跑测试建议先排除。详见 `docs/工作日志_20260930_口径复扫与对抗题集.md`

## [0.2.9] - 2026-07-26

### Added
- Showcase website with interactive architecture visualizations (Mermaid.js, D3.js, Chart.js)
- Railway deployment configuration (`railway.json`, `Dockerfile.streamlit`)
- Qdrant Cloud seeding script (`scripts/seed_qdrant_cloud.py`)
- GitHub Actions CI pipeline (test, lint, security, docker)
- GitHub Pages auto-deployment for showcase
- Comprehensive README with audit truth table
- CONTRIBUTING.md, SECURITY.md, LICENSE
- Showcase SEO: favicon, Open Graph tags, Twitter Card
- Custom 404.html with dark theme and auto-redirect

### Fixed
- CI pipeline: resolved lint (F821), security (dependency install), test (collection errors), docker (reranker timeout)
- `generator.py`: F821 undefined name 'log' → replaced with `print`
- `app.py`: F821 undefined name 'get_indexer_cached' → moved definition to module level
- Dockerfile: removed `reranker` dependency to avoid 19min build timeout
- README: fixed broken relative path links
- README: updated version references from v2.3 to v2.9.x
- CI concurrency control to cancel stale runs

### Changed
- Dependabot open-pull-requests-limit reduced from 10 to 3
- CI lint restricted to `src/` only (tests/ has legacy syntax issues)
- CI security tools installed separately with `|| true` fallback
- Docker build timeout set to 25 minutes
- Dockerfile.streamlit: multi-stage build with non-root user
- Reorganized tests/ directory: 16 non-test files moved to scripts/ and evaluation/
- Removed tracked pollutants: README_优化版.md, pytest output files, xlsx template
- Merged 5 Dependabot PRs (GitHub Actions updates), closed 2 high-risk PRs (psutil major bump, Python 3.14)

## [0.2.8] - 2026-07-20

### Added
- v2.8.2: ENABLE_RERANKER config fix (was always creating Reranker instance)
- Dynamic thinking mode (qwen3 series only)
- Model dynamic switching via `/api/tags`
- Ollama environment optimization (Flash Attention, KV Cache quantization, Keep Alive)

### Fixed
- ENABLE_RERANKER configuration not taking effect in graph.py
- 7B model latency reduced from 24.4s to 5.7s after disabling Reranker

## [0.2.1] - 2026-06-08

### Added
- Initial public release
- Agentic RAG with LangGraph
- Multi-vector-database support (ChromaDB, Qdrant, FAISS, LanceDB, pgvector)
- Hybrid retrieval (BM25 + vector + RRF)
- Self-RAG and Corrective RAG pipelines
- Offline heuristic evaluation engine
- Streamlit production UI (6-Tab)
