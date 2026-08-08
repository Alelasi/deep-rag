# DeepRAG 可观测性栈（Prometheus + Grafana）

本目录提供一套**自包含**的监控方案，采集并展示 `scripts/api.py` 已暴露的
`/metrics` 端点（成本 / 预算 / 节点耗时 / 请求量 / 资源占用等）。
它不耦合应用本体，只负责「采集 + 展示」。

## 目录结构

```
monitoring/
├── docker-compose.yml                      # prometheus + grafana 一键编排
├── prometheus/
│   └── prometheus.yml                     # 抓取配置（目标 = DeepRAG API :8000/metrics）
└── grafana/
    └── provisioning/
        ├── datasources/datasource.yml      # Prometheus 数据源（uid: prometheus）
        └── dashboards/
            ├── dashboard.yml               # 面板 Provider 配置
            └── deeprag-overview.json       # 预置概览面板（12 个图表）
```

## 前置条件

1. DeepRAG API 已在**宿主机**运行并暴露 `/metrics`：
   ```bash
   # 项目根目录
   uvicorn scripts.api:app --host 0.0.0.0 --port 8000
   # 或：python -m scripts.api
   curl -s localhost:8000/metrics | head
   ```
2. 已安装 Docker + Docker Compose（Windows/Mac 用 Docker Desktop）。

## 启动

```bash
cd monitoring
docker compose up -d
```

启动后访问：
- **Prometheus**：http://localhost:9090 （可手动查询 `deeprag_llm_cost_usd_total` 等指标）
- **Grafana**：http://localhost:3000 ，默认账号 `admin / admin`，**首次登录请改密**

在 Grafana 左侧 `Dashboards → DeepRAG → DeepRAG 概览` 即可看到面板。
数据源与面板均已通过 provisioning 自动导入，无需手动配置。

## 指标一览（来自 `/metrics`）

| 指标 | 类型 | 含义 |
| --- | --- | --- |
| `deeprag_uptime_seconds` | gauge | 进程运行时长 |
| `deeprag_requests_total{endpoint=...}` | counter | 各端点请求数 |
| `deeprag_cpu_usage_percent` / `deeprag_memory_usage_percent` | gauge | 主进程 CPU / 内存占用 |
| `deeprag_llm_cost_usd_total` | counter | LLM 累计成本（美元） |
| `deeprag_llm_tokens_total` | counter | LLM 累计 token |
| `deeprag_llm_calls_total` | counter | LLM 累计调用次数 |
| `deeprag_llm_cost_by_model_usd{model=...}` | counter | 分模型成本 |
| `deeprag_llm_cost_by_tenant_usd{tenant=...}` | counter | 分租户成本（多租户启用时） |
| `deeprag_budget_limit_usd` / `deeprag_budget_usage_ratio` / `deeprag_budget_tripped` | gauge | 预算上限 / 使用率 / 熔断标志 |
| `deeprag_node_latency_ms{node=...,quantile=p50\|p90\|p99}` | gauge | 各管线节点耗时分位数 |
| `deeprag_node_calls_total{node=...}` | counter | 各节点调用次数 |

> 预算相关指标需先通过 `POST /budget` 配置预算后才有意义；未配置时
> `deeprag_budget_usage_ratio` 等为 0。

## 平台注意

- **Docker Desktop（Windows / macOS）**：`prometheus.yml` 默认用
  `host.docker.internal:8000` 访问宿主机 API，开箱即用。
- **Linux 裸跑 Docker**：`host.docker.internal` 默认不可解析。二选一：
  1. 把 `prometheus.yml` 的 target 改为宿主机网关 `172.17.0.1:8000`；
  2. 或在 `docker-compose.yml` 的 `prometheus` 服务加 `network_mode: host`。

## 真机 LLM 集成（Cerebras）如何触发

`/metrics` 中的 `deeprag_llm_*` 指标只有在**真正调用 LLM** 后才会增长。
默认 CI 的 `LLM_BACKEND=none`（纯规则模式）不产生 LLM 成本，因此这些指标恒为 0。

要验证真机链路并让指标动起来，有两种方式：

1. **本地手动**（不烧 CI 配额）：
   ```bash
   RUN_REAL_LLM=1 LLM_BACKEND=cerebras CEREBRAS_API_KEY=xxx \
     python -m pytest tests/test_cerebras_real_smoke.py -v -m L3
   ```
2. **GitHub Actions 手动触发**：在仓库 Actions 页面对 `CI` 工作流点
   `Run workflow`（workflow_dispatch）。当仓库已配置 `CEREBRAS_API_KEY` 密钥时，
   会自动运行 `cerebras-integration` job（配额受限 429 时优雅降级，不阻断主流水线）。

> 免费套餐有 hourly 限流，故真机 job 仅手动触发，避免日常 push 打红 / 烧钱。
