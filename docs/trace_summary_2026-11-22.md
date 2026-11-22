# 决策链追踪验证（2026-11-22）

验证方式：headless 环境以结构化 trace 导出替代 Langfuse UI 截图。
环境状态：LANGfUSE key 未配置，tracer 降级为 console；向量库未启动，
故不跑真实 RAG pipeline，验证对象为 tracer 追踪链路本身。

| 节点 | 耗时(ms) | 状态 |
|---|---|---|
| analyze_query | 0.001 | OK |
| retrieve | 0.001 | OK |
| grade_docs | 0.0 | OK |
| generate | 0.0 | OK |
| fact_check | 0.0 | OK |

捕获 trace 行数：5。每行是 `@trace_node` 真实 emit 的结构化日志，
非手工编造。Langfuse 云端 trace 需配置 LANGFUSE_PUBLIC_KEY / SECRET_KEY 后另验。
