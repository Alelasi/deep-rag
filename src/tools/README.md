# `src/tools` — 白名单工具注册表与 MCP Server

本目录提供 `deep-rag` 对外暴露的 MCP 服务实现与统一工具注册中心（`__init__.py` 导出 `ToolRegistry`、`MCPServer`、`run_stdio` 等）。

## 文件说明

- `mcp_server.py`：支持 stdio 与 Streamable HTTP（`2025-03-26` 规范）的 JSON-RPC MCP Server（由根目录 `start_mcp_server.py` 启动）。
- `tool_registry.py`：统一工具注册、风险等级标注（`ToolRisk`）与分类管理（`ToolCategory`）。
- `modules/prompt_manager.py`：提示词模板加载与管理子模块。

## 纪律与测试

- 本模块所有诊断日志统一写 `logging`（`stderr`），严禁在 stdio 运行路径下裸 `print()` 污染 JSON-RPC `stdout`。
- 对应回归单测：`D:\文档\ai提问相关\工作\deep-rag\tests\test_mcp_server.py`（标记 `@pytest.mark.L1`）。

```bash
D:\软件\ComfyUI-aki-v1.3\.ext\python.exe -m pytest tests/test_mcp_server.py -q
```
