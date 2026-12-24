"""MCP Server 测试 - 验证 JSON-RPC 协议实现"""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.L1

PROJECT_ROOT = Path(__file__).parent.parent
# 入口脚本：start_mcp_server.py（旧 mcp_server.py 已迁入 src/tools/）
MCP_SCRIPT = PROJECT_ROOT / "start_mcp_server.py"


def test_mcp_stdio_subprocess_smoke():
    """轻量 stdio 子进程冒烟：验证 start_mcp_server.py 协议帧不被 stdout 污染。"""
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
    ]
    proc = subprocess.run(
        [sys.executable, str(MCP_SCRIPT)],
        input="".join(json.dumps(req) + "\n" for req in requests),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        cwd=str(PROJECT_ROOT),
        timeout=90,
    )
    assert proc.returncode == 0, proc.stderr[:500]
    non_empty_lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(non_empty_lines) == 2, f"unexpected stdout pollution: {proc.stdout!r}"
    responses = [json.loads(line) for line in non_empty_lines]

    init_resp, tools_resp = responses
    assert init_resp["jsonrpc"] == "2.0"
    assert init_resp["id"] == 1
    assert init_resp["result"]["protocolVersion"] == "2025-03-26"
    assert init_resp["result"]["serverInfo"]["name"] == "deeprag-mcp-server"

    tools = tools_resp["result"]["tools"]
    assert len(tools) == 5
    assert {t["name"] for t in tools} == {
        "vector_search",
        "exact_match",
        "graph_search",
        "web_search",
        "rag_query",
    }


def test_mcp_tools_list_schema():
    """每个工具应有完整的 inputSchema"""
    from src.tools.mcp_server import MCPServer

    response = MCPServer().handle_request(
        {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}
    )
    tools = response["result"]["tools"]
    for tool in tools:
        assert "name" in tool
        assert "description" in tool
        assert "inputSchema" in tool
        assert tool["inputSchema"]["type"] == "object"
        assert "properties" in tool["inputSchema"]
        assert "required" in tool["inputSchema"]


def test_mcp_call_vector_search(monkeypatch):
    """vector_search 工具调用（内存态 + 显式 mock，避免连无服务端口或吞错假绿）"""
    import src.pipeline.caches as caches
    import src.retrieval.agentic_tools as at
    from src.tools.mcp_server import MCPServer

    class _FakeRetriever:
        def retrieve(self, query, top_k=5):
            return [
                {
                    "doc_id": "d1",
                    "content": f"mock result for {query}",
                    "source": "mock.md",
                    "page": 1,
                }
            ][:top_k]

    monkeypatch.setattr(caches, "USE_QDRANT", True)
    monkeypatch.setattr(caches, "get_indexer", lambda _col: SimpleNamespace())
    monkeypatch.setattr(caches, "QdrantHybridRetriever", lambda _idx: _FakeRetriever())
    monkeypatch.setattr(
        at,
        "VectorSearchTool",
        lambda retriever: SimpleNamespace(
            search=lambda query, top_k=5: retriever.retrieve(query, top_k=top_k)
        ),
    )

    response = MCPServer().handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "vector_search",
                "arguments": {
                    "query": "test",
                    "collection_name": "default",
                    "top_k": 3,
                },
            },
        }
    )
    assert "result" in response
    item = response["result"]["content"][0]
    assert item["type"] == "text"
    text = item["text"]
    assert "失败:" not in text and "错误:" not in text
    assert "mock result for test" in text


def test_mcp_call_exact_match(monkeypatch, tmp_path):
    """exact_match 工具应返回真实匹配结果（DATA_DIR 隔离到 tmp_path）"""
    import sqlite3

    import src.config as cfg
    from src.tools.mcp_server import MCPServer

    monkeypatch.setattr(cfg, "DATA_DIR", tmp_path)
    db_file = tmp_path / "knowledge.db"
    with sqlite3.connect(str(db_file)) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, content TEXT, source TEXT, metadata TEXT)"
        )
        conn.execute(
            "INSERT INTO documents (id, content, source, metadata) VALUES (?, ?, ?, ?)",
            ("123", "精确匹配条目123", "exact.md", "{}"),
        )
        conn.commit()

    response = MCPServer().handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "exact_match", "arguments": {"query": "id:123"}},
        }
    )
    assert "result" in response
    text = response["result"]["content"][0]["text"]
    assert isinstance(text, str) and len(text) > 0
    assert "失败:" not in text and "错误:" not in text
    assert "精确匹配条目123" in text


def test_mcp_unknown_method():
    """未知方法应返回 -32601 错误"""
    from src.tools.mcp_server import MCPServer

    response = MCPServer().handle_request(
        {"jsonrpc": "2.0", "id": 6, "method": "unknown/method", "params": {}}
    )
    assert "error" in response
    assert response["error"]["code"] == -32601


def test_mcp_unknown_tool():
    """未知工具应返回文本提示（执行器不抛协议错误）"""
    from src.tools.mcp_server import MCPServer

    response = MCPServer().handle_request(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "nonexistent_tool", "arguments": {}},
        }
    )
    assert "result" in response
    text = response["result"]["content"][0]["text"]
    assert "未知工具" in text
