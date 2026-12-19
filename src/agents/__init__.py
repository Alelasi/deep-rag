"""Agents模块 — DeepRAG多Agent协作

本包统一出口只导出 A2A（Agent-to-Agent）协议那一组类型与单例。
注意一：A2A 是**预留的互操作层**，主问答链路（src/pipeline/run.py）不依赖它。
注意二：真正干活的 agent（query_analyzer / doc_grader / generator /
        fact_checker / conflict_resolver）都是被调用方**直接 import 具体模块**的，
        没走本包的 __init__。所以这里没导出它们不是遗漏，是刻意保持出口最小。
"""

from .a2a_protocol import (
    A2AProtocol,
    AgentCard,
    AgentSkill,
    Task,
    TaskStatus,
    get_a2a_protocol,
)

__all__ = [
    "AgentCard",
    "AgentSkill",
    "Task",
    "TaskStatus",
    "A2AProtocol",
    "get_a2a_protocol",
]
