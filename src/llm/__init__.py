"""LLM 模块初始化

出口分两层：
    · ModelRouter / CircuitBreaker —— 底层模型选择与熔断（多云候选、失败转移）
    · RoutedLLM / get_routed_llm / parse_candidates —— 上层封装，
      get_routed_llm() 取全局单例，业务代码应该只用这一层，不要自己 new ModelRouter。
"""

from .model_router import ModelRouter, CircuitBreaker, ModelCandidate, CircuitState
from .model_router_wrapper import RoutedLLM, get_routed_llm, parse_candidates

__all__ = [
    "ModelRouter",
    "CircuitBreaker",
    "ModelCandidate",
    "CircuitState",
    "RoutedLLM",
    "get_routed_llm",
    "parse_candidates",
]
