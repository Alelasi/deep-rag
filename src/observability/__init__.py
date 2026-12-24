"""
可观测性模块初始化

三个子模块：
- tracer:       分布式追踪 + 性能监控（PerformanceMonitor 线程安全、内存有界）
- cost_tracker: token / 成本核算 + 预算告警与硬拦截
- pii:          个人敏感信息脱敏（日志与响应兜底）

注意：这里的导入必须保持「零第三方依赖」，三个子模块都只用标准库
（tiktoken / langfuse 均为函数内懒导入的可选依赖），否则任何一处缺包
都会让整个 src.observability 包导入失败，进而拖垮主链路。
"""

from .cost_tracker import (
    PRICING,
    BudgetExceededError,
    CostTracker,
    TokenUsage,
)
from .cost_tracker import cost_tracker as cost_tracker_instance
from .cost_tracker import (
    track_cost,
)
from .pii import (
    PIIMatch,
    PIIRedactingFilter,
    PIIRedactor,
    PIIType,
    install_pii_log_filter,
    is_pii_redaction_enabled,
    pii_redactor,
    redact_obj,
    redact_text,
)
from .tracer import (
    PerformanceMonitor,
    Tracer,
    performance_monitor,
    trace_llm_call,
    trace_node,
    tracer,
)

# 保持旧导出 `from src.observability import cost_tracker` 兼容（注意：仍指向单例实例，
# 建议新代码使用 `cost_tracker_instance` 或 `from src.observability.cost_tracker import ...`）。
cost_tracker = cost_tracker_instance

__all__ = [
    # tracer
    "tracer",
    "trace_node",
    "trace_llm_call",
    "performance_monitor",
    "PerformanceMonitor",
    "Tracer",
    # cost
    "cost_tracker",
    "track_cost",
    "CostTracker",
    "cost_tracker_instance",
    "TokenUsage",
    "BudgetExceededError",
    "PRICING",
    # pii
    "PIIType",
    "PIIMatch",
    "PIIRedactor",
    "PIIRedactingFilter",
    "pii_redactor",
    "redact_text",
    "redact_obj",
    "install_pii_log_filter",
    "is_pii_redaction_enabled",
]
