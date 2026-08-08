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
from .tracer import (
    tracer,
    trace_node,
    trace_llm_call,
    performance_monitor,
    PerformanceMonitor,
    Tracer,
)
from .cost_tracker import (
    cost_tracker,
    track_cost,
    CostTracker,
    TokenUsage,
    BudgetExceededError,
    PRICING,
)
from .pii import (
    PIIType,
    PIIMatch,
    PIIRedactor,
    PIIRedactingFilter,
    pii_redactor,
    redact_text,
    redact_obj,
    install_pii_log_filter,
    is_pii_redaction_enabled,
)

__all__ = [
    # tracer
    'tracer',
    'trace_node',
    'trace_llm_call',
    'performance_monitor',
    'PerformanceMonitor',
    'Tracer',
    # cost
    'cost_tracker',
    'track_cost',
    'CostTracker',
    'TokenUsage',
    'BudgetExceededError',
    'PRICING',
    # pii
    'PIIType',
    'PIIMatch',
    'PIIRedactor',
    'PIIRedactingFilter',
    'pii_redactor',
    'redact_text',
    'redact_obj',
    'install_pii_log_filter',
    'is_pii_redaction_enabled',
]
