"""生产安全模块 — API 鉴权 / 限流 / 输入防护 / 审计

真实可运行实现（非文档占位）。默认：
- 未配置 API_KEY 时开发模式放行（打 warning）
- 配置 API_KEY 后强制校验

四件套的分工（改任何一件前先看清边界）：
    api_auth       —— 「你是谁」：API Key 与 JWT 校验
    rate_limiter   —— 「你能问多快」：按窗口限流
    input_guard    —— 「你问的东西合法吗」：问题清洗、索引路径校验（防目录穿越）
    audit          —— 「你干了什么」：留痕，事后可追溯

安全模块的原则是**默认安全**：拿不准时就拒绝，而不是放行。
"""

from src.security.api_auth import (
    verify_api_key,
    is_auth_enabled,
    verify_jwt,
    is_jwt_enabled,
    get_configured_api_key,
)
from src.security.rate_limiter import RateLimiter, get_rate_limiter
from src.security.input_guard import sanitize_question, validate_index_path
from src.security.audit import audit_log

__all__ = [
    "verify_api_key",
    "is_auth_enabled",
    "verify_jwt",
    "is_jwt_enabled",
    "get_configured_api_key",
    "RateLimiter",
    "get_rate_limiter",
    "sanitize_question",
    "validate_index_path",
    "audit_log",
]
