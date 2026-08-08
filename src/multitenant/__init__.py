"""
多租户基础设施包

当前只提供「上下文地基」，不改造检索链路：
- 租户 ID 校验 / 归一化
- 基于 contextvars 的当前租户存储（async 安全）
- 多租户开关（MULTITENANT_ENABLED，默认关闭）
- Qdrant collection 名的租户前缀映射与反解
- HTTP 头解析辅助

向后兼容说明：开关默认关闭，关闭时 resolve_collection_name 原样返回传入名字，
现有单租户调用行为零变更。
"""
from src.multitenant.context import (
    # 常量
    DEFAULT_TENANT,
    DEFAULT_TENANT_ID,
    MAX_COLLECTION_NAME_LENGTH,
    MULTITENANT_ENV_VAR,
    TENANT_HEADER,
    TENANT_ID_PATTERN,
    TENANT_SEPARATOR,
    # 异常
    InvalidTenantError,
    # 数据结构
    TenantContext,
    # 校验
    validate_tenant_id,
    # 上下文存取
    get_current_tenant,
    set_current_tenant,
    reset_current_tenant,
    tenant_scope,
    # 开关
    is_multitenant_enabled,
    # collection 名映射
    resolve_collection_name,
    parse_collection_name,
    # HTTP 头
    tenant_from_header,
)

__all__ = [
    "DEFAULT_TENANT",
    "DEFAULT_TENANT_ID",
    "MAX_COLLECTION_NAME_LENGTH",
    "MULTITENANT_ENV_VAR",
    "TENANT_HEADER",
    "TENANT_ID_PATTERN",
    "TENANT_SEPARATOR",
    "InvalidTenantError",
    "TenantContext",
    "validate_tenant_id",
    "get_current_tenant",
    "set_current_tenant",
    "reset_current_tenant",
    "tenant_scope",
    "is_multitenant_enabled",
    "resolve_collection_name",
    "parse_collection_name",
    "tenant_from_header",
]
