"""
多租户上下文模块（基础设施地基）

功能：
1. 租户 ID 校验与归一化（防路径穿越 / collection 名注入）
2. 基于 contextvars 的当前租户存储（async 安全，非 threading.local）
3. 多租户开关（环境变量 MULTITENANT_ENABLED，**默认关闭**）
4. Qdrant collection 名的租户前缀映射与反解
5. HTTP 头解析辅助（供 FastAPI 中间件使用）

设计要点（生产化）：
- **零行为变更红线**：多租户开关默认关闭，关闭时 resolve_collection_name
  原样返回传入的 base_name，保证现有单租户调用链完全不受影响。
- 只有「显式开启多租户」且「当前租户非 default」时才做名字映射。
- 使用 contextvars 而非 threading.local：API 层是 async 的，同一线程会
  交错执行多个协程，threading.local 会串味。
- 租户 ID 严格白名单校验（小写字母数字开头结尾，中间可带 _ / -，长度 1-64），
  拒绝斜杠、反斜杠、`..`、`:`、空格与非 ASCII，堵住路径穿越与名字注入攻击面。
- 异常消息不回显完整原始输入（截断 32 字符 + 转义换行），防日志注入。
- 开关每次调用都重新读环境变量，不在模块加载时缓存，便于测试切换。

使用方式：
```python
from src.multitenant import tenant_scope, resolve_collection_name

# 默认（单租户）：原样返回
resolve_collection_name("my_docs")            # -> "my_docs"

# 开启 MULTITENANT_ENABLED=1 后
with tenant_scope("acme"):
    resolve_collection_name("my_docs")        # -> "acme__my_docs"
```
"""

import contextlib
import logging
import os
import re
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from typing import Any, Generator, Mapping, Optional, Tuple

log = logging.getLogger(__name__)


# ========== 1. 常量 ==========

# 默认租户 ID（单租户模式下的隐式租户）
DEFAULT_TENANT_ID = "default"

# 租户 ID 白名单：小写字母数字开头结尾，中间允许 _ / -，总长度 1-64
TENANT_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_-]{0,62}[a-z0-9]$|^[a-z0-9]$")

# 租户前缀与 base_name 的分隔符（双下划线，Qdrant collection 合法字符）
TENANT_SEPARATOR = "__"

# Qdrant collection 名长度上限（保守值）
MAX_COLLECTION_NAME_LENGTH = 255

# 多租户开关环境变量名
MULTITENANT_ENV_VAR = "MULTITENANT_ENABLED"

# 视为「开启」的环境变量取值（比较前会 strip + lower）
_TRUTHY_VALUES = frozenset({"1", "true", "yes"})

# 传递租户身份的 HTTP 头名
TENANT_HEADER = "X-Tenant-Id"

# 异常消息中回显原始输入的最大长度（防日志注入 / 防刷日志）
_MAX_ECHO_LENGTH = 32


# ========== 2. 异常 ==========


class InvalidTenantError(ValueError):
    """租户 ID 非法（格式不合规、含危险字符、超长等）时抛出。

    继承 ValueError，方便调用方按 ValueError 统一兜底；
    API 层建议捕获后转成 HTTP 400。
    """


# ========== 3. 校验与归一化 ==========


def _safe_echo(value: Any) -> str:
    """把任意输入转成可安全写进日志/异常消息的短字符串。

    - 截断到 _MAX_ECHO_LENGTH 字符，避免超长输入刷爆日志
    - 转义换行 / 回车 / 制表符，防止伪造日志行（日志注入）
    """
    text = value if isinstance(value, str) else repr(value)
    truncated = text[:_MAX_ECHO_LENGTH]
    escaped = (
        truncated.replace("\\", "\\\\")
        .replace("\r", "\\r")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )
    if len(text) > _MAX_ECHO_LENGTH:
        escaped += "...(truncated)"
    return escaped


def validate_tenant_id(tenant_id: Any) -> str:
    """校验并归一化租户 ID。

    归一化规则：去首尾空白 + 转小写。

    Args:
        tenant_id: 待校验的租户 ID（期望是 str）

    Returns:
        归一化后的租户 ID

    Raises:
        InvalidTenantError: 为 None、非字符串、空白、超长，或含
            `/` `\\` `..` `:` 空格、中文等非 ASCII 字符时抛出。
    """
    if tenant_id is None:
        raise InvalidTenantError("租户 ID 不能为 None")

    if not isinstance(tenant_id, str):
        raise InvalidTenantError(
            f"租户 ID 必须是字符串，实际类型: {type(tenant_id).__name__}"
        )

    normalized = tenant_id.strip().lower()

    if not normalized:
        raise InvalidTenantError("租户 ID 不能为空或纯空白")

    if len(normalized) > 64:
        raise InvalidTenantError(
            f"租户 ID 超长（{len(normalized)} > 64）: {_safe_echo(tenant_id)}"
        )

    if not TENANT_ID_PATTERN.match(normalized):
        raise InvalidTenantError(
            "租户 ID 格式非法（仅允许小写字母数字开头结尾，中间可含 _ 或 -）: "
            f"{_safe_echo(tenant_id)}"
        )

    return normalized


# ========== 4. 租户上下文对象 ==========


@dataclass(frozen=True)
class TenantContext:
    """不可变的租户上下文。

    Attributes:
        tenant_id: 租户 ID（构造时自动校验 + 归一化）
        display_name: 展示名（可选，仅用于日志/UI，不参与命名映射）
        metadata: 附加元数据（可选，例如配额、地域等）
    """

    tenant_id: str
    display_name: Optional[str] = field(default=None)
    metadata: Optional[Mapping[str, Any]] = field(default=None)

    def __post_init__(self) -> None:
        # frozen dataclass 无法直接赋值，用 object.__setattr__ 写回归一化值
        object.__setattr__(self, "tenant_id", validate_tenant_id(self.tenant_id))

    @property
    def is_default(self) -> bool:
        """是否为默认租户（等价于单租户语义）。"""
        return self.tenant_id == DEFAULT_TENANT_ID


# 默认租户单例：未显式设置租户时返回它，避免调用方到处判 None
DEFAULT_TENANT = TenantContext(tenant_id=DEFAULT_TENANT_ID, display_name="Default")


# ========== 5. contextvars 存储 ==========

# 用 contextvars 而不是 threading.local：API 是 async 的，
# 同一线程内多个协程交错执行时 threading.local 会互相污染。
_current_tenant: ContextVar[Optional[TenantContext]] = ContextVar(
    "deep_rag_current_tenant", default=None
)


def _coerce_tenant(tenant: Any) -> TenantContext:
    """把 str / TenantContext 统一转成 TenantContext。"""
    if isinstance(tenant, TenantContext):
        return tenant
    return TenantContext(tenant_id=tenant)


def get_current_tenant() -> TenantContext:
    """获取当前租户上下文；未设置时返回默认租户单例（不会返回 None）。"""
    tenant = _current_tenant.get()
    return tenant if tenant is not None else DEFAULT_TENANT


def set_current_tenant(tenant: Any) -> Token:
    """设置当前租户，返回可用于还原的 Token。

    Args:
        tenant: 租户 ID 字符串或 TenantContext 实例

    Returns:
        contextvars Token，传给 reset_current_tenant 可还原
    """
    return _current_tenant.set(_coerce_tenant(tenant))


def reset_current_tenant(token: Token) -> None:
    """用 set_current_tenant 返回的 Token 还原上一层租户上下文。"""
    _current_tenant.reset(token)


@contextlib.contextmanager
def tenant_scope(tenant: Any) -> Generator[TenantContext, None, None]:
    """临时切换当前租户的上下文管理器（支持嵌套，异常时也会还原）。

    使用方式：
    ```python
    with tenant_scope("acme") as ctx:
        assert ctx.tenant_id == "acme"
    ```
    """
    token = set_current_tenant(tenant)
    try:
        yield get_current_tenant()
    finally:
        # 必须 try/finally：scope 内抛异常时也要还原，否则会污染后续请求
        reset_current_tenant(token)


# ========== 6. 多租户开关 ==========


def is_multitenant_enabled() -> bool:
    """多租户是否开启（读 MULTITENANT_ENABLED，默认关闭）。

    每次调用都重新读环境变量，不做模块级缓存，便于测试用
    monkeypatch.setenv 动态切换。
    """
    raw = os.environ.get(MULTITENANT_ENV_VAR)
    if raw is None:
        return False
    return raw.strip().lower() in _TRUTHY_VALUES


# ========== 7. collection 名映射 ==========


def resolve_collection_name(base_name: str, tenant_id: Optional[str] = None) -> str:
    """把基础 collection 名解析成实际使用的（可能带租户前缀的）名字。

    映射规则：
    - 多租户关闭 -> 原样返回 base_name（**向后兼容红线**）
    - 租户为 default -> 原样返回 base_name
    - 其他 -> 返回 f"{tenant_id}__{base_name}"

    Args:
        base_name: 调用方传入的基础 collection 名
        tenant_id: 显式指定租户；为 None 时取 get_current_tenant()

    Returns:
        实际使用的 collection 名

    Raises:
        ValueError: base_name 为空，或结果超过 255 字符（不静默截断）
        InvalidTenantError: 显式传入的 tenant_id 非法
    """
    if not isinstance(base_name, str) or not base_name.strip():
        raise ValueError("base_name 不能为空")

    base = base_name.strip()

    if not is_multitenant_enabled():
        return base

    if tenant_id is None:
        tenant = get_current_tenant().tenant_id
    else:
        tenant = validate_tenant_id(tenant_id)

    if tenant == DEFAULT_TENANT_ID:
        return base

    resolved = f"{tenant}{TENANT_SEPARATOR}{base}"
    if len(resolved) > MAX_COLLECTION_NAME_LENGTH:
        raise ValueError(
            f"collection 名超长（{len(resolved)} > {MAX_COLLECTION_NAME_LENGTH}）: "
            f"tenant={tenant}, base={_safe_echo(base)}"
        )
    return resolved


def parse_collection_name(name: str) -> Tuple[str, str]:
    """从实际 collection 名反解出 (tenant_id, base_name)。

    - 含 `__` 前缀且前缀是合法租户 ID -> (tenant_id, base_name)
    - 无前缀或前缀非法 -> (DEFAULT_TENANT_ID, name)

    注意：base_name 自身可能含单下划线（如 "my_docs"），所以用
    split("__", 1) 而不是 split("_")。

    Raises:
        ValueError: name 为空
    """
    if not isinstance(name, str) or not name.strip():
        raise ValueError("collection 名不能为空")

    candidate = name.strip()
    if TENANT_SEPARATOR not in candidate:
        return DEFAULT_TENANT_ID, candidate

    prefix, base = candidate.split(TENANT_SEPARATOR, 1)
    if not base:
        # 形如 "acme__"，没有有效 base，整体视为无前缀名字
        return DEFAULT_TENANT_ID, candidate

    try:
        tenant = validate_tenant_id(prefix)
    except InvalidTenantError:
        # 前缀不是合法租户 ID，说明这个 `__` 属于 base_name 本身
        return DEFAULT_TENANT_ID, candidate

    return tenant, base


# ========== 8. HTTP 头解析辅助 ==========


def tenant_from_header(header_value: Optional[str]) -> TenantContext:
    """从 HTTP 头值解析租户上下文（供 FastAPI 中间件使用）。

    Args:
        header_value: X-Tenant-Id 头的原始值；None 或空白视为默认租户

    Returns:
        TenantContext；缺省时为默认租户单例

    Raises:
        InvalidTenantError: 头值非法（调用方应转成 HTTP 400）
    """
    if header_value is None:
        return DEFAULT_TENANT

    if not isinstance(header_value, str) or not header_value.strip():
        if isinstance(header_value, str):
            return DEFAULT_TENANT
        raise InvalidTenantError(
            f"{TENANT_HEADER} 必须是字符串，实际类型: {type(header_value).__name__}"
        )

    return TenantContext(tenant_id=header_value)
