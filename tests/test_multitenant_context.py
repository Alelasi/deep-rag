"""
多租户上下文模块单元测试（L1：纯逻辑，不依赖外部服务）

覆盖：租户 ID 校验、contextvars 上下文、开关解析、collection 名映射与反解、
HTTP 头解析、线程隔离性。
"""
import concurrent.futures

import pytest

from src.multitenant.context import (
    DEFAULT_TENANT,
    DEFAULT_TENANT_ID,
    MAX_COLLECTION_NAME_LENGTH,
    MULTITENANT_ENV_VAR,
    TENANT_HEADER,
    InvalidTenantError,
    TenantContext,
    get_current_tenant,
    is_multitenant_enabled,
    parse_collection_name,
    reset_current_tenant,
    resolve_collection_name,
    set_current_tenant,
    tenant_from_header,
    tenant_scope,
    validate_tenant_id,
)

pytestmark = pytest.mark.L1


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """每条用例默认清空多租户开关，保证「默认关闭」语义可复现。"""
    monkeypatch.delenv(MULTITENANT_ENV_VAR, raising=False)


@pytest.fixture
def multitenant_on(monkeypatch):
    """开启多租户开关。"""
    monkeypatch.setenv(MULTITENANT_ENV_VAR, "1")


# ========== 1. validate_tenant_id ==========

@pytest.mark.parametrize("value", ["acme", "acme-corp", "a", "tenant_1", "t1", "0a9"])
def test_validate_tenant_id_valid(value):
    assert validate_tenant_id(value) == value


@pytest.mark.parametrize(
    "value",
    [
        "",                # 空串
        "   ",             # 纯空白
        None,              # None
        "../etc",          # 路径穿越
        "a/b",             # 斜杠
        "a\\b",            # 反斜杠
        "a:b",             # 冒号
        "a b",             # 空格
        "中文",             # 非 ASCII
        "a" * 65,          # 超长
        "-abc",            # 以 - 开头
        "abc_",            # 以 _ 结尾
        "_abc",            # 以 _ 开头
        "abc-",            # 以 - 结尾
        "a.b",             # 点号
        "a@b",             # 特殊字符
    ],
)
def test_validate_tenant_id_invalid(value):
    with pytest.raises(InvalidTenantError):
        validate_tenant_id(value)


def test_validate_tenant_id_lowercases():
    assert validate_tenant_id("ACME") == "acme"
    assert validate_tenant_id("Acme-Corp") == "acme-corp"


def test_validate_tenant_id_strips_whitespace():
    assert validate_tenant_id("  acme  ") == "acme"


def test_validate_tenant_id_max_length_ok():
    """恰好 64 字符应通过。"""
    assert validate_tenant_id("a" * 64) == "a" * 64


def test_validate_tenant_id_rejects_non_string():
    with pytest.raises(InvalidTenantError):
        validate_tenant_id(123)


def test_error_message_does_not_echo_full_input():
    """异常消息不得回显完整原始输入，且换行需转义（防日志注入）。"""
    payload = "X" * 200 + "\nINJECTED"
    with pytest.raises(InvalidTenantError) as exc:
        validate_tenant_id(payload)
    message = str(exc.value)
    assert payload not in message
    assert "\n" not in message
    assert len(message) < 200


# ========== 2. TenantContext ==========

def test_tenant_context_normalizes_id():
    ctx = TenantContext(tenant_id="  ACME  ")
    assert ctx.tenant_id == "acme"


def test_tenant_context_is_frozen():
    ctx = TenantContext(tenant_id="acme")
    with pytest.raises(Exception):
        ctx.tenant_id = "other"  # type: ignore[misc]


def test_tenant_context_invalid_id_raises():
    with pytest.raises(InvalidTenantError):
        TenantContext(tenant_id="a/b")


def test_tenant_context_is_default_flag():
    assert TenantContext(tenant_id=DEFAULT_TENANT_ID).is_default is True
    assert TenantContext(tenant_id="acme").is_default is False


def test_tenant_context_optional_fields():
    ctx = TenantContext(tenant_id="acme", display_name="Acme", metadata={"tier": "pro"})
    assert ctx.display_name == "Acme"
    assert ctx.metadata == {"tier": "pro"}


# ========== 3. contextvars 上下文 ==========

def test_get_current_tenant_defaults_to_default():
    ctx = get_current_tenant()
    assert ctx.tenant_id == DEFAULT_TENANT_ID
    assert ctx.is_default is True


def test_set_and_reset_current_tenant():
    token = set_current_tenant("acme")
    try:
        assert get_current_tenant().tenant_id == "acme"
    finally:
        reset_current_tenant(token)
    assert get_current_tenant().is_default is True


def test_set_current_tenant_accepts_context_object():
    token = set_current_tenant(TenantContext(tenant_id="acme"))
    try:
        assert get_current_tenant().tenant_id == "acme"
    finally:
        reset_current_tenant(token)


def test_tenant_scope_restores_on_exit():
    with tenant_scope("acme") as ctx:
        assert ctx.tenant_id == "acme"
        assert get_current_tenant().tenant_id == "acme"
    assert get_current_tenant().is_default is True


def test_tenant_scope_nested():
    with tenant_scope("acme"):
        assert get_current_tenant().tenant_id == "acme"
        with tenant_scope("globex"):
            assert get_current_tenant().tenant_id == "globex"
        assert get_current_tenant().tenant_id == "acme"
    assert get_current_tenant().is_default is True


def test_tenant_scope_restores_on_exception():
    """scope 内抛异常时也必须还原，否则会污染后续请求。"""
    with pytest.raises(RuntimeError):
        with tenant_scope("acme"):
            assert get_current_tenant().tenant_id == "acme"
            raise RuntimeError("boom")
    assert get_current_tenant().is_default is True


def test_tenant_scope_invalid_tenant_raises():
    with pytest.raises(InvalidTenantError):
        with tenant_scope("../etc"):
            pass
    assert get_current_tenant().is_default is True


# ========== 4. 开关解析 ==========

def test_multitenant_disabled_by_default():
    assert is_multitenant_enabled() is False


@pytest.mark.parametrize("raw", ["1", "true", "TRUE", "yes", " Yes "])
def test_multitenant_enabled_truthy(monkeypatch, raw):
    monkeypatch.setenv(MULTITENANT_ENV_VAR, raw)
    assert is_multitenant_enabled() is True


@pytest.mark.parametrize("raw", ["0", "false", "no", "", "off", "maybe"])
def test_multitenant_enabled_falsy(monkeypatch, raw):
    monkeypatch.setenv(MULTITENANT_ENV_VAR, raw)
    assert is_multitenant_enabled() is False


def test_switch_is_read_every_call(monkeypatch):
    """开关必须每次调用重新读环境变量，不能模块级缓存。"""
    assert is_multitenant_enabled() is False
    monkeypatch.setenv(MULTITENANT_ENV_VAR, "1")
    assert is_multitenant_enabled() is True
    monkeypatch.setenv(MULTITENANT_ENV_VAR, "0")
    assert is_multitenant_enabled() is False


# ========== 5. resolve_collection_name ==========

def test_resolve_collection_name_disabled_returns_base():
    """向后兼容红线：开关关闭时必须原样返回。"""
    assert resolve_collection_name("docs") == "docs"
    assert resolve_collection_name("my_docs") == "my_docs"


def test_resolve_collection_name_disabled_ignores_tenant_scope():
    with tenant_scope("acme"):
        assert resolve_collection_name("docs") == "docs"


def test_resolve_collection_name_enabled_default_tenant(multitenant_on):
    assert resolve_collection_name("docs") == "docs"
    assert resolve_collection_name("docs", tenant_id=DEFAULT_TENANT_ID) == "docs"


def test_resolve_collection_name_enabled_non_default_tenant(multitenant_on):
    with tenant_scope("acme"):
        assert resolve_collection_name("docs") == "acme__docs"


def test_resolve_collection_name_explicit_tenant(multitenant_on):
    assert resolve_collection_name("docs", tenant_id="acme") == "acme__docs"
    assert resolve_collection_name("docs", tenant_id="ACME") == "acme__docs"


def test_resolve_collection_name_invalid_tenant(multitenant_on):
    with pytest.raises(InvalidTenantError):
        resolve_collection_name("docs", tenant_id="../etc")


@pytest.mark.parametrize("base", ["", "   ", None])
def test_resolve_collection_name_empty_base_raises(base):
    with pytest.raises(ValueError):
        resolve_collection_name(base)


def test_resolve_collection_name_too_long_raises(multitenant_on):
    long_base = "d" * MAX_COLLECTION_NAME_LENGTH
    with pytest.raises(ValueError):
        resolve_collection_name(long_base, tenant_id="acme")


def test_resolve_collection_name_just_under_limit(multitenant_on):
    # "acme" + "__" = 6 字符前缀
    base = "d" * (MAX_COLLECTION_NAME_LENGTH - 6)
    resolved = resolve_collection_name(base, tenant_id="acme")
    assert len(resolved) == MAX_COLLECTION_NAME_LENGTH


# ========== 6. parse_collection_name ==========

def test_parse_collection_name_without_prefix():
    assert parse_collection_name("docs") == (DEFAULT_TENANT_ID, "docs")


def test_parse_collection_name_single_underscore_base():
    """base_name 自带单下划线不应被误拆。"""
    assert parse_collection_name("my_docs") == (DEFAULT_TENANT_ID, "my_docs")


def test_parse_collection_name_with_prefix():
    assert parse_collection_name("acme__docs") == ("acme", "docs")


def test_parse_collection_name_prefix_and_underscore_base():
    assert parse_collection_name("acme__my_docs") == ("acme", "my_docs")


def test_parse_collection_name_roundtrip(multitenant_on):
    for tenant, base in [("acme", "docs"), ("acme-corp", "my_docs"), ("t1", "a_b_c")]:
        resolved = resolve_collection_name(base, tenant_id=tenant)
        assert parse_collection_name(resolved) == (tenant, base)


def test_parse_collection_name_roundtrip_default_tenant(multitenant_on):
    resolved = resolve_collection_name("my_docs")
    assert resolved == "my_docs"
    assert parse_collection_name(resolved) == (DEFAULT_TENANT_ID, "my_docs")


def test_parse_collection_name_invalid_prefix_treated_as_base():
    """前缀不是合法租户 ID 时，整体当作 base_name。"""
    assert parse_collection_name("__docs") == (DEFAULT_TENANT_ID, "__docs")
    assert parse_collection_name("acme__") == (DEFAULT_TENANT_ID, "acme__")


@pytest.mark.parametrize("name", ["", "   ", None])
def test_parse_collection_name_empty_raises(name):
    with pytest.raises(ValueError):
        parse_collection_name(name)


# ========== 7. HTTP 头解析 ==========

def test_tenant_header_constant():
    assert TENANT_HEADER == "X-Tenant-Id"


def test_tenant_from_header_none():
    assert tenant_from_header(None).tenant_id == DEFAULT_TENANT_ID


@pytest.mark.parametrize("raw", ["", "   "])
def test_tenant_from_header_blank(raw):
    assert tenant_from_header(raw).is_default is True


def test_tenant_from_header_valid():
    ctx = tenant_from_header("  ACME  ")
    assert ctx.tenant_id == "acme"
    assert ctx.is_default is False


@pytest.mark.parametrize("raw", ["../etc", "a/b", "a b", "中文", "a" * 65])
def test_tenant_from_header_invalid(raw):
    with pytest.raises(InvalidTenantError):
        tenant_from_header(raw)


def test_default_tenant_singleton_is_default():
    assert DEFAULT_TENANT.is_default is True
    assert DEFAULT_TENANT.tenant_id == DEFAULT_TENANT_ID


# ========== 8. contextvars 线程隔离性 ==========

def test_tenant_isolation_across_threads():
    """各线程设置各自租户，互不串味；新线程默认是空上下文（default）。"""
    def worker(tenant_id: str):
        # 新线程起始为空上下文，应当是默认租户
        before = get_current_tenant().tenant_id
        with tenant_scope(tenant_id):
            inside = get_current_tenant().tenant_id
        after = get_current_tenant().tenant_id
        return before, inside, after

    tenants = ["acme", "globex", "initech", "umbrella"]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(worker, tenants))

    for tenant_id, (before, inside, after) in zip(tenants, results):
        assert before == DEFAULT_TENANT_ID
        assert inside == tenant_id
        assert after == DEFAULT_TENANT_ID

    # 主线程不受子线程影响
    assert get_current_tenant().is_default is True


def test_main_thread_tenant_not_leaked_into_worker():
    """主线程设置的租户不会自动传播到新线程（contextvars 语义）。"""
    def worker() -> str:
        return get_current_tenant().tenant_id

    with tenant_scope("acme"):
        assert get_current_tenant().tenant_id == "acme"
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            observed = pool.submit(worker).result()

    assert observed == DEFAULT_TENANT_ID
