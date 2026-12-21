"""PII 脱敏模块单元测试（L1：纯逻辑，不依赖 Qdrant / LLM / 网络）

覆盖：各 PII 类型正例 + partial/full 遮蔽格式、误伤负例、重叠仲裁、
递归 redact_dict、日志 Filter 健壮性、环境变量开关。

注：全部使用明显虚构的测试数据，不含任何真实个人信息。
"""
import logging

import pytest

from src.observability.pii import (
    ENV_PII_ENABLED,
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

pytestmark = pytest.mark.L1


# ========== 测试夹具（虚构数据） ==========

EMAIL = "zhangsan@example.com"
PHONE = "13812348888"
ID18 = "110101199001011234"
ID15 = "110101900101123"
BANK19 = "6222021234567890123"
IPV4 = "192.168.1.1"


@pytest.fixture()
def partial_r() -> PIIRedactor:
    return PIIRedactor(mask_style="partial")


@pytest.fixture()
def full_r() -> PIIRedactor:
    return PIIRedactor(mask_style="full")


# ========== 1. 各类型正例：检出 + 两种遮蔽格式 ==========

def test_email_detect_and_mask(partial_r, full_r):
    matches = partial_r.detect(f"请联系 {EMAIL} 处理")
    assert len(matches) == 1
    assert matches[0].pii_type is PIIType.EMAIL
    assert matches[0].raw == EMAIL
    assert partial_r.redact(EMAIL) == "zh***@example.com"
    assert full_r.redact(EMAIL) == "[REDACTED_EMAIL]"


def test_phone_cn_detect_and_mask(partial_r, full_r):
    matches = partial_r.detect(f"手机{PHONE}，请查收")
    assert [m.pii_type for m in matches] == [PIIType.PHONE_CN]
    assert partial_r.redact(PHONE) == "138****8888"
    assert full_r.redact(PHONE) == "[REDACTED_PHONE_CN]"


def test_phone_cn_with_country_code(partial_r):
    assert partial_r.redact(f"+86{PHONE}") == "+86138****8888"


def test_id_card_18_detect_and_mask(partial_r, full_r):
    matches = partial_r.detect(f"身份证号：{ID18}。")
    assert [m.pii_type for m in matches] == [PIIType.ID_CARD_CN]
    assert partial_r.redact(ID18) == "110101********1234"
    assert full_r.redact(ID18) == "[REDACTED_ID_CARD_CN]"


def test_id_card_15_detect_and_mask(partial_r):
    matches = partial_r.detect(f"旧版证件 {ID15} 已失效")
    assert [m.pii_type for m in matches] == [PIIType.ID_CARD_CN]
    assert partial_r.redact(ID15) == ID15[:6] + "*" * (len(ID15) - 10) + ID15[-4:]


def test_bank_card_detect_and_mask(partial_r, full_r):
    matches = partial_r.detect(f"卡号 {BANK19}")
    assert [m.pii_type for m in matches] == [PIIType.BANK_CARD]
    assert partial_r.redact(BANK19) == BANK19[:4] + "*" * (len(BANK19) - 8) + BANK19[-4:]
    assert full_r.redact(BANK19) == "[REDACTED_BANK_CARD]"


def test_ipv4_detect_and_mask(partial_r, full_r):
    matches = partial_r.detect(f"来源地址{IPV4}访问")
    assert [m.pii_type for m in matches] == [PIIType.IPV4]
    assert partial_r.redact(IPV4) == "192.168.*.*"
    assert full_r.redact(IPV4) == "[REDACTED_IPV4]"


def test_api_key_sk_prefix(partial_r, full_r):
    raw = "sk-abcd1234efgh5678"
    assert [m.pii_type for m in partial_r.detect(raw)] == [PIIType.API_KEY]
    assert partial_r.redact(raw) == "sk-ab***"
    assert full_r.redact(raw) == "[REDACTED_API_KEY]"


def test_api_key_bearer(partial_r):
    out = partial_r.redact("Authorization: Bearer abcdef1234567890")
    assert out == "Authorization: Bearer ab***"
    assert "abcdef1234567890" not in out


def test_api_key_kv_form(partial_r, full_r):
    raw = "api_key=sk-1234567890abcdef"
    assert [m.pii_type for m in partial_r.detect(raw)] == [PIIType.API_KEY]
    assert partial_r.redact(raw) == "api_key=sk***"
    assert full_r.redact(raw) == "[REDACTED_API_KEY]"


def test_url_credential(partial_r, full_r):
    raw = "postgresql://admin:s3cr3tpass@db.internal:5432/deeprag"
    matches = partial_r.detect(raw)
    assert [m.pii_type for m in matches] == [PIIType.URL_CREDENTIAL]
    out = partial_r.redact(raw)
    assert out == "postgresql://admin:***@db.internal:5432/deeprag"
    assert "s3cr3tpass" not in out
    assert full_r.redact(raw).startswith("[REDACTED_URL_CREDENTIAL]")


def test_multiple_pii_single_pass(partial_r):
    """多处 PII 一次扫描替换，位置与顺序均不错乱。"""
    text = f"用户 {EMAIL} 手机 {PHONE} 登录自 {IPV4}"
    assert partial_r.redact(text) == "用户 zh***@example.com 手机 138****8888 登录自 192.168.*.*"


# ========== 2. 误伤负例：这些内容一律不得被改写 ==========

NEGATIVE_SAMPLES = [
    "12345",
    "1234567",
    "2026-08-08",
    "v1.12.0",
    "localhost:6333",
    "http://localhost:6333/collections",
    "向量维度 768",
    "本次调用成本 $0.03",
    "chunk_size=512, top_k=5",
    "耗时 1234 ms，命中 20 条结果",
    "订单号 202608081234 已创建",
    "版本 v1.12.0 于 2026-08-08 发布，端口 localhost:6333",
    "DeepRAG 是一个中文 Agentic RAG 系统，支持多路召回与重排序。",
]


@pytest.mark.parametrize("sample", NEGATIVE_SAMPLES)
def test_negative_samples_untouched(partial_r, sample):
    assert partial_r.detect(sample) == []
    assert partial_r.redact(sample) == sample


@pytest.mark.parametrize("sample", NEGATIVE_SAMPLES)
def test_negative_samples_untouched_full_style(full_r, sample):
    assert full_r.redact(sample) == sample


def test_phone_not_matched_inside_longer_digits(partial_r):
    """18 位身份证中间的 11 位片段不得被误判为手机号（边界断言生效）。"""
    types = {m.pii_type for m in partial_r.detect(ID18)}
    assert PIIType.PHONE_CN not in types
    assert types == {PIIType.ID_CARD_CN}


def test_empty_and_non_string_inputs(partial_r):
    assert partial_r.redact("") == ""
    assert partial_r.detect("") == []
    assert partial_r.detect(None) == []  # type: ignore[arg-type]
    assert partial_r.redact(None) is None  # type: ignore[arg-type]


# ========== 3. 重叠仲裁 ==========

def test_overlap_id_card_beats_bank_card(partial_r):
    """18 位身份证与银行卡正则命中同一区间时，保留更具体的身份证。"""
    matches = partial_r.detect(f"证件 {ID18} 备案")
    assert len(matches) == 1
    assert matches[0].pii_type is PIIType.ID_CARD_CN
    assert isinstance(matches[0], PIIMatch)
    assert matches[0].end - matches[0].start == 18


def test_detect_results_sorted_and_disjoint(partial_r):
    text = f"{EMAIL} / {PHONE} / {ID18} / {IPV4}"
    matches = partial_r.detect(text)
    assert len(matches) == 4
    starts = [m.start for m in matches]
    assert starts == sorted(starts)
    for prev, cur in zip(matches, matches[1:]):
        assert prev.end <= cur.start


# ========== 4. redact_dict 递归 ==========

def test_redact_dict_nested_structure(partial_r):
    payload = {
        "hits": [
            {"text": f"联系人 {EMAIL}", "score": 0.93},
            {"text": f"电话 {PHONE}", "meta": {"ip": IPV4, "page": 3}},
        ],
        "trace_id": "abc-123",
    }
    out = partial_r.redact_dict(payload)
    assert out["hits"][0]["text"] == "联系人 zh***@example.com"
    assert out["hits"][0]["score"] == 0.93
    assert out["hits"][1]["text"] == "电话 138****8888"
    assert out["hits"][1]["meta"]["ip"] == "192.168.*.*"
    assert out["hits"][1]["meta"]["page"] == 3
    assert out["trace_id"] == "abc-123"
    # 原对象不被就地修改
    assert payload["hits"][0]["text"] == f"联系人 {EMAIL}"


def test_redact_dict_keys_not_modified(partial_r):
    out = partial_r.redact_dict({PHONE: "value", "email": EMAIL})
    assert PHONE in out  # key 原样保留
    assert out["email"] == "zh***@example.com"


def test_redact_dict_non_string_values_passthrough(partial_r):
    obj = {"n": 123456, "f": 0.03, "b": True, "none": None, "set": {1, 2}}
    out = partial_r.redact_dict(obj)
    assert out == obj


def test_redact_dict_handles_tuple_and_list(partial_r):
    out = partial_r.redact_dict((["a", PHONE], (EMAIL,)))
    assert isinstance(out, tuple)
    assert out[0] == ["a", "138****8888"]
    assert isinstance(out[1], tuple)
    assert out[1][0] == "zh***@example.com"


def test_redact_dict_max_depth(partial_r):
    assert partial_r.redact_dict({"a": EMAIL}, max_depth=0) == {"a": EMAIL}
    assert partial_r.redact_dict({"a": EMAIL}, max_depth=1)["a"] == "zh***@example.com"

    node = {"leaf": EMAIL}
    for _ in range(12):
        node = {"child": node}
    out = partial_r.redact_dict(node)  # 默认 max_depth=8，深层原样返回
    cursor = out
    for _ in range(12):
        cursor = cursor["child"]
    assert cursor["leaf"] == EMAIL


def test_redact_dict_self_reference_no_infinite_recursion(partial_r):
    d = {"email": EMAIL}
    d["self"] = d  # 自引用
    out = partial_r.redact_dict(d)  # 不应抛 RecursionError
    assert out["email"] == "zh***@example.com"


# ========== 5. 配置项：enabled_types / placeholder / mask_style ==========

def test_enabled_types_subset():
    r = PIIRedactor(enabled_types=[PIIType.EMAIL])
    text = f"{EMAIL} {PHONE}"
    assert r.redact(text) == f"zh***@example.com {PHONE}"
    assert r.enabled_types == (PIIType.EMAIL,)


def test_placeholder_overrides_mask():
    r = PIIRedactor(placeholder="<PII>")
    assert r.redact(f"手机 {PHONE}") == "手机 <PII>"


def test_invalid_mask_style_raises():
    with pytest.raises(ValueError):
        PIIRedactor(mask_style="partial_full")


def test_stats_counts_by_type():
    r = PIIRedactor()
    assert r.stats() == {}
    r.redact(f"{EMAIL} {PHONE}")
    r.redact(EMAIL)
    assert r.stats() == {PIIType.EMAIL.value: 2, PIIType.PHONE_CN.value: 1}
    r.reset_stats()
    assert r.stats() == {}


def test_module_level_helpers():
    assert redact_text(PHONE) == "138****8888"
    assert redact_obj({"a": [EMAIL]})["a"][0] == "zh***@example.com"
    assert isinstance(pii_redactor, PIIRedactor)


# ========== 6. 日志 Filter ==========

def _make_record(msg, args=None) -> logging.LogRecord:
    return logging.LogRecord(
        name="test.pii", level=logging.INFO, pathname=__file__, lineno=1,
        msg=msg, args=args, exc_info=None,
    )


def test_log_filter_masks_record_msg():
    flt = PIIRedactingFilter(redactor=PIIRedactor())
    record = _make_record(f"用户 {EMAIL} 登录")
    assert flt.filter(record) is True
    assert record.msg == "用户 zh***@example.com 登录"


def test_log_filter_masks_record_args():
    flt = PIIRedactingFilter(redactor=PIIRedactor())
    record = _make_record("联系方式 %s / %s", (PHONE, 42))
    assert flt.filter(record) is True
    assert record.args == ("138****8888", 42)
    assert record.getMessage() == "联系方式 138****8888 / 42"


def test_log_filter_masks_dict_args():
    flt = PIIRedactingFilter(redactor=PIIRedactor())
    record = _make_record("%(who)s", {"who": EMAIL, "n": 1})
    assert flt.filter(record) is True
    assert record.args == {"who": "zh***@example.com", "n": 1}


def test_log_filter_never_raises_on_bad_input():
    flt = PIIRedactingFilter(redactor=PIIRedactor())
    assert flt.filter(object()) is True  # type: ignore[arg-type]
    assert flt.filter(_make_record(object())) is True  # 非字符串 msg 原样放行


def test_log_filter_never_raises_when_redactor_explodes():
    class _Boom:
        def redact(self, text):
            raise RuntimeError("boom")

    flt = PIIRedactingFilter(redactor=_Boom())  # type: ignore[arg-type]
    record = _make_record(f"{EMAIL}")
    assert flt.filter(record) is True
    assert record.msg == "[PII_REDACT_FAILED]"  # 强失败闭环：保留日志条目且绝不放行未脱敏原文
    assert record.args is None


# ========== 7. 环境变量开关 ==========

@pytest.mark.parametrize(
    "value,expected",
    [
        ("1", True), ("true", True), ("TRUE", True), ("Yes", True),
        ("on", True), (" 1 ", True),
        ("0", False), ("false", False), ("no", False), ("", False), ("off", False),
    ],
)
def test_is_pii_redaction_enabled_parsing(monkeypatch, value, expected):
    monkeypatch.setenv(ENV_PII_ENABLED, value)
    assert is_pii_redaction_enabled() is expected


def test_is_pii_redaction_enabled_default_off(monkeypatch):
    monkeypatch.delenv(ENV_PII_ENABLED, raising=False)
    assert is_pii_redaction_enabled() is False


def test_install_filter_returns_none_when_disabled(monkeypatch):
    monkeypatch.setenv(ENV_PII_ENABLED, "0")
    logger = logging.getLogger("test.pii.disabled")
    assert install_pii_log_filter(logger) is None
    assert not any(isinstance(f, PIIRedactingFilter) for f in logger.filters)


def test_install_filter_is_idempotent(monkeypatch):
    monkeypatch.setenv(ENV_PII_ENABLED, "1")
    logger = logging.getLogger("test.pii.install")
    try:
        first = install_pii_log_filter(logger)
        second = install_pii_log_filter(logger)
        assert isinstance(first, PIIRedactingFilter)
        assert first is second  # 幂等：不重复安装
        assert sum(isinstance(f, PIIRedactingFilter) for f in logger.filters) == 1
    finally:
        for f in list(logger.filters):
            if isinstance(f, PIIRedactingFilter):
                logger.removeFilter(f)
