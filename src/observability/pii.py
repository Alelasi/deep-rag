"""
PII（个人敏感信息）脱敏模块

用途：
1. 日志输出兜底遮蔽（logging.Filter，防止手机号/密钥写进日志文件）
2. 检索结果 / API 响应返回前的兜底遮蔽（redact_text / redact_obj）

设计要点（生产化）：
- 纯标准库实现（re / logging / os / threading / dataclasses / enum / typing），无第三方依赖。
- 所有正则在模块加载时 `re.compile` 预编译，热路径零编译开销。
- **误伤控制优先**：所有正则均带 ASCII 边界断言（`(?<!\\d)` / `(?<![A-Za-z0-9_-])`），
  而不用 `\\b`——因为中文字符也是 `\\w`，`\\b` 在「邮箱zhangsan@x.com」这类中英混排
  文本里会失效（漏检）。普通数字、版本号、端口、维度、金额一律不动。
- 一次扫描完成替换：`detect()` 先产出「按 start 升序且互不重叠」的匹配列表，
  `redact()` 再按区间拼接字符串，避免多次 `re.sub` 造成的偏移错乱与二次遮蔽。
- 重叠仲裁：长度优先，长度相同时按类型特异度优先（18 位身份证 > 银行卡）。
- 线程安全：统计计数用 `threading.Lock` 保护（API 多线程调用）。
- 日志 Filter 永不抛异常：出错就原样放行，绝不打挂日志系统。
- 向后兼容：环境变量 `PII_REDACTION_ENABLED` **默认关闭**，只控制日志 filter 的
  自动安装；显式调用 `PIIRedactor.redact()` 始终生效。

使用方式：
```python
from src.observability.pii import redact_text, redact_obj, install_pii_log_filter

# 1) 文本兜底
redact_text("联系 13812348888 或 zhangsan@example.com")
# -> '联系 138****8888 或 zh***@example.com'

# 2) 结构化结果兜底（递归 dict / list / tuple）
redact_obj({"user": {"phone": "13812348888"}, "score": 0.93})

# 3) 全局日志脱敏（需 PII_REDACTION_ENABLED=1）
install_pii_log_filter()
```
"""

from __future__ import annotations

import logging
import os
import re
import threading
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, Iterable, List, Optional, Pattern, Tuple

log = logging.getLogger(__name__)


# ========== 1. PII 类型 ==========


class PIIType(str, Enum):
    """PII 类型枚举（继承 str，可直接作为 dict key / JSON 值使用）。"""

    EMAIL = "email"
    PHONE_CN = "phone_cn"
    ID_CARD_CN = "id_card_cn"
    BANK_CARD = "bank_card"
    IPV4 = "ipv4"
    API_KEY = "api_key"
    URL_CREDENTIAL = "url_credential"


@dataclass
class PIIMatch:
    """一次 PII 命中：类型 + 原文区间 [start, end) + 原文片段。"""

    pii_type: PIIType
    start: int
    end: int
    raw: str


# ========== 2. 正则表（模块加载时预编译） ==========

# 说明：统一使用 ASCII 字符类边界断言，而非 \b。
# 原因：中文属于 \w，"邮箱zhangsan@x.com" 中「箱」与「z」之间不存在 \b 边界，
#       用 \b 会导致漏检；而 (?<![A-Za-z0-9._%+-]) 只排除 ASCII 邻接，中文可正常放行。

# 邮箱：本地部分 + @ + 至少一级域名。前后断言防止把 "a.b@c.d" 的一部分截断匹配。
_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+\-])"
    r"[A-Za-z0-9._%+\-]{1,64}"
    r"@"
    r"[A-Za-z0-9\-]{1,63}(?:\.[A-Za-z0-9\-]{1,63})+"
    r"(?![A-Za-z0-9\-])"
)

# 中国大陆手机号：1[3-9] + 9 位数字，可带 +86 前缀。
# (?<![\d+]) / (?!\d) 是关键：保证 11 位数字串两端不是数字，
# 从而 18 位身份证、16-19 位银行卡的中间片段绝不会被误判成手机号。
_PHONE_CN_RE = re.compile(r"(?<![\d+])(?:\+?86[-\s]?)?1[3-9]\d{9}(?!\d)")

# 18 位身份证：6 位地区码 + 8 位出生日期（严格校验年月日）+ 3 位顺序码 + 1 位校验位（含 X）。
# 严格的日期结构大幅降低把随机 18 位数字误判为身份证的概率。
_ID_CARD_18_RE = re.compile(
    r"(?<![0-9A-Za-z])"
    r"\d{6}"
    r"(?:18|19|20)\d{2}"
    r"(?:0[1-9]|1[0-2])"
    r"(?:0[1-9]|[12]\d|3[01])"
    r"\d{3}[0-9Xx]"
    r"(?![0-9A-Za-z])"
)

# 15 位旧版身份证：6 位地区码 + 6 位 YYMMDD + 3 位顺序码（无校验位）。
_ID_CARD_15_RE = re.compile(
    r"(?<![0-9A-Za-z])"
    r"\d{6}"
    r"\d{2}"
    r"(?:0[1-9]|1[0-2])"
    r"(?:0[1-9]|[12]\d|3[01])"
    r"\d{3}"
    r"(?![0-9A-Za-z])"
)

# 银行卡：连续 16-19 位数字。下限 16 位保证 12345 / 1234567 / 20260808 这类普通数字不被误伤；
# 与 18 位身份证的重叠交由 detect() 的特异度仲裁处理（身份证优先）。
_BANK_CARD_RE = re.compile(r"(?<!\d)\d{16,19}(?!\d)")

# IPv4：四段合法八位组。
# 左侧 (?<![A-Za-z0-9_\-]) 防止把版本号 v1.12.0.3 / 标识符 a1.2.3.4 当成 IP；
# 左侧 (?<![\d.]) 与右侧 (?!\d)(?!\.\d) 防止截取更长点分数字串的一部分。
# 注意不能用 (?<![\w.])：那会让「地址192.168.1.1」因中文邻接而漏检。
_IPV4_RE = re.compile(
    r"(?<![\d.])(?<![A-Za-z0-9_\-])"
    r"(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)"
    r"(?:\.(?:25[0-5]|2[0-4]\d|1\d{2}|[1-9]?\d)){3}"
    r"(?!\d)(?!\.\d)(?![A-Za-z0-9_\-])"
)

# API Key 形态一：常见网关与云厂商前缀密钥（OpenAI / Groq / Cerebras / Google / Cloudflare 等）。
_API_KEY_PREFIX_RE = re.compile(
    r"(?<![A-Za-z0-9_\-])"
    r"(?:(?:sk|rk|pk|csk|ms)-[A-Za-z0-9_\-]{8,}|(?:gsk|cfut|cfat)_[A-Za-z0-9_\-]{8,}|AIza[A-Za-z0-9_\-]{20,})"
    r"(?![A-Za-z0-9_\-])"
)

# API Key 形态二：Authorization: Bearer <token>。
# 用 ASCII 前断言替代 \b，避免「鉴权Bearer xxx」漏检。
_API_KEY_BEARER_RE = re.compile(r"(?<![A-Za-z0-9_])[Bb]earer\s+[A-Za-z0-9._\-+/=]{8,}")

# API Key 形态三：key=value / key: value 及 JSON `"key": "value"` 形式的凭据。
# 值长度下限 6，防止 "token: 1234"、"port: 6333" 这类短数字被误伤；
# 键名白名单化，保证 "localhost:6333" 不会命中。
_API_KEY_KV_RE = re.compile(
    r"(?<![A-Za-z0-9_])"
    r"[\"']?(?:api[_\-]?key|apikey|access[_\-]?token|auth[_\-]?token|refresh[_\-]?token"
    r"|secret[_\-]?key|client[_\-]?secret|secret|password|passwd|pwd|token)[\"']?"
    r"\s*[=:]\s*"
    r"[\"']?[A-Za-z0-9._\-+/=$]{6,}[\"']?",
    re.IGNORECASE,
)

# URL 内嵌凭据：scheme://user:pass@host。
# [^\s:/@]+ 不跨越 '/'，因此 "http://localhost:6333/collections" 不会命中（无 @）。
_URL_CREDENTIAL_RE = re.compile(
    r"(?P<scheme>[A-Za-z][A-Za-z0-9+.\-]{0,15})://"
    r"(?P<user>[^\s:/@]{1,64}):(?P<pwd>[^\s:/@]{1,128})@"
)

# 类型 -> 正则列表（一个类型可有多条正则）
_PATTERNS: Tuple[Tuple[PIIType, Pattern[str]], ...] = (
    (PIIType.EMAIL, _EMAIL_RE),
    (PIIType.PHONE_CN, _PHONE_CN_RE),
    (PIIType.ID_CARD_CN, _ID_CARD_18_RE),
    (PIIType.ID_CARD_CN, _ID_CARD_15_RE),
    (PIIType.BANK_CARD, _BANK_CARD_RE),
    (PIIType.IPV4, _IPV4_RE),
    (PIIType.API_KEY, _API_KEY_PREFIX_RE),
    (PIIType.API_KEY, _API_KEY_BEARER_RE),
    (PIIType.API_KEY, _API_KEY_KV_RE),
    (PIIType.URL_CREDENTIAL, _URL_CREDENTIAL_RE),
)

# 重叠仲裁的特异度：数值越大越「具体」，同长度重叠时胜出。
# 身份证(100) > 银行卡(70)：18 位身份证与银行卡正则命中同一区间时保留身份证。
_TYPE_PRIORITY: Dict[PIIType, int] = {
    PIIType.ID_CARD_CN: 100,
    PIIType.URL_CREDENTIAL: 95,
    PIIType.API_KEY: 90,
    PIIType.EMAIL: 80,
    PIIType.BANK_CARD: 70,
    PIIType.PHONE_CN: 60,
    PIIType.IPV4: 50,
}

MASK_STYLES: Tuple[str, ...] = ("partial", "full")

# 环境变量真值集合
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

ENV_PII_ENABLED = "PII_REDACTION_ENABLED"


def is_pii_redaction_enabled() -> bool:
    """读取 `PII_REDACTION_ENABLED`，默认关闭（向后兼容）。

    `"1"` / `"true"` / `"yes"` / `"on"`（大小写不敏感、允许首尾空格）视为开启。
    仅控制日志 filter 是否自动安装，不影响显式调用 redact()。
    """
    raw = os.getenv(ENV_PII_ENABLED)
    if raw is None:
        return False
    return raw.strip().lower() in _TRUE_VALUES


# ========== 3. 局部遮蔽（partial）实现 ==========


def _mask_email(raw: str) -> str:
    """zhangsan@example.com -> zh***@example.com（保留域名便于排障）。"""
    local, _, domain = raw.partition("@")
    keep = local[:2] if len(local) > 2 else local[:1]
    return f"{keep}***@{domain}"


def _mask_phone(raw: str) -> str:
    """13812348888 -> 138****8888；带 +86 前缀时前缀原样保留。"""
    core = re.search(r"1[3-9]\d{9}$", raw)
    if not core:
        return "[REDACTED_PHONE_CN]"
    prefix = raw[: core.start()]
    digits = core.group(0)
    return f"{prefix}{digits[:3]}****{digits[-4:]}"


def _mask_keep_head_tail(raw: str, head: int, tail: int) -> str:
    """通用：保留前 head 后 tail，中间等长星号（长度不足时全星号）。"""
    if len(raw) <= head + tail:
        return "*" * len(raw)
    return f"{raw[:head]}{'*' * (len(raw) - head - tail)}{raw[-tail:]}"


def _mask_id_card(raw: str) -> str:
    """身份证保留前 6（地区码）后 4，中间全星号。"""
    return _mask_keep_head_tail(raw, 6, 4)


def _mask_bank_card(raw: str) -> str:
    """银行卡保留前 4（发卡行标识）后 4。"""
    return _mask_keep_head_tail(raw, 4, 4)


def _mask_ipv4(raw: str) -> str:
    """192.168.1.1 -> 192.168.*.*（保留网段，隐藏主机位）。"""
    parts = raw.split(".")
    if len(parts) != 4:
        return "[REDACTED_IPV4]"
    return f"{parts[0]}.{parts[1]}.*.*"


def _split_api_key(raw: str) -> Tuple[str, str]:
    """把密钥拆成「非敏感前缀」与「敏感体」，便于局部遮蔽时保留可辨识上下文。"""
    lowered = raw.lower()
    if lowered.startswith(("sk-", "rk-", "pk-")):
        return raw[:3], raw[3:]
    if lowered.startswith("bearer"):
        m = re.match(r"(?i)^(bearer\s+)(.*)$", raw, re.DOTALL)
        if m:
            return m.group(1), m.group(2)
    m2 = re.match(r"^([^=:]*[=:]\s*[\"']?)(.*)$", raw, re.DOTALL)
    if m2:
        return m2.group(1), m2.group(2)
    return "", raw


def _mask_api_key(raw: str) -> str:
    """api_key=sk-abcd1234 -> api_key=sk-***（保留键名与前缀，密钥体全部抹掉）。"""
    head, secret = _split_api_key(raw)
    secret = secret.rstrip("\"'")
    keep = secret[:2] if len(secret) > 8 else ""
    return f"{head}{keep}***"


def _mask_url_credential(raw: str) -> str:
    """http://admin:s3cr3t@host -> http://admin:***@host（只抹口令）。"""
    return _URL_CREDENTIAL_RE.sub(
        lambda m: f"{m.group('scheme')}://{m.group('user')}:***@", raw
    )


_PARTIAL_MASKERS = {
    PIIType.EMAIL: _mask_email,
    PIIType.PHONE_CN: _mask_phone,
    PIIType.ID_CARD_CN: _mask_id_card,
    PIIType.BANK_CARD: _mask_bank_card,
    PIIType.IPV4: _mask_ipv4,
    PIIType.API_KEY: _mask_api_key,
    PIIType.URL_CREDENTIAL: _mask_url_credential,
}


# ========== 4. 脱敏器 ==========


class PIIRedactor:
    """PII 检测与遮蔽器（线程安全的统计计数）。

    Args:
        enabled_types: 启用的 PII 类型集合；None 表示全部启用。
        mask_style: "partial"（保留可辨识头尾）或 "full"（整体替换为占位符）。
        placeholder: 自定义占位符；一旦指定，任何命中都统一替换为该字符串
            （对两种 mask_style 均生效）。
    """

    def __init__(
        self,
        enabled_types: Optional[Iterable[PIIType]] = None,
        mask_style: str = "partial",
        placeholder: Optional[str] = None,
    ) -> None:
        if mask_style not in MASK_STYLES:
            raise ValueError(
                f"mask_style 必须是 {MASK_STYLES} 之一，收到: {mask_style!r}"
            )

        if enabled_types is None:
            self.enabled_types: Tuple[PIIType, ...] = tuple(PIIType)
        else:
            # 去重且保持顺序；同时把字符串值规范化为 PIIType
            self.enabled_types = tuple(dict.fromkeys(PIIType(t) for t in enabled_types))

        self.mask_style: str = mask_style
        self.placeholder: Optional[str] = placeholder
        self._patterns: Tuple[Tuple[PIIType, Pattern[str]], ...] = tuple(
            (t, p) for (t, p) in _PATTERNS if t in self.enabled_types
        )
        self._lock = threading.Lock()
        self._counter: Dict[str, int] = {}

    # ---------- 检测 ----------

    def detect(self, text: str) -> List[PIIMatch]:
        """返回按 start 升序、互不重叠的命中列表。

        重叠仲裁：先按「区间长度降序 -> 类型特异度降序 -> 起点升序」排序，
        再贪心接受不与已接受区间相交的候选。因此 18 位身份证会压过同区间的银行卡。
        """
        if not isinstance(text, str) or not text:
            return []

        candidates: List[PIIMatch] = []
        for pii_type, pattern in self._patterns:
            for m in pattern.finditer(text):
                if m.start() == m.end():
                    continue
                candidates.append(PIIMatch(pii_type, m.start(), m.end(), m.group(0)))

        if not candidates:
            return []

        candidates.sort(
            key=lambda c: (
                -(c.end - c.start),
                -_TYPE_PRIORITY.get(c.pii_type, 0),
                c.start,
            )
        )

        accepted: List[PIIMatch] = []
        for cand in candidates:
            if any(cand.start < a.end and a.start < cand.end for a in accepted):
                continue  # 与已接受区间重叠，丢弃（更长/更具体的已经赢了）
            accepted.append(cand)

        accepted.sort(key=lambda c: c.start)
        return accepted

    # ---------- 遮蔽 ----------

    def _mask_one(self, match: PIIMatch) -> str:
        """单条命中的替换文本。"""
        if self.placeholder is not None:
            return self.placeholder
        if self.mask_style == "full":
            return f"[REDACTED_{match.pii_type.name}]"
        masker = _PARTIAL_MASKERS.get(match.pii_type)
        if masker is None:
            return f"[REDACTED_{match.pii_type.name}]"
        try:
            return masker(match.raw)
        except Exception:  # pragma: no cover - 兜底：局部遮蔽异常时退化为全遮蔽
            return f"[REDACTED_{match.pii_type.name}]"

    def redact(self, text: str) -> str:
        """一次扫描完成全部替换（无二次改写，不会偏移错乱）。

        显式调用时始终生效，不受 `PII_REDACTION_ENABLED` 影响。
        """
        if not isinstance(text, str) or not text:
            return text

        matches = self.detect(text)
        if not matches:
            return text

        pieces: List[str] = []
        cursor = 0
        counts: Dict[str, int] = {}
        for m in matches:
            pieces.append(text[cursor : m.start])
            pieces.append(self._mask_one(m))
            cursor = m.end
            counts[m.pii_type.value] = counts.get(m.pii_type.value, 0) + 1
        pieces.append(text[cursor:])

        with self._lock:
            for key, num in counts.items():
                self._counter[key] = self._counter.get(key, 0) + num

        return "".join(pieces)

    def redact_dict(self, obj: Any, max_depth: int = 8, _depth: int = 0) -> Any:
        """递归脱敏 dict / list / tuple / str，其它类型原样返回。

        - dict 的 key 不做脱敏（key 通常是字段名，改了会破坏下游解析）。
        - 超过 `max_depth` 层直接原样返回：既是性能保护，也能防御自引用结构
          （如 `d["self"] = d`）导致的无限递归。
        """
        if _depth > max_depth:
            return obj
        if isinstance(obj, str):
            return self.redact(obj)
        if isinstance(obj, dict):
            return {
                k: self.redact_dict(v, max_depth, _depth + 1) for k, v in obj.items()
            }
        if isinstance(obj, list):
            return [self.redact_dict(v, max_depth, _depth + 1) for v in obj]
        if isinstance(obj, tuple):
            return tuple(self.redact_dict(v, max_depth, _depth + 1) for v in obj)
        return obj

    # ---------- 统计 ----------

    def stats(self) -> Dict[str, int]:
        """累计脱敏次数按类型分布（副本，线程安全）。"""
        with self._lock:
            return dict(self._counter)

    def reset_stats(self) -> None:
        """清空统计计数（测试与周期性上报使用）。"""
        with self._lock:
            self._counter.clear()


# ========== 5. 全局单例与便捷函数 ==========

pii_redactor = PIIRedactor()


def redact_text(text: str) -> str:
    """使用全局单例脱敏文本。"""
    return pii_redactor.redact(text)


def redact_obj(obj: Any, max_depth: int = 8) -> Any:
    """使用全局单例递归脱敏任意结构（dict / list / tuple / str）。"""
    return pii_redactor.redact_dict(obj, max_depth=max_depth)


# ========== 6. 日志 Filter ==========


class PIIRedactingFilter(logging.Filter):
    """日志兜底脱敏 Filter：遮蔽 `record.msg` 与 `record.args` 中的字符串。

    契约：`filter()` **永不抛异常**，任何内部错误都原样放行（返回 True），
    避免脱敏逻辑把整个日志系统打挂。
    """

    def __init__(self, redactor: Optional[PIIRedactor] = None, name: str = "") -> None:
        super().__init__(name)
        self.redactor: PIIRedactor = redactor if redactor is not None else pii_redactor

    def filter(self, record: logging.LogRecord) -> bool:  # noqa: A003 - 覆写标准接口
        try:
            msg = getattr(record, "msg", None)
            if isinstance(msg, str):
                record.msg = self.redactor.redact(msg)

            args = getattr(record, "args", None)
            if isinstance(args, dict):
                record.args = {
                    k: (self.redactor.redact(v) if isinstance(v, str) else v)
                    for k, v in args.items()
                }
            elif isinstance(args, tuple):
                record.args = tuple(
                    self.redactor.redact(a) if isinstance(a, str) else a for a in args
                )
        except Exception:
            # 强失败闭环：保留日志条目避免打挂链路，但绝不放行可能含敏感信息的原文
            try:
                record.msg = "[PII_REDACT_FAILED]"
                record.args = None
            except Exception:
                pass
        return True


def install_pii_log_filter(
    logger: Optional[logging.Logger] = None,
    redactor: Optional[PIIRedactor] = None,
) -> Optional[PIIRedactingFilter]:
    """把 PII filter 安装到指定 logger（默认 root），幂等。

    Returns:
        安装（或已存在）的 filter 实例；若 `PII_REDACTION_ENABLED` 未开启则返回 None。

    注意：logging.Filter 挂在 logger 上只作用于直接记录到该 logger 的日志，
    子 logger 的记录向上传播时不会再过一遍父 logger 的 filter；
    如需全局覆盖，建议挂到各 Handler 或统一使用 root logger。
    """
    if not is_pii_redaction_enabled():
        return None

    target = logger if logger is not None else logging.getLogger()
    flt: Optional[PIIRedactingFilter] = None
    for existing in target.filters:
        if isinstance(existing, PIIRedactingFilter):
            flt = existing  # 幂等：已安装则复用
            break
    if flt is None:
        flt = PIIRedactingFilter(redactor=redactor)
        target.addFilter(flt)
    # 同步挂载到 target 的每个 Handler，确保子 logger 传播上来的记录也会被脱敏
    for h in list(getattr(target, "handlers", [])):
        if not any(isinstance(f, PIIRedactingFilter) for f in h.filters):
            h.addFilter(flt)
    log.debug("PII 日志脱敏 filter 已安装到 logger=%s (含 handlers)", target.name)
    return flt


__all__ = [
    "PIIType",
    "PIIMatch",
    "PIIRedactor",
    "PIIRedactingFilter",
    "pii_redactor",
    "redact_text",
    "redact_obj",
    "install_pii_log_filter",
    "is_pii_redaction_enabled",
    "ENV_PII_ENABLED",
    "MASK_STYLES",
]
