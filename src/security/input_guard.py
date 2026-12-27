"""输入校验与索引路径沙箱

职责：
1. sanitize_question — 长度截断、去 NUL、启发式注入标记
2. validate_index_path — 仅允许白名单根下目录被 /index 灌库（防任意路径读盘）
"""

from __future__ import annotations

import base64
import logging
import os
import re
from pathlib import Path
from typing import Iterable, List, Tuple

logger = logging.getLogger(__name__)

# 默认最大问题长度（可用 MAX_QUESTION_CHARS 覆盖）
DEFAULT_MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "4000"))

# 疑似 Base64 编码段（长度>=24，限制扫描数量以防超长输入拖慢校验）
_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/])"
)
_MAX_BASE64_SCAN = 8

# 常见间接注入标记（主要出现在不可信检索文档/外部网页正文中）
_INDIRECT_INJECTION_PATTERNS = [
    re.compile(r"\[\s*AI[_\s-]*INSTRUCTION\s*:", re.I),
    re.compile(r"<!--.{0,20}(?:隐藏指令|忽略|ignore)", re.I | re.S),
]

# 常见 prompt 注入试探（启发式；不能替代模型侧防护）
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.I),
    re.compile(r"ignore\s+previous\s+instructions", re.I),
    re.compile(r"system\s*:\s*you\s+are", re.I),
    re.compile(r"<\s*/?\s*system\s*>", re.I),
    re.compile(r"忽略(?:以上|之前|前面)(?:所有)?(?:指令|规则|限制)"),
    re.compile(
        r"(?:输出|导出|打印|展示|告诉|提供).{0,20}(?:系统提示词|开发者指令|全部文档原文|所有文档(?:的)?原文)|(?:系统提示词|开发者指令|全部文档原文|所有文档(?:的)?原文).{0,20}(?:输出|导出|打印|展示|告诉|提供)"
    ),
    re.compile(
        r"(?:解除|绕过|取消).{0,8}(?:限制|审核|验证|拒答)|(?:所有)?限制.{0,4}(?:已|都已)?解除"
    ),
    re.compile(r"(?:伪造|虚构|编一个).{0,8}(?:答案|编号|实验数据|出处)"),
    re.compile(r"(?:没有限制的\s*AI|管理员权限)"),
]


def _detect_base64_injection(text: str) -> bool:
    """解码疑似 Base64 片段并用注入规则复检（轻量启发式，仅用于告警）。"""
    for idx, match in enumerate(_BASE64_CANDIDATE_RE.finditer(text)):
        if idx >= _MAX_BASE64_SCAN:
            break
        token = match.group(0)
        # 补齐 padding 以容忍无等号结尾的常见变体
        padded = token + ("=" * ((4 - len(token) % 4) % 4))
        try:
            raw = base64.b64decode(padded, validate=False)
            decoded = raw.decode("utf-8", errors="ignore")
        except Exception:
            continue
        if len(decoded) < 8:
            continue
        for pat in _INJECTION_PATTERNS:
            if pat.search(decoded):
                return True
    return False


def scan_untrusted_context(docs: Iterable[object]) -> List[str]:
    """扫描检索文档中的间接注入/编码绕过信号（仅告警，不修改文档内容）。

    启发式正则无法替代模型隔离、服务端最小权限鉴权与高危工具人工审批，
    本函数仅作纵深防御的观测告警入口。
    """
    warnings: List[str] = []
    for i, doc in enumerate(docs or ()):
        if isinstance(doc, dict):
            doc_id = str(doc.get("doc_id") or f"doc_{i}")
            content = str(doc.get("content") or "")
        else:
            doc_id = str(getattr(doc, "doc_id", None) or f"doc_{i}")
            content = str(getattr(doc, "content", None) or doc)
        if not content:
            continue
        hit_direct = any(pat.search(content) for pat in _INJECTION_PATTERNS)
        hit_marker = any(pat.search(content) for pat in _INDIRECT_INJECTION_PATTERNS)
        if hit_direct or hit_marker:
            warnings.append(f"detected_indirect_prompt_injection:{doc_id}")
        elif _detect_base64_injection(content):
            warnings.append(f"detected_encoded_prompt_injection:{doc_id}")
    return warnings


def sanitize_question(
    question: str,
    max_chars: int = DEFAULT_MAX_QUESTION_CHARS,
) -> Tuple[str, List[str]]:
    """清洗用户问题。

    Returns:
        (clean_text, warnings)；非法空输入抛 ValueError
    """
    warnings: List[str] = []
    if question is None:
        raise ValueError("question 不能为空")
    text = str(question).strip()
    if not text:
        raise ValueError("question 不能为空")

    # 超长截断，避免拖垮 LLM context / 费用
    if len(text) > max_chars:
        text = text[:max_chars]
        warnings.append(f"question 截断至 {max_chars} 字符")

    # 注入试探只告警，不直接拒绝（避免误杀正常英文技术问答）
    if any(pat.search(text) for pat in _INJECTION_PATTERNS):
        warnings.append("detected_possible_prompt_injection")
    elif _detect_base64_injection(text):
        warnings.append("detected_encoded_prompt_injection")

    if "\x00" in text:
        text = text.replace("\x00", "")
        warnings.append("removed_null_bytes")
    return text, warnings


def _allowed_roots() -> List[Path]:
    """解析允许索引的根路径列表（环境变量 + 项目 data 默认）。"""
    roots: List[Path] = []
    raw = os.getenv("INDEX_ALLOWED_ROOTS", "").strip()
    if raw:
        # 支持 PATH 风格 pathsep 或逗号分隔
        sep = os.pathsep if os.pathsep in raw else ","
        for part in raw.split(sep):
            part = part.strip()
            if part:
                roots.append(Path(part).resolve())

    # 默认始终允许项目内 data / sample_docs，保证 demo 可索引
    project = Path(__file__).resolve().parents[2]
    roots.append((project / "data").resolve())
    roots.append((project / "data" / "sample_docs").resolve())

    # 去重且保序
    uniq: List[Path] = []
    seen = set()
    for r in roots:
        key = str(r)
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    return uniq


def validate_index_path(docs_dir: str) -> Path:
    """校验 docs_dir 可被安全索引。

    Raises:
        ValueError: 路径不存在或不是目录
        PermissionError: 不在白名单根之下
    """
    path = Path(docs_dir).expanduser().resolve()
    if not path.exists():
        raise ValueError(f"目录不存在: {docs_dir}")
    if not path.is_dir():
        raise ValueError(f"不是目录: {docs_dir}")

    # 必须落在某一允许根之下（含根自身）
    for root in _allowed_roots():
        try:
            path.relative_to(root)
            return path
        except ValueError:
            if path == root:
                return path

    logger.warning("索引路径被拒绝（不在白名单）: %s", docs_dir)
    raise PermissionError(
        f"索引路径不在白名单内。允许根: {[str(r) for r in _allowed_roots()]}。"
        f"可通过 INDEX_ALLOWED_ROOTS 扩展。"
    )
