# -*- coding: utf-8 -*-
"""档 B 本地 FTS5 → Qdrant Cloud 扩库与 A/B 实测对比脚本（双通道合规版）。

支持四条向量化通道（均不硬编码密钥，按优先级读取 OS 环境变量 ->
`temp/.cloud_reindex.env` JSON -> `deep-rag/.env`）：
  - `siliconflow`   : 硅基流动免费 `BAAI/bge-m3`（1024d，国内直连，免代理；需实名且余额 >= 0）
  - `cf-gemma2`     : Cloudflare `@cf/google/embeddinggemma-2`（768/512/256/128d MRL，
                      154 Neurons/M tok，自动加官方 `title: ... | text: ...` 文档前缀）
  - `cf-m3`         : Cloudflare `@cf/baai/bge-m3`（1024d，1,075 Neurons/M tok 对照基线）
  - `openrouter-m3` : OpenRouter `baai/bge-m3`（1024d，付费高速/对齐基准，~$0.01/M tok）

三种运行模式：
  - `--mode dry-run` : 零网络读取本地 FTS5，做档 B 去重（MD5）+ 剔残片（>=80 字）+
                       「非 wiki2 按学科轮询优先 -> wiki2 轮询」排序，输出盘/内存估算。
  - `--mode probe`   : 抽样 N 条真实分块（默认 20），对所有已配密钥的通道做实时冒烟、
                       实测 tokens/char 成本核算、同模型跨厂商余弦对齐度与 6 组中文检索区分度对比。
  - `--mode run`     : 新建隔离集合（拒绝覆盖 `proj_*` 与 `multidisc_lite_m3`），
                       默认 `on_disk=True` + `SQ int8 (always_ram=True)`，
                       写入期 `indexing_threshold=0` 写完恢复 `20000`，
                       SQLite 断点续跑 + Cloudflare 每日 Neurons 自动刹车（默认 9,500）。
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
import uuid
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
TEMP_DIR = ROOT / "temp"
CLOUD_CFG_FILE = TEMP_DIR / ".cloud_reindex.env"
DOTENV_FILE = ROOT / ".env"

PROTECTED_COLLECTIONS = frozenset({"general_kb", "general_kb_m3", "multidisc_lite_m3"})
POINT_ID_NS = uuid.UUID("c4b7f8d2-5a31-4f8e-9b1c-8e2d6a1f0b93")

# 用于 --mode probe 衡量中文正负样本区分度的固定微基准（均来自常见百科概念）
PROBE_QA_PAIRS: List[Tuple[str, str, str]] = [
    (
        "深圳地铁65岁以上老年人免费乘车有什么限制？",
        "title: 深圳地铁 | text: 免费乘车政策（均不可用于地铁11号线的商务车厢）：年满65岁（含65岁）的老年人（户籍、国籍不限），可凭居民身份证或敬老优待证免费乘车。",
        "title: 健力 | text: 不同的健力组织所举行的竞赛有不同的规则，一些组织只允许使用单层聚酯纤维的卧推背心与硬拉背心。",
    ),
    (
        "什么是学术自由？",
        "title: 学术自由 | text: 学术自由指学术界进行学术活动的自由，指具专业资格的人士在他们胜任的范围内探索、发现、发表及讲授其所见真理，不受权威不当约束。",
        "title: 最终幻想XIV | text: 游戏使用兵装系统，角色所装备的武器决定其角色职业，分为战斗精英、魔法导师、能工巧匠与大地使者。",
    ),
    (
        "严复在中国近代思想史上的代表译作是什么？",
        "title: 严复 | text: 严复翻译赫胥黎《进化论与伦理学》并命名《天演论》，将物竞天择、适者生存思想引入近代中国。",
        "title: 标致汽车 | text: 标致是法国老牌汽车制造商，隶属于 Stellantis 集团，以狮标与城市轿车闻名。",
    ),
    (
        "通货膨胀为什么会侵蚀居民购买力？",
        "title: 通货膨胀 | text: 当货币供应增速长期高于商品服务供给增速时，一般物价水平持续上涨，同样面额的货币所能购买的实际商品减少。",
        "title: OpenMP | text: OpenMP 通过 #pragma omp parallel 等编译指示为 C/C++ 和 Fortran 程序提供共享内存多线程并行能力。",
    ),
]


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    model: str
    family: str  # "bge-m3" 或 "embeddinggemma-2"
    default_dim: int
    allowed_dims: Tuple[int, ...]
    is_cloudflare: bool
    trust_env: bool
    default_batch: int
    neurons_per_m: float = 0.0
    usd_per_m: float = 0.0


PROVIDERS: Dict[str, ProviderSpec] = {
    "siliconflow": ProviderSpec(
        name="siliconflow",
        model="BAAI/bge-m3",
        family="bge-m3",
        default_dim=1024,
        allowed_dims=(1024,),
        is_cloudflare=False,
        trust_env=False,  # 国内直连，避开本地海外代理
        default_batch=32,
        usd_per_m=0.0,
    ),
    "cf-gemma2": ProviderSpec(
        name="cf-gemma2",
        model="@cf/google/embeddinggemma-2",
        family="embeddinggemma-2",
        default_dim=768,
        allowed_dims=(128, 256, 512, 768),
        is_cloudflare=True,
        trust_env=True,
        default_batch=32,
        neurons_per_m=154.0,
        usd_per_m=0.0017,
    ),
    "cf-m3": ProviderSpec(
        name="cf-m3",
        model="@cf/baai/bge-m3",
        family="bge-m3",
        default_dim=1024,
        allowed_dims=(1024,),
        is_cloudflare=True,
        trust_env=True,
        default_batch=32,
        neurons_per_m=1075.0,
        usd_per_m=0.0118,
    ),
    "openrouter-m3": ProviderSpec(
        name="openrouter-m3",
        model="baai/bge-m3",
        family="bge-m3",
        default_dim=1024,
        allowed_dims=(1024,),
        is_cloudflare=False,
        trust_env=True,
        default_batch=32,
        usd_per_m=0.01,
    ),
}


@dataclass(frozen=True)
class ChunkRow:
    md5: str
    point_id: str
    db_name: str
    discipline: str
    is_wiki2: bool
    source: str
    page: int
    content: str


def _load_merged_env() -> Dict[str, str]:
    """合并配置源（优先级：OS 环境变量 > temp/.cloud_reindex.env JSON > deep-rag/.env）。"""
    merged: Dict[str, str] = {}
    if DOTENV_FILE.is_file():
        for raw in DOTENV_FILE.read_text(encoding="utf-8", errors="ignore").splitlines():
            s = raw.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k:
                merged[k] = v
    if CLOUD_CFG_FILE.is_file():
        try:
            data = json.loads(CLOUD_CFG_FILE.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                for k, v in data.items():
                    if v is not None and str(v).strip():
                        merged[str(k).strip()] = str(v).strip()
        except (OSError, json.JSONDecodeError, ValueError):
            pass
    for k, v in os.environ.items():
        if v and v.strip():
            merged[k] = v.strip()
    return merged


def _extract_cf_account_id(env: Dict[str, str]) -> str:
    raw = (env.get("CLOUDFLARE_ACCOUNT_ID") or "").strip()
    for pat in (
        r"/accounts/([0-9a-fA-F]{32})(?:/|$|\?)",
        r"dash\.cloudflare\.com/([0-9a-fA-F]{32})(?:/|$|\?)",
    ):
        m = re.search(pat, raw)
        if m:
            return m.group(1)
    if re.fullmatch(r"[0-9a-fA-F]{32}", raw):
        return raw
    # 兼容从 EMBEDDING_API_BASE 中解析 account id
    base = (env.get("EMBEDDING_API_BASE") or "").strip()
    m = re.search(r"/accounts/([0-9a-fA-F]{32})(?:/|$|\?)", base)
    return m.group(1) if m else ""


def _resolve_provider_auth(spec: ProviderSpec, env: Dict[str, str]) -> Tuple[str, str, str]:
    """返回 (endpoint_url, api_key, missing_reason)。绝不回显密钥值。"""
    if spec.name == "siliconflow":
        key = env.get("SILICONFLOW_API_KEY", "").strip()
        if not key:
            return "", "", "缺少 SILICONFLOW_API_KEY"
        return "https://api.siliconflow.cn/v1/embeddings", key, ""
    if spec.name == "openrouter-m3":
        key = env.get("OPENROUTER_API_KEY", "").strip()
        if not key:
            return "", "", "缺少 OPENROUTER_API_KEY"
        return "https://openrouter.ai/api/v1/embeddings", key, ""
    if spec.is_cloudflare:
        acc = _extract_cf_account_id(env)
        tok = (env.get("CLOUDFLARE_API_TOKEN") or "").strip()
        if not tok and "cloudflare.com" in (env.get("EMBEDDING_API_BASE") or "").lower():
            tok = (env.get("EMBEDDING_API_KEY") or "").strip()
        missing = []
        if not acc:
            missing.append("CLOUDFLARE_ACCOUNT_ID(32位十六进制)")
        if not tok:
            missing.append("CLOUDFLARE_API_TOKEN")
        if missing:
            return "", "", "缺少 " + " / ".join(missing)
        return (
            f"https://api.cloudflare.com/client/v4/accounts/{acc}/ai/v1/embeddings",
            tok,
            "",
        )
    return "", "", f"未知通道: {spec.name}"


def _format_doc_text(spec: ProviderSpec, source: str, content: str, max_chars: int) -> str:
    body = content[:max_chars]
    if spec.family == "embeddinggemma-2":
        stem = Path(source.replace("\\", "/")).stem if source else "document"
        return f"title: {stem} | text: {body}"
    return body


def _format_query_text(spec: ProviderSpec, query: str) -> str:
    if spec.family == "embeddinggemma-2":
        return f"task: search result | query: {query}"
    return query


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na > 0 and nb > 0 else 0.0


def _l2_normalize(vec: Sequence[float]) -> List[float]:
    out = [float(x) for x in vec]
    norm = math.sqrt(sum(x * x for x in out))
    if norm > 0:
        out = [x / norm for x in out]
    return out


class _TokenBucket:
    """线程安全简易 RPM/TPM 节流器（主要用于硅基流动免费限流保护）。"""

    def __init__(self, rpm: int = 0, tpm: int = 0) -> None:
        self.rpm = max(0, rpm)
        self.tpm = max(0, tpm)
        self._lock = threading.Lock()
        self._last_req = 0.0
        self._tok_window_start = time.monotonic()
        self._tok_used = 0

    def acquire(self, est_tokens: int) -> None:
        if self.rpm == 0 and self.tpm == 0:
            return
        min_gap = 60.0 / self.rpm if self.rpm > 0 else 0.0
        while True:
            with self._lock:
                now = time.monotonic()
                wait_s = 0.0
                if min_gap > 0 and now - self._last_req < min_gap:
                    wait_s = max(wait_s, min_gap - (now - self._last_req))
                if self.tpm > 0:
                    if now - self._tok_window_start >= 60.0:
                        self._tok_window_start = now
                        self._tok_used = 0
                    if self._tok_used + est_tokens > self.tpm:
                        wait_s = max(wait_s, 60.0 - (now - self._tok_window_start) + 0.05)
                if wait_s <= 0:
                    self._last_req = now
                    self._tok_used += est_tokens
                    return
            time.sleep(min(wait_s, 5.0))


class _DailyQuotaExceededError(RuntimeError):
    """Cloudflare Workers AI 每日免费 Neurons 配额耗尽（触发优雅停机保存断点）。"""


def _is_cf_daily_quota_error(status_code: int, body: str) -> bool:
    if status_code not in (400, 403, 429):
        return False
    low = (body or "").lower()
    markers = (
        "daily free allocation",
        "free allocation",
        "exceeded your daily",
        "neurons",
        "code\":4006",
        "code\": 4006",
        "code\":3036",
        "code\": 3036",
    )
    return any(m in low for m in markers)


class _EmbedClient:
    """统一远程 Embedding 客户端（OpenAI 兼容 `/embeddings`，支持 MRL `dimensions`）。"""

    def __init__(
        self,
        spec: ProviderSpec,
        url: str,
        api_key: str,
        *,
        dim: int,
        timeout: float = 60.0,
        max_retries: int = 4,
        limiter: Optional[_TokenBucket] = None,
        missing_usage_tok_per_char: float = 0.85,
    ) -> None:
        import httpx

        self.spec = spec
        self.url = url
        self.dim = dim
        self.max_retries = max_retries
        self.limiter = limiter
        self.missing_usage_tok_per_char = missing_usage_tok_per_char
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "DeepRAG/0.2.9",
        }
        self._client = httpx.Client(
            timeout=timeout,
            trust_env=spec.trust_env,
            limits=httpx.Limits(max_connections=16, max_keepalive_connections=16),
        )

    def close(self) -> None:
        self._client.close()

    def embed_batch(self, texts: Sequence[str]) -> Tuple[List[List[float]], int]:
        """返回 (归一化向量列表, 实际或保守估算 prompt_tokens)。"""
        items = list(texts)
        if not items:
            return [], 0
        est_tok = int(sum(len(t) for t in items) * self.missing_usage_tok_per_char) + len(items)
        if self.limiter is not None:
            self.limiter.acquire(est_tok)
        payload: Dict = {
            "model": self.spec.model,
            "input": items,
            "encoding_format": "float",
        }
        if self.spec.family == "embeddinggemma-2" and self.dim != self.spec.default_dim:
            payload["dimensions"] = self.dim
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(self.url, headers=self._headers, json=payload)
                if self.spec.is_cloudflare and _is_cf_daily_quota_error(resp.status_code, resp.text):
                    raise _DailyQuotaExceededError(
                        f"[{self.spec.name}] Cloudflare 每日免费配额耗尽 HTTP {resp.status_code}: {resp.text[:220]}"
                    )
                if resp.status_code in (400, 413) and len(items) > 1:
                    mid = len(items) // 2
                    v1, t1 = self.embed_batch(items[:mid])
                    v2, t2 = self.embed_batch(items[mid:])
                    return v1 + v2, t1 + t2
                if resp.status_code == 402:
                    raise RuntimeError(
                        f"[{self.spec.name}] HTTP 402 余额/实名拦截：{resp.text[:220]}"
                        "（硅基流动免费 bge-m3 需账户余额 >= 0 且已完成实名认证）"
                    )
                if resp.status_code in (401, 403, 404):
                    raise RuntimeError(
                        f"[{self.spec.name}] HTTP {resp.status_code}: {resp.text[:220]}"
                    )
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = RuntimeError(
                        f"[{self.spec.name}] HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                    retry_after = resp.headers.get("retry-after", "")
                    wait = float(retry_after) if retry_after.isdigit() else min(30.0, 2.0 ** (attempt + 1))
                    time.sleep(wait)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(
                        f"[{self.spec.name}] HTTP {resp.status_code}: {resp.text[:220]}"
                    )
                data = resp.json()
                rows = sorted(data["data"], key=lambda x: x.get("index", 0))
                if len(rows) != len(items):
                    raise RuntimeError(
                        f"[{self.spec.name}] 返回条数不匹配 got={len(rows)} expect={len(items)}"
                    )
                vecs = [_l2_normalize(r["embedding"]) for r in rows]
                for v in vecs:
                    if len(v) != self.dim:
                        raise RuntimeError(
                            f"[{self.spec.name}] 维度不匹配 got={len(v)} expect={self.dim}"
                        )
                usage = data.get("usage") or {}
                raw_tok = int(usage.get("prompt_tokens") or usage.get("total_tokens") or 0)
                used_tok = raw_tok if raw_tok > 0 else est_tok
                return vecs, used_tok
            except _DailyQuotaExceededError:
                raise
            except RuntimeError as e:
                if any(c in str(e) for c in ("HTTP 401", "HTTP 402", "HTTP 403", "HTTP 404")):
                    raise
                last_err = e
                time.sleep(min(20.0, 2.0**attempt))
            except Exception as e:
                last_err = e
                time.sleep(min(20.0, 2.0**attempt))
        raise RuntimeError(f"[{self.spec.name}] 连续重试失败: {last_err}")


def _discipline_of(source: str) -> Tuple[str, bool]:
    norm = (source or "").replace("\\", "/")
    is_w2 = "wiki2/" in norm.lower() or "/wiki2" in norm.lower()
    first = norm.split("/", 1)[0].strip() if norm else "未分类"
    return (first or "未分类"), is_w2


def _round_robin_order(groups: Dict[str, List[ChunkRow]]) -> List[ChunkRow]:
    """按学科轮询交叉排序，确保第 1 天先灌完的切片也覆盖全部学科。"""
    keys = sorted(groups.keys())
    max_len = max((len(groups[k]) for k in keys), default=0)
    out: List[ChunkRow] = []
    for idx in range(max_len):
        for k in keys:
            bucket = groups[k]
            if idx < len(bucket):
                out.append(bucket[idx])
    return out


def _load_tier_b_chunks(
    *,
    min_chars: int = 80,
    include_wiki2: bool = True,
    include_extra_dbs: bool = False,
) -> Tuple[List[ChunkRow], Dict[str, int]]:
    db_names = ["fts5_multidisc_kb.sqlite3"]
    if include_extra_dbs:
        db_names.extend(["fts5_core_kb.sqlite3", "fts5_multidisc_en.sqlite3"])
    seen: set[str] = set()
    non_wiki_groups: Dict[str, List[ChunkRow]] = defaultdict(list)
    wiki2_groups: Dict[str, List[ChunkRow]] = defaultdict(list)
    stats = {"raw": 0, "short": 0, "dup": 0, "wiki2_skipped": 0}
    for db_name in db_names:
        db_path = CACHE_DIR / db_name
        if not db_path.is_file():
            continue
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        for src, page, content in con.execute('SELECT "source", "page", "content" FROM docs'):
            stats["raw"] += 1
            text = (content or "").strip()
            src_s = src or ""
            disc, is_w2 = _discipline_of(src_s)
            if is_w2 and not include_wiki2:
                stats["wiki2_skipped"] += 1
                continue
            if len(text) < min_chars:
                stats["short"] += 1
                continue
            md5 = hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()
            if md5 in seen:
                stats["dup"] += 1
                continue
            seen.add(md5)
            row = ChunkRow(
                md5=md5,
                point_id=str(uuid.uuid5(POINT_ID_NS, md5)),
                db_name=db_name,
                discipline=disc,
                is_wiki2=is_w2,
                source=src_s,
                page=int(page or 0),
                content=text,
            )
            if is_w2:
                wiki2_groups[disc].append(row)
            else:
                non_wiki_groups[disc].append(row)
        con.close()
    ordered = _round_robin_order(non_wiki_groups)
    if include_wiki2:
        ordered.extend(_round_robin_order(wiki2_groups))
    stats["kept"] = len(ordered)
    stats["non_wiki2"] = sum(len(v) for v in non_wiki_groups.values())
    stats["wiki2"] = sum(len(v) for v in wiki2_groups.values())
    stats["disciplines"] = len(set(non_wiki_groups) | set(wiki2_groups))
    return ordered, stats


def _download_corpus(
    url: str,
    dest: Path,
    *,
    token: str = "",
    expected_sha256: str = "",
    timeout: float = 300.0,
) -> Path:
    """流式下载远程 `.jsonl.gz` 语料包（兼容私有 HF Dataset / GitHub Release 资产）。"""
    import httpx

    parsed = urlparse(url)
    if parsed.scheme not in ("https", "http"):
        raise ValueError(f"不支持的语料 URL scheme: {parsed.scheme}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")
    headers = {"User-Agent": "DeepRAG/0.2.9"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if "api.github.com" in parsed.netloc.lower():
        headers["Accept"] = "application/octet-stream"

    sha = hashlib.sha256()
    total_bytes = 0
    t0 = time.perf_counter()
    with httpx.Client(timeout=timeout, follow_redirects=True, trust_env=True) as cli:
        with cli.stream("GET", url, headers=headers) as resp:
            if resp.status_code != 200:
                raise RuntimeError(f"下载语料包失败 HTTP {resp.status_code}（host={parsed.netloc}）")
            with tmp_path.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        fh.write(chunk)
                        sha.update(chunk)
                        total_bytes += len(chunk)
    digest = sha.hexdigest()
    want = (expected_sha256 or "").strip().lower()
    if want and digest != want:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"语料包 SHA-256 校验失败: got={digest} expect={want}")
    tmp_path.replace(dest)
    print(
        f"[corpus] 已下载 {total_bytes / (1024 * 1024):.2f} MB "
        f"({time.perf_counter() - t0:.1f}s, sha256={digest[:12]}...)",
        flush=True,
    )
    return dest


def _load_chunks_from_corpus_file(
    corpus_path: Path,
    *,
    min_chars: int = 80,
    include_wiki2: bool = True,
) -> Tuple[List[ChunkRow], Dict[str, int]]:
    """读取 `export_tier_b_corpus.py` 导出的 `.jsonl.gz` 或 `.jsonl`（保持原轮询顺序）。"""
    rows: List[ChunkRow] = []
    seen: set[str] = set()
    stats = {"raw": 0, "short": 0, "dup": 0, "wiki2_skipped": 0}
    opener = gzip.open if corpus_path.suffix.lower() == ".gz" else open
    with opener(corpus_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            stats["raw"] += 1
            item = json.loads(s)
            if isinstance(item, list) and len(item) >= 6:
                md5, disc, is_w2, src_s, page, text = (
                    str(item[0]),
                    str(item[1]),
                    bool(item[2]),
                    str(item[3]),
                    int(item[4] or 0),
                    str(item[5] or "").strip(),
                )
            elif isinstance(item, dict):
                text = str(item.get("content") or "").strip()
                src_s = str(item.get("source") or "")
                disc_calc, is_w2_calc = _discipline_of(src_s)
                disc = str(item.get("discipline") or disc_calc)
                is_w2 = bool(item.get("is_wiki2", is_w2_calc))
                page = int(item.get("page") or 0)
                md5 = str(item.get("md5") or hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest())
            else:
                continue
            if is_w2 and not include_wiki2:
                stats["wiki2_skipped"] += 1
                continue
            if len(text) < min_chars:
                stats["short"] += 1
                continue
            if md5 in seen:
                stats["dup"] += 1
                continue
            seen.add(md5)
            rows.append(
                ChunkRow(
                    md5=md5,
                    point_id=str(uuid.uuid5(POINT_ID_NS, md5)),
                    db_name=corpus_path.name,
                    discipline=disc,
                    is_wiki2=is_w2,
                    source=src_s,
                    page=page,
                    content=text,
                )
            )
    stats["kept"] = len(rows)
    stats["non_wiki2"] = sum(1 for r in rows if not r.is_wiki2)
    stats["wiki2"] = stats["kept"] - stats["non_wiki2"]
    stats["disciplines"] = len({r.discipline for r in rows})
    return rows, stats


def _resolve_corpus_rows(args: argparse.Namespace, env: Dict[str, str]) -> Tuple[List[ChunkRow], Dict[str, int]]:
    corpus_file = (getattr(args, "corpus_file", "") or "").strip()
    corpus_url = (getattr(args, "corpus_url", "") or "").strip()
    if corpus_file:
        p = Path(corpus_file)
        if not p.is_file():
            raise FileNotFoundError(f"找不到语料包: {p}")
        return _load_chunks_from_corpus_file(
            p, min_chars=args.min_chars, include_wiki2=(not args.no_wiki2)
        )
    if corpus_url:
        dest = TEMP_DIR / "downloaded_tier_b_corpus.jsonl.gz"
        tok = (env.get("CORPUS_BEARER_TOKEN") or env.get("REINDEX_CORPUS_TOKEN") or env.get("HF_TOKEN") or "").strip()
        sha = (getattr(args, "corpus_sha256", "") or env.get("REINDEX_CORPUS_SHA256") or "").strip()
        if not dest.is_file():
            _download_corpus(corpus_url, dest, token=tok, expected_sha256=sha)
        return _load_chunks_from_corpus_file(
            dest, min_chars=args.min_chars, include_wiki2=(not args.no_wiki2)
        )
    return _load_tier_b_chunks(
        min_chars=args.min_chars,
        include_wiki2=(not args.no_wiki2),
        include_extra_dbs=args.include_extra_dbs,
    )


def _seed_done_from_qdrant(
    qcli,
    target: str,
    rows: Sequence[ChunkRow],
    ckpt: sqlite3.Connection,
    done_set: set[str],
    page_size: int = 2000,
) -> int:
    """缓存丢失或首次接管时，从 Qdrant 目标集合只拉 UUID 回填本地断点，避免重复调嵌入。"""
    try:
        cnt = int(qcli.get_collection(target).points_count or 0)
    except Exception:
        return 0
    if cnt == 0 or cnt <= len(done_set):
        return 0
    pid_to_md5 = {r.point_id: r.md5 for r in rows}
    existing_pids: set[str] = set()
    offset = None
    while True:
        batch, offset = qcli.scroll(
            collection_name=target,
            limit=page_size,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        if not batch:
            break
        for pt in batch:
            existing_pids.add(str(pt.id))
        if offset is None:
            break
    now_ts = int(time.time())
    added = []
    for pid in existing_pids:
        md5 = pid_to_md5.get(pid)
        if md5 and md5 not in done_set:
            done_set.add(md5)
            added.append((md5, now_ts))
    if added:
        ckpt.executemany("INSERT OR IGNORE INTO done(md5, ts) VALUES(?, ?)", added)
        ckpt.commit()
    print(f"[seed] 已从 Qdrant({target}, points={cnt:,}) 回填断点 {len(added):,} 条", flush=True)
    return len(added)


def _write_summary(args: argparse.Namespace, summary: Dict) -> None:
    print("SUMMARY_JSON=" + json.dumps(summary, ensure_ascii=False), flush=True)
    out = (getattr(args, "summary_out", "") or "").strip()
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def _estimate_resources(rows: Sequence[ChunkRow], dim: int, tok_per_char: float = 0.726) -> Dict:
    n = len(rows)
    chars = sum(len(r.content) for r in rows)
    tokens = int(chars * tok_per_char)
    f32_gb = n * dim * 4 / (1024**3)
    sq8_gb = n * dim * 1 / (1024**3)
    hnsw_gb = n * 160 / (1024**3)
    payload_gb = chars * 2.5 / (1024**3)
    return {
        "count": n,
        "chars": chars,
        "est_tokens": tokens,
        "dim": dim,
        "f32_disk_gb": round(f32_gb, 2),
        "sq8_ram_gb": round(sq8_gb, 2),
        "hnsw_ram_gb": round(hnsw_gb, 2),
        "payload_disk_gb": round(payload_gb, 2),
        "disk_total_gb": round(f32_gb + sq8_gb + hnsw_gb + payload_gb, 2),
        "ram_total_gb": round(sq8_gb + hnsw_gb, 2),
        "cf_m3_days": round(tokens * 1075.0 / 1e6 / 10000.0, 2),
        "cf_gemma2_days": round(tokens * 154.0 / 1e6 / 10000.0, 2),
        "openrouter_m3_usd": round(tokens * 0.01 / 1e6, 2),
    }


def _sample_balanced_chunks(rows: Sequence[ChunkRow], sample_size: int = 20) -> List[ChunkRow]:
    half = max(1, sample_size // 2)
    non_w2 = [r for r in rows if not r.is_wiki2 and len(r.content) >= 100][:half]
    w2 = [r for r in rows if r.is_wiki2 and len(r.content) >= 100][: sample_size - len(non_w2)]
    return non_w2 + w2


def _run_probe(args: argparse.Namespace, env: Dict[str, str]) -> int:
    rows, stats = _load_tier_b_chunks(min_chars=args.min_chars, include_wiki2=True)
    sample = _sample_balanced_chunks(rows, args.sample_size)
    total_chars = sum(len(r.content) for r in sample)
    print(
        f"[probe] 档 B 总有效块={stats['kept']:,}（非 wiki2 {stats['non_wiki2']:,} / "
        f"wiki2 {stats['wiki2']:,}） | 抽样={len(sample)} 条 / {total_chars:,} 字符",
        flush=True,
    )
    probe_names = (
        [x.strip() for x in args.probe_providers.split(",") if x.strip()]
        if args.probe_providers
        else ["siliconflow", "cf-gemma2", "cf-m3", "openrouter-m3"]
    )
    vecs_by_provider: Dict[str, List[List[float]]] = {}
    summary: List[Dict] = []

    for pname in probe_names:
        spec = PROVIDERS.get(pname)
        if spec is None:
            print(f"  - {pname}: 未知通道，跳过", flush=True)
            continue
        url, key, missing = _resolve_provider_auth(spec, env)
        if missing:
            print(f"  - {pname} ({spec.model}): 跳过（{missing}）", flush=True)
            summary.append({"provider": pname, "model": spec.model, "status": "SKIPPED", "reason": missing})
            continue
        dim = args.dim if args.dim in spec.allowed_dims else spec.default_dim
        cli = _EmbedClient(spec, url, key, dim=dim, timeout=45.0)
        try:
            doc_texts = [_format_doc_text(spec, r.source, r.content, args.max_chars) for r in sample]
            t0 = time.perf_counter()
            vecs, used_tok = cli.embed_batch(doc_texts)
            dt = time.perf_counter() - t0
            tok_per_char = used_tok / max(1, total_chars)
            vecs_by_provider[pname] = vecs

            # 中文正负区分度小测（额外 12 条极短句）
            qa_inputs: List[str] = []
            for q, pos, neg in PROBE_QA_PAIRS:
                qa_inputs.extend([_format_query_text(spec, q), pos, neg])
            qa_vecs, _ = cli.embed_batch(qa_inputs)
            gaps = []
            top1_ok = 0
            for idx in range(len(PROBE_QA_PAIRS)):
                qv, pv, nv = qa_vecs[idx * 3], qa_vecs[idx * 3 + 1], qa_vecs[idx * 3 + 2]
                sp, sn = _cosine(qv, pv), _cosine(qv, nv)
                gaps.append(sp - sn)
                if sp > sn:
                    top1_ok += 1

            est = _estimate_resources(rows, dim, tok_per_char=tok_per_char)
            item = {
                "provider": pname,
                "model": spec.model,
                "status": "OK",
                "dim": dim,
                "elapsed_s": round(dt, 3),
                "sample_tokens": used_tok,
                "tok_per_char": round(tok_per_char, 4),
                "qa_top1": f"{top1_ok}/{len(PROBE_QA_PAIRS)}",
                "qa_mean_gap": round(sum(gaps) / len(gaps), 4),
                "full_tier_b_est_tokens": est["est_tokens"],
                "full_tier_b_disk_gb": est["disk_total_gb"],
                "full_tier_b_ram_gb": est["ram_total_gb"],
            }
            if spec.neurons_per_m > 0:
                days = est["est_tokens"] * spec.neurons_per_m / 1e6 / 10000.0
                item["full_tier_b_free_days"] = round(days, 2)
                item["half_tier_b_free_days"] = round(days / 2, 2)
            summary.append(item)
            print(f"  + {pname} ({spec.model}, {dim}d): OK | {json.dumps(item, ensure_ascii=False)}", flush=True)
        except Exception as e:
            print(f"  ! {pname} ({spec.model}): FAIL -> {e}", flush=True)
            summary.append({"provider": pname, "model": spec.model, "status": "FAIL", "error": str(e)[:240]})
        finally:
            cli.close()

    # 同族 BGE-M3 跨厂商向量对齐度检查
    m3_ready = [k for k in vecs_by_provider if PROVIDERS[k].family == "bge-m3"]
    if len(m3_ready) >= 2:
        print("\n[align] 同族 BGE-M3 跨厂商余弦对齐：", flush=True)
        for i in range(len(m3_ready)):
            for j in range(i + 1, len(m3_ready)):
                pa, pb = m3_ready[i], m3_ready[j]
                va, vb = vecs_by_provider[pa], vecs_by_provider[pb]
                sims = [_cosine(x, y) for x, y in zip(va, vb)]
                top1 = sum(
                    1
                    for k in range(len(va))
                    if max(range(len(vb)), key=lambda m: _cosine(va[k], vb[m])) == k
                )
                mean_sim = sum(sims) / len(sims)
                gate = "PASS(可混用)" if mean_sim >= 0.995 else "BLOCK(禁混用)"
                print(
                    f"  {pa} vs {pb}: min={min(sims):.6f} mean={mean_sim:.6f} "
                    f"max={max(sims):.6f} cross_top1={top1}/{len(sims)} -> {gate}",
                    flush=True,
                )
    return 0


def _open_checkpoint(ckpt_path: Path) -> sqlite3.Connection:
    TEMP_DIR.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(ckpt_path))
    con.execute("CREATE TABLE IF NOT EXISTS done (md5 TEXT PRIMARY KEY, ts INTEGER)")
    con.execute("CREATE TABLE IF NOT EXISTS daily_usage (day_utc TEXT PRIMARY KEY, tokens INTEGER, neurons REAL)")
    con.commit()
    return con


def _today_utc() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime())


def _validate_target(name: str) -> None:
    t = (name or "").strip()
    if not t:
        raise ValueError("目标集合名不能为空")
    if t.startswith("proj_") or t in PROTECTED_COLLECTIONS:
        raise ValueError(
            f"安全护栏拒绝写入现网/生产集合：{t}（请改用新集合名，如 multidisc_b_m3 / multidisc_b_gemma2）"
        )


def _validate_qdrant_url(raw_url: str) -> str:
    """校验 QDRANT_CLOUD_URL 格式，避免多行或含空白字符的 Secret 在拉包后才报错（严禁回显原值）。"""
    q_url = (raw_url or "").strip()
    if not q_url:
        raise ValueError("缺少 QDRANT_CLOUD_URL")
    if any(ch.isspace() for ch in q_url):
        line_count = len(q_url.splitlines())
        raise ValueError(
            f"QDRANT_CLOUD_URL 格式无效：包含换行或空白字符（共 {line_count} 行），"
            "请在 GitHub Secrets 或本地配置中重填单行纯净 URL"
        )
    parsed = urlparse(q_url)
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("QDRANT_CLOUD_URL 格式无效：端口号不合法") from exc
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("QDRANT_CLOUD_URL 格式无效：必须为包含 http/https 协议与合法主机名的单行 URL")
    return q_url


def _run_dry_run(args: argparse.Namespace, env: Dict[str, str]) -> int:
    rows, stats = _resolve_corpus_rows(args, env)
    spec = PROVIDERS[args.provider]
    dim = args.dim if args.dim in spec.allowed_dims else spec.default_dim
    est = _estimate_resources(rows, dim, tok_per_char=args.tok_per_char)
    head_discs = len({r.discipline for r in rows[:1000]})
    print(f"[dry-run] 通道={args.provider} ({spec.model}) | 维度={dim}d | 过滤 stats={stats}")
    print(f"[dry-run] 盘/内存估算（on_disk=True + SQ int8 always_ram=True）：{json.dumps(est, ensure_ascii=False, indent=2)}")
    print(f"[dry-run] 前 1,000 条已覆盖学科数={head_discs}（轮询顺序生效）")
    _write_summary(args, {"mode": "dry-run", "provider": args.provider, "dim": dim, "stats": stats, "estimate": est})
    return 0


def _run_ingest(args: argparse.Namespace, env: Dict[str, str]) -> int:
    spec = PROVIDERS[args.provider]
    dim = args.dim if args.dim in spec.allowed_dims else spec.default_dim
    if args.dim and args.dim not in spec.allowed_dims:
        raise ValueError(f"通道 {args.provider} 不支持维度 {args.dim}，可选：{spec.allowed_dims}")
    target = args.target or (f"multidisc_b_gemma2_{dim}" if spec.family == "embeddinggemma-2" else "multidisc_b_m3")
    _validate_target(target)

    url, api_key, missing = _resolve_provider_auth(spec, env)
    if missing:
        print(f"错误：无法启动 {args.provider}：{missing}", file=sys.stderr)
        return 1
    q_url_raw = env.get("QDRANT_CLOUD_URL") or ""
    q_key = (env.get("QDRANT_CLOUD_KEY") or "").strip()
    if not q_url_raw.strip() or not q_key:
        print("错误：缺少 QDRANT_CLOUD_URL 或 QDRANT_CLOUD_KEY", file=sys.stderr)
        return 1
    try:
        q_url = _validate_qdrant_url(q_url_raw)
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 1
    if any(ch.isspace() for ch in q_key):
        print("错误：QDRANT_CLOUD_KEY 包含换行或空白字符，请在 GitHub Secrets 或本地配置中重填单行纯净 Key", file=sys.stderr)
        return 1

    rows, stats = _resolve_corpus_rows(args, env)
    print(f"[run] 过滤统计={stats}", flush=True)
    if args.max_chunks > 0:
        rows = rows[: args.max_chunks]

    # 防混用硬闸：硅基流动建库且配了 CF 凭据时，先自动验 20 条余弦对齐 >= 0.995
    if spec.name == "siliconflow" and not args.skip_align_gate:
        cf_url, cf_key, cf_miss = _resolve_provider_auth(PROVIDERS["cf-m3"], env)
        if not cf_miss:
            print("[gate] 正在执行 SiliconFlow vs Cloudflare bge-m3 20 条对齐门禁...", flush=True)
            sample = _sample_balanced_chunks(rows, 20)
            stexts = [_format_doc_text(spec, r.source, r.content, args.max_chars) for r in sample]
            c_sf = _EmbedClient(spec, url, api_key, dim=1024)
            c_cf = _EmbedClient(PROVIDERS["cf-m3"], cf_url, cf_key, dim=1024)
            try:
                vsf, _ = c_sf.embed_batch(stexts)
                vcf, _ = c_cf.embed_batch(stexts)
            finally:
                c_sf.close()
                c_cf.close()
            mean_sim = sum(_cosine(a, b) for a, b in zip(vsf, vcf)) / len(vsf)
            print(f"[gate] 平均余弦相似度 = {mean_sim:.6f}", flush=True)
            if mean_sim < 0.995:
                print("错误：跨厂商余弦对齐度 < 0.995，中止写入防混用崩溃！", file=sys.stderr)
                return 2

    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        OptimizersConfigDiff,
        PointStruct,
        ScalarQuantization,
        ScalarQuantizationConfig,
        ScalarType,
        VectorParams,
    )

    qcli = QdrantClient(url=q_url, api_key=q_key, timeout=60, prefer_grpc=False, check_compatibility=False)
    existing_colls = [c.name for c in qcli.get_collections().collections]
    deferred_hnsw = False
    if target not in existing_colls:
        init_threshold = max(0, int(getattr(args, "indexing_threshold", 20000)))
        qcli.create_collection(
            collection_name=target,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE, on_disk=True),
            quantization_config=ScalarQuantization(
                scalar=ScalarQuantizationConfig(type=ScalarType.INT8, quantile=0.99, always_ram=True)
            ),
            optimizers_config=OptimizersConfigDiff(indexing_threshold=init_threshold),
        )
        deferred_hnsw = init_threshold == 0
        print(
            f"已创建集合 {target} (dim={dim}, on_disk=True, SQ int8 always_ram=True, "
            f"indexing_threshold={init_threshold})",
            flush=True,
        )

    ckpt_path = TEMP_DIR / f".reindex_fts5_ab_{target}.sqlite"
    ckpt = _open_checkpoint(ckpt_path)
    done_set = {r[0] for r in ckpt.execute("SELECT md5 FROM done").fetchall()}
    seeded = 0
    if getattr(args, "seed_from_qdrant", False):
        seeded = _seed_done_from_qdrant(qcli, target, rows, ckpt, done_set)
    day = _today_utc()
    row_u = ckpt.execute("SELECT tokens, neurons FROM daily_usage WHERE day_utc=?", (day,)).fetchone()
    used_tokens_today = int(row_u[0]) if row_u else 0
    used_neurons_today = float(row_u[1]) if row_u else 0.0

    pending = [r for r in rows if r.md5 not in done_set]
    print(
        f"[run] 目标={target} | 通道={args.provider} ({spec.model}, {dim}d) | "
        f"总选={len(rows):,} | 已完成={len(done_set):,}（Qdrant回填={seeded:,}） | "
        f"本次待写={len(pending):,} | 今日已耗={used_neurons_today:.1f} Neurons",
        flush=True,
    )
    if not pending:
        ckpt.close()
        _write_summary(
            args,
            {
                "mode": "run",
                "target": target,
                "provider": args.provider,
                "dim": dim,
                "total_selected": len(rows),
                "done_total": len(done_set),
                "written_this_run": 0,
                "stopped_reason": "completed",
                "day_utc": day,
                "used_tokens_today": used_tokens_today,
                "used_neurons_today": round(used_neurons_today, 2),
            },
        )
        print("全部切片已入库完成。", flush=True)
        return 0

    limiter = _TokenBucket(rpm=args.rpm, tpm=args.tpm)
    embedder = _EmbedClient(
        spec,
        url,
        api_key,
        dim=dim,
        timeout=60.0,
        limiter=limiter,
        missing_usage_tok_per_char=getattr(args, "missing_usage_tok_per_char", 0.85),
    )
    batch_sz = max(1, args.batch_size or spec.default_batch)
    concurrency = max(1, int(getattr(args, "concurrency", 1)))
    upsert_batch = max(1, int(getattr(args, "upsert_batch", 128)))
    max_minutes = float(getattr(args, "max_minutes", 0.0))
    wave_batches = concurrency * 2 if concurrency > 1 else 1
    batches = [pending[i : i + batch_sz] for i in range(0, len(pending), batch_sz)]
    t0 = time.time()
    written = 0
    stopped_reason = "completed"
    point_buffer: List = []
    done_buffer: List[Tuple[str, int]] = []

    def _flush_points(force: bool = False) -> None:
        nonlocal written
        if not point_buffer or (not force and len(point_buffer) < upsert_batch):
            return
        while point_buffer and (force or len(point_buffer) >= upsert_batch):
            take_n = len(point_buffer) if force else upsert_batch
            take_pts = point_buffer[:take_n]
            take_done = done_buffer[:take_n]
            del point_buffer[:take_n]
            del done_buffer[:take_n]
            last_err: Optional[Exception] = None
            for attempt in range(4):
                try:
                    qcli.upsert(collection_name=target, points=take_pts, wait=force)
                    last_err = None
                    break
                except Exception as exc:
                    last_err = exc
                    time.sleep(min(20.0, 2.0**attempt))
            if last_err is not None:
                raise RuntimeError(f"Qdrant upsert 连续失败: {last_err}")
            ckpt.executemany("INSERT OR IGNORE INTO done(md5, ts) VALUES(?, ?)", take_done)
            ckpt.execute(
                "INSERT INTO daily_usage(day_utc, tokens, neurons) VALUES(?, ?, ?) "
                "ON CONFLICT(day_utc) DO UPDATE SET tokens=excluded.tokens, neurons=excluded.neurons",
                (day, used_tokens_today, used_neurons_today),
            )
            ckpt.commit()
            written += len(take_pts)

    def _embed_one_batch(batch: List[ChunkRow]) -> Tuple[List[ChunkRow], List[List[float]], int]:
        texts = [_format_doc_text(spec, r.source, r.content, args.max_chars) for r in batch]
        vecs, used_tok = embedder.embed_batch(texts)
        return batch, vecs, used_tok

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            for w_start in range(0, len(batches), wave_batches):
                if spec.neurons_per_m > 0 and args.daily_neuron_budget > 0:
                    if used_neurons_today >= args.daily_neuron_budget:
                        stopped_reason = "daily_neuron_budget"
                        print(
                            f"[budget] 达到今日刹车线 {used_neurons_today:.1f}/{args.daily_neuron_budget:.1f} Neurons，"
                            "已安全落盘断点，明日 UTC 00:00 后自动续传。",
                            flush=True,
                        )
                        break
                if max_minutes > 0 and (time.time() - t0) >= max_minutes * 60.0:
                    stopped_reason = "max_minutes"
                    print(f"[timer] 达到单轮软时限 {max_minutes} 分钟，安全收尾保存断点。", flush=True)
                    break

                wave = batches[w_start : w_start + wave_batches]
                futs = [pool.submit(_embed_one_batch, b) for b in wave]
                quota_hit = False
                for fut in as_completed(futs):
                    try:
                        b_rows, vecs, used_tok = fut.result()
                    except _DailyQuotaExceededError as qe:
                        quota_hit = True
                        stopped_reason = "cf_daily_quota"
                        print(f"[quota] {qe}", flush=True)
                        continue
                    now_ts = int(time.time())
                    used_tokens_today += used_tok
                    used_neurons_today += used_tok * spec.neurons_per_m / 1e6
                    for r, vec in zip(b_rows, vecs):
                        point_buffer.append(
                            PointStruct(
                                id=r.point_id,
                                vector=vec,
                                payload={
                                    "content": r.content[:2000],
                                    "source": r.source,
                                    "page": r.page,
                                    "discipline": r.discipline,
                                    "db": r.db_name,
                                    "is_wiki2": r.is_wiki2,
                                    "md5": r.md5,
                                    "embed_model": spec.model,
                                    "embed_dim": dim,
                                },
                            )
                        )
                        done_buffer.append((r.md5, now_ts))
                _flush_points(force=quota_hit)
                if quota_hit:
                    break
                rate = written / max(0.001, time.time() - t0)
                if written > 0 and (w_start == 0 or (w_start // wave_batches) % 5 == 0):
                    print(
                        f"  进度 +{written:,}/{len(pending):,} · {rate:.1f} 条/s · "
                        f"今日 tokens={used_tokens_today:,} neurons={used_neurons_today:.1f}",
                        flush=True,
                    )
        _flush_points(force=True)
    finally:
        embedder.close()
        ckpt.close()

    if deferred_hnsw and stopped_reason == "completed":
        try:
            qcli.update_collection(
                collection_name=target,
                optimizers_config=OptimizersConfigDiff(indexing_threshold=20000),
            )
            print("已恢复 HNSW 自动索引构建（indexing_threshold=20000）", flush=True)
        except Exception as e:
            print(f"[警告] 恢复 indexing_threshold 失败：{e}", flush=True)

    summary = {
        "mode": "run",
        "target": target,
        "provider": args.provider,
        "model": spec.model,
        "dim": dim,
        "total_selected": len(rows),
        "done_total": len(done_set) + written,
        "remaining": max(0, len(pending) - written),
        "written_this_run": written,
        "seeded_from_qdrant": seeded,
        "stopped_reason": stopped_reason,
        "day_utc": day,
        "used_tokens_today": used_tokens_today,
        "used_neurons_today": round(used_neurons_today, 2),
        "elapsed_s": round(time.time() - t0, 1),
    }
    _write_summary(args, summary)
    return 0


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="档 B FTS5 → Qdrant Cloud A/B 实测与扩库工具")
    p.add_argument("--mode", choices=("dry-run", "probe", "run"), default="dry-run")
    p.add_argument("--provider", choices=tuple(PROVIDERS.keys()), default="siliconflow")
    p.add_argument("--probe-providers", default="", help="probe 模式指定逗号分隔通道名")
    p.add_argument("--target", default="", help="目标 Qdrant 新集合名（禁用 proj_* 与 multidisc_lite_m3）")
    p.add_argument("--dim", type=int, default=0, help="向量维度（0=通道默认；cf-gemma2 支持 128/256/512/768）")
    p.add_argument("--corpus-file", default="", help="离线 .jsonl.gz / .jsonl 语料包路径（优先于本地 FTS5）")
    p.add_argument("--corpus-url", default="", help="远程私有 .jsonl.gz 语料包 HTTPS 地址（供 CI 下载）")
    p.add_argument("--corpus-sha256", default="", help="远程语料包 SHA-256 校验值")
    p.add_argument("--batch-size", type=int, default=0, help="每批条数（0=默认 32）")
    p.add_argument("--concurrency", type=int, default=1, help="并发嵌入批次数（CI 推荐 4，远低于 CF 3,000 RPM）")
    p.add_argument("--upsert-batch", type=int, default=128, help="Qdrant 单批写入条数（默认 128）")
    p.add_argument("--indexing-threshold", type=int, default=20000, help="新建集合 HNSW 阈值（多日滚动默认 20000）")
    p.add_argument("--max-chars", type=int, default=1600, help="单块送编码最大字符数")
    p.add_argument("--min-chars", type=int, default=80, help="最小保留字符数（剔残片）")
    p.add_argument("--no-wiki2", action="store_true", help="排除 wiki2/ 目录")
    p.add_argument("--include-extra-dbs", action="store_true", help="附加 core_kb 与 multidisc_en")
    p.add_argument("--sample-size", type=int, default=20, help="probe 模式抽样条数")
    p.add_argument("--tok-per-char", type=float, default=0.726, help="dry-run 估算 tokens/char（OpenRouter 实测默认 0.726）")
    p.add_argument("--missing-usage-tok-per-char", type=float, default=0.85, help="接口未返回 usage 时的保守折算系数")
    p.add_argument("--rpm", type=int, default=1500, help="硅基流动限速 RPM（默认 1500，保守低于 2000）")
    p.add_argument("--tpm", type=int, default=400000, help="硅基流动限速 TPM（默认 400000，保守低于 500000）")
    p.add_argument("--daily-neuron-budget", type=float, default=9500.0, help="CF 每日 Neurons 刹车线（预留 500 给线上查询）")
    p.add_argument("--max-minutes", type=float, default=0.0, help="单轮软时限（分钟，0=不限；CI 设 42）")
    p.add_argument("--max-chunks", type=int, default=0, help="单次最多写入条数（0=不限，建议首测传 1000）")
    p.add_argument("--seed-from-qdrant", action="store_true", help="缓存丢失时从 Qdrant 目标集合回填 UUID 断点")
    p.add_argument("--summary-out", default="", help="输出 JSON 运行摘要文件路径（供 GitHub Actions Step Summary）")
    p.add_argument("--skip-align-gate", action="store_true", help="跳过硅基流动 vs CF 余弦对齐门禁")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    env = _load_merged_env()
    if args.mode == "dry-run":
        return _run_dry_run(args, env)
    if args.mode == "probe":
        return _run_probe(args, env)
    return _run_ingest(args, env)


if __name__ == "__main__":
    raise SystemExit(main())
