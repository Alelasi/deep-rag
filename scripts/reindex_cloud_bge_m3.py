# -*- coding: utf-8 -*-
"""从 Qdrant Cloud 既有集合（如 768 维 general_kb）读取文本与元数据，
调用远程 `/embeddings`（Cloudflare Workers AI `@cf/baai/bge-m3` 或 OpenRouter `baai/bge-m3`），
写入全新 1024 维集合（默认 `general_kb_m3`），全程不修改、不删除源集合。

性能优化（针对跨洋连接 Qdrant Cloud + Cloudflare Workers AI）：
1. 源集合逐页落盘断点缓存（`temp/.source_payload_cache_<source>.jsonl` + `.meta.json`），
   中断后从上一页 offset 续拉，完整拉完后后续试算/续跑零网络等待；
2. 跨洋/代理环境下默认使用更稳定的 Qdrant HTTP REST（`--use-grpc` 才启用 gRPC）；
   scroll 单页带自动重试与页大小自适应减半（默认 `500 -> 250 -> 125 -> 64`），防 `DEADLINE_EXCEEDED`；
3. 目标集合空库跳过 `existing_ids` 扫描；
4. 嵌入请求改用 `httpx.Client(http2=True)` 长连接池复用（免去每批重做 TLS 握手）；
5. `ThreadPoolExecutor` 并发请求嵌入 API（默认 `--concurrency 6`，远低于 CF 3,000 RPM 限额），
   凑满 `--upsert-batch 256` 后批量写入 Qdrant（带重试）；遇单批 400/413 自动二分拆小；
6. 新建目标集合时先设 `indexing_threshold=0` 暂缓 HNSW 构建，写完后恢复 `20000`。

说明：
- 默认跳过已在目标集合中存在的 point id，支持断点续跑（加 `--overwrite` 才重建目标集合）。
- 会自动保护 `proj_*` 生产集合，拒绝写入任何 `proj_` 开头目标名。
- 所有密钥均从环境变量读取，禁止写入命令行历史或源码。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CACHE_DIR = ROOT / "temp"


def _validate_target_name(name: str, source: str) -> None:
    """安全护栏：禁止覆盖源集合与 `proj_*` 生产库。"""
    t = (name or "").strip()
    if not t:
        raise ValueError("目标集合名不能为空")
    if t == (source or "").strip():
        raise ValueError(f"目标集合不能与源集合同名（{t}），请使用新名称如 {t}_m3")
    if t.startswith("proj_"):
        raise ValueError(f"拒绝写入 proj_* 生产集合：{t}")


def _extract_text(payload: Optional[Dict]) -> str:
    """兼容 content / text 字段提取待编码正文。"""
    if not isinstance(payload, dict):
        return ""
    raw = payload.get("content")
    if isinstance(raw, str) and raw.strip():
        return raw
    alt = payload.get("text")
    return alt if isinstance(alt, str) else ""


def _resolve_embed_key(api_base: str) -> str:
    """按端点域名解析密钥，避免跨平台误发。"""
    key = os.getenv("EMBEDDING_API_KEY", "").strip()
    if key:
        return key
    low = api_base.lower()
    if "openrouter.ai" in low:
        return os.getenv("OPENROUTER_API_KEY", "").strip()
    if "cloudflare.com" in low:
        return os.getenv("CLOUDFLARE_API_TOKEN", "").strip()
    if "api.openai.com" in low:
        return os.getenv("OPENAI_API_KEY", "").strip()
    return os.getenv("SILICONFLOW_API_KEY", "").strip()


def _cache_paths(source: str) -> Tuple[Path, Path, Path]:
    """返回 (jsonl 数据文件, meta 断点文件, 旧版整包 json 兼容文件)。"""
    safe = "".join(ch if (ch.isalnum() or ch in ("_", "-")) else "_" for ch in source)
    return (
        CACHE_DIR / f".source_payload_cache_{safe}.jsonl",
        CACHE_DIR / f".source_payload_cache_{safe}.meta.json",
        CACHE_DIR / f".source_payload_cache_{safe}.json",
    )


def _load_jsonl_rows(data_path: Path) -> List[Tuple[str, Dict]]:
    rows: List[Tuple[str, Dict]] = []
    with data_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            item = json.loads(s)
            if isinstance(item, list) and len(item) == 2:
                rows.append((str(item[0]), dict(item[1])))
    return rows


def _load_or_scroll_points(
    client,
    collection: str,
    *,
    page_size: int = 500,
    use_cache: bool = True,
    refresh_cache: bool = False,
) -> List[Tuple[str, Dict]]:
    """逐页断点缓存拉取：完整缓存秒读，半途中断自动从上一页 offset 续拉。"""
    data_path, meta_path, legacy_path = _cache_paths(collection)
    resume_rows: List[Tuple[str, Dict]] = []
    resume_offset = None
    resume_page = 0

    if use_cache and refresh_cache:
        for fp in (data_path, meta_path, legacy_path):
            if fp.is_file():
                try:
                    fp.unlink()
                except OSError:
                    pass

    if use_cache and not refresh_cache:
        # 兼容旧版整包 .json 缓存
        if not meta_path.is_file() and legacy_path.is_file():
            try:
                raw = json.loads(legacy_path.read_text(encoding="utf-8"))
                if isinstance(raw, list) and raw:
                    rows = [(str(r[0]), dict(r[1])) for r in raw if len(r) == 2]
                    print(
                        f"  已命中本地缓存：{legacy_path.name}（{len(rows)} 条，零网络等待）",
                        flush=True,
                    )
                    return rows
            except Exception as e:
                print(f"  [警告] 旧缓存读取失败（{e}），改为从云端重拉", flush=True)

        if meta_path.is_file() and data_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                rows = _load_jsonl_rows(data_path)
                if meta.get("complete") and rows:
                    print(
                        f"  已命中本地完整缓存：{data_path.name}（{len(rows)} 条，零网络等待；"
                        "如需重新拉取请加 --refresh-cache）",
                        flush=True,
                    )
                    return rows
                if rows and meta.get("next_offset") is not None:
                    resume_rows = rows
                    resume_offset = meta["next_offset"]
                    resume_page = int(meta.get("pages", 0))
                    print(
                        f"  从本地断点续拉：已缓存 {len(resume_rows)} 条（第 {resume_page} 页）...",
                        flush=True,
                    )
            except Exception as e:
                print(f"  [警告] 断点缓存读取失败（{e}），改为从头拉取", flush=True)
                resume_rows = []
                resume_offset = None
                resume_page = 0

    def _on_page(batch_rows: List[Tuple[str, Dict]], next_offset, page_num: int) -> None:
        if not use_cache:
            return
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        mode = "a" if (resume_page > 0 or page_num > 1) else "w"
        with data_path.open(mode, encoding="utf-8") as fh:
            for pid, pl in batch_rows:
                fh.write(json.dumps([pid, pl], ensure_ascii=False) + "\n")
        meta_obj = {
            "complete": next_offset is None,
            "next_offset": next_offset if isinstance(next_offset, (int, str)) or next_offset is None else str(next_offset),
            "pages": page_num,
        }
        tmp = meta_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta_obj, ensure_ascii=False), encoding="utf-8")
        tmp.replace(meta_path)

    rows = _scroll_all_points(
        client,
        collection,
        page_size=page_size,
        initial_rows=resume_rows,
        start_offset=resume_offset,
        start_page=resume_page,
        on_page=_on_page,
    )
    if use_cache and rows:
        print(f"  已完整缓存至 {data_path.name}（共 {len(rows)} 条），后续重跑/试算免再拉取", flush=True)
    return rows


def _scroll_all_points(
    client,
    collection: str,
    page_size: int = 500,
    *,
    initial_rows: Optional[List[Tuple[str, Dict]]] = None,
    start_offset=None,
    start_page: int = 0,
    on_page=None,
    max_retries: int = 4,
    min_page_size: int = 64,
    page_timeout: int = 60,
) -> List[Tuple[str, Dict]]:
    """分页读取源集合的全部 (point_id, payload)；超时自动重试并自适应减半页大小。"""
    rows: List[Tuple[str, Dict]] = list(initial_rows or [])
    offset = start_offset
    page = start_page
    cur_limit = max(min_page_size, page_size)
    t0 = time.time()
    fetched_now = 0
    while True:
        last_err: Optional[Exception] = None
        batch = None
        next_offset = None
        for attempt in range(max_retries):
            try:
                batch, next_offset = client.scroll(
                    collection_name=collection,
                    limit=cur_limit,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                    timeout=page_timeout,
                )
                last_err = None
                break
            except Exception as e:
                last_err = e
                if cur_limit > min_page_size:
                    cur_limit = max(min_page_size, cur_limit // 2)
                wait = min(15, 2**attempt)
                print(
                    f"  [scroll 重试 {attempt + 1}/{max_retries}] {type(e).__name__}: {str(e)[:120]} "
                    f"-> 缩页至 {cur_limit}，等待 {wait}s...",
                    flush=True,
                )
                time.sleep(wait)
        if last_err is not None:
            raise last_err
        if not batch:
            if on_page is not None:
                on_page([], None, page)
            break
        page += 1
        batch_rows = [(str(pt.id), dict(pt.payload or {})) for pt in batch]
        rows.extend(batch_rows)
        fetched_now += len(batch_rows)
        if on_page is not None:
            on_page(batch_rows, next_offset, page)
        elapsed = time.time() - t0
        rate = fetched_now / max(elapsed, 0.001)
        print(
            f"  已读取 {len(rows)} 条（第 {page} 页，limit={cur_limit}，{elapsed:.1f}s，{rate:.0f} 条/s）...",
            flush=True,
        )
        offset = next_offset
        if offset is None:
            break
    return rows


def _normalize_point_id(pid):
    """还原 Qdrant 合法 point ID：纯数字字符串转为 int，UUID 字符串保持原样。

    原因：本地缓存 JSONL 统一把 ID 存成字符串，而 Qdrant REST 接口只接受
    无符号整数或 UUID，把 "87443463" 作为字符串提交会触发 400 Format error。
    """
    if isinstance(pid, int) and not isinstance(pid, bool) and pid >= 0:
        return pid
    s = str(pid).strip()
    if s.isascii() and s.isdigit():
        return int(s)
    return s


def _upsert_with_retry(
    client,
    collection: str,
    points: List,
    *,
    max_retries: int = 4,
) -> None:
    """带指数退避重试的 Qdrant 批量 upsert；400/401/403/404 直接抛出避免空等。"""
    last_err: Optional[Exception] = None
    for attempt in range(max_retries):
        try:
            client.upsert(collection_name=collection, points=points, wait=False)
            return
        except Exception as e:
            last_err = e
            msg = str(e)
            if any(code in msg for code in ("400 (Bad Request)", "401 (", "403 (", "404 (")):
                raise
            wait = min(20, 2**attempt)
            print(
                f"  [upsert 重试 {attempt + 1}/{max_retries}] {type(e).__name__}: {msg[:120]}，"
                f"等待 {wait}s...",
                flush=True,
            )
            time.sleep(wait)
    raise RuntimeError(f"Qdrant upsert 连续重试失败: {last_err}")


def _existing_ids(client, collection: str, page_size: int = 2000) -> set[str]:
    """扫描目标集合已有 point id，空库直接跳过网络 scroll。"""
    try:
        cnt = int(client.get_collection(collection).points_count or 0)
        if cnt == 0:
            return set()
    except Exception:
        pass
    seen: set[str] = set()
    offset = None
    while True:
        batch, offset = client.scroll(
            collection_name=collection,
            limit=page_size,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        if not batch:
            break
        for pt in batch:
            seen.add(str(pt.id))
        if offset is None:
            break
    return seen


def _normalize_vec(vec: Sequence[float]) -> List[float]:
    out = [float(x) for x in vec]
    norm = sum(x * x for x in out) ** 0.5
    if norm > 0:
        out = [x / norm for x in out]
    return out


class _PooledEmbedder:
    """基于 `httpx.Client` 长连接池的并发远程 Embedding 客户端（支持 HTTP/2 复用）。"""

    def __init__(
        self,
        model_name: str,
        api_base: str,
        api_key: str,
        *,
        expected_dim: int = 1024,
        timeout: float = 60.0,
        max_connections: int = 12,
        max_retries: int = 4,
    ) -> None:
        import httpx

        self.model_name = model_name
        self.url = f"{api_base.rstrip('/')}/embeddings"
        self.expected_dim = expected_dim
        self.max_retries = max_retries
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "User-Agent": "DeepRAG/0.2.9",
        }
        limits = httpx.Limits(
            max_connections=max_connections, max_keepalive_connections=max_connections
        )
        try:
            self._client = httpx.Client(http2=True, timeout=timeout, limits=limits)
        except Exception:
            self._client = httpx.Client(http2=False, timeout=timeout, limits=limits)

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    def encode_batch(self, texts: Sequence[str]) -> List[List[float]]:
        """发送一批文本；429/5xx 指数退避，400/413 自动二分拆小防整批失败。"""
        items = list(texts)
        if not items:
            return []
        payload = {
            "model": self.model_name,
            "input": items,
            "encoding_format": "float",
        }
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.post(
                    self.url, headers=self._headers, json=payload
                )
                if resp.status_code in (400, 413) and len(items) > 1:
                    mid = len(items) // 2
                    return self.encode_batch(items[:mid]) + self.encode_batch(
                        items[mid:]
                    )
                if resp.status_code in (401, 402, 403, 404):
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_err = RuntimeError(
                        f"HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                elif resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                else:
                    data = resp.json()
                    rows = sorted(data["data"], key=lambda x: x.get("index", 0))
                    if len(rows) != len(items):
                        raise RuntimeError(
                            f"返回向量条数不匹配: got={len(rows)} expect={len(items)}"
                        )
                    vecs = [_normalize_vec(r["embedding"]) for r in rows]
                    for v in vecs:
                        if len(v) != self.expected_dim:
                            raise RuntimeError(
                                f"向量维度不匹配: got={len(v)} expect={self.expected_dim}"
                            )
                    return vecs
            except RuntimeError as e:
                if "HTTP 401" in str(e) or "HTTP 402" in str(e) or "HTTP 403" in str(e) or "HTTP 404" in str(e):
                    raise
                last_err = e
            except Exception as e:
                last_err = e
            wait = min(20, 2**attempt)
            time.sleep(wait)
        raise RuntimeError(f"连续重试失败: {last_err}")


def _connect_qdrant(cloud_url: str, cloud_key: str, *, use_grpc: bool = False):
    """默认走跨洋/代理更稳的 HTTP REST（6333）；显式传 `--use-grpc` 才启用 gRPC（6334）。"""
    from qdrant_client import QdrantClient

    if use_grpc:
        try:
            cli = QdrantClient(
                url=cloud_url,
                api_key=cloud_key,
                timeout=60,
                prefer_grpc=True,
                check_compatibility=False,
            )
            names = [c.name for c in cli.get_collections().collections]
            print("  连接模式：Qdrant gRPC 加速已启用", flush=True)
            return cli, names
        except Exception as e:
            print(f"  [提示] gRPC 不可用（{type(e).__name__}），自动回退 HTTP REST", flush=True)

    cli = QdrantClient(
        url=cloud_url,
        api_key=cloud_key,
        timeout=60,
        prefer_grpc=False,
        check_compatibility=False,
    )
    names = [c.name for c in cli.get_collections().collections]
    print("  连接模式：Qdrant HTTP REST（稳态默认；加 --use-grpc 可试 gRPC）", flush=True)
    return cli, names


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="从 Qdrant Cloud 源集合克隆文本并用 BGE-M3 并发高速重建新集合"
    )
    p.add_argument("--source", default="general_kb", help="源集合名（默认 general_kb）")
    p.add_argument(
        "--target", default="general_kb_m3", help="目标新集合名（默认 general_kb_m3）"
    )
    p.add_argument(
        "--api-base",
        default=os.getenv("EMBEDDING_API_BASE", "https://openrouter.ai/api/v1"),
        help="OpenAI 兼容嵌入基址（末尾不含 /embeddings）",
    )
    p.add_argument(
        "--model",
        default=os.getenv("EMBEDDING_MODEL", "baai/bge-m3"),
        help="嵌入模型名（OpenRouter: baai/bge-m3；Cloudflare: @cf/baai/bge-m3）",
    )
    p.add_argument("--dim", type=int, default=1024, help="目标向量维度（默认 1024）")
    p.add_argument(
        "--batch-size", type=int, default=64, help="每批嵌入条数（默认 64；超限自动二分）"
    )
    p.add_argument(
        "--concurrency", type=int, default=6, help="并发嵌入线程数（默认 6，建议 4–8）"
    )
    p.add_argument(
        "--upsert-batch", type=int, default=256, help="Qdrant 单批写入条数（默认 256）"
    )
    p.add_argument(
        "--max-chars", type=int, default=4000, help="单条文本截断字符上限（防超长报错）"
    )
    p.add_argument(
        "--scroll-page", type=int, default=500, help="源集合 scroll 初始页大小（超时自动减半，默认 500）"
    )
    p.add_argument(
        "--use-grpc", action="store_true", help="显式启用 gRPC（默认走更稳的 HTTP REST）"
    )
    p.add_argument(
        "--no-grpc", action="store_true", help="兼容参数：强制走 HTTP REST（当前已是默认）"
    )
    p.add_argument(
        "--no-cache", action="store_true", help="禁用源集合本地 payload 缓存"
    )
    p.add_argument(
        "--refresh-cache", action="store_true", help="忽略旧缓存并重新从云端拉取源集合"
    )
    p.add_argument(
        "--overwrite", action="store_true", help="删除并重建目标集合（绝不动源集合）"
    )
    p.add_argument(
        "--dry-run", action="store_true", help="只读取统计与估算，不调用嵌入 API、不写库"
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    _validate_target_name(args.target, args.source)

    cloud_url = os.getenv("QDRANT_CLOUD_URL", "").strip()
    cloud_key = os.getenv("QDRANT_CLOUD_KEY", "").strip()
    if not cloud_url or not cloud_key:
        print(
            "错误：请先在环境变量中设置 QDRANT_CLOUD_URL 与 QDRANT_CLOUD_KEY",
            file=sys.stderr,
        )
        return 1

    from qdrant_client.models import (
        Distance,
        OptimizersConfigDiff,
        PointStruct,
        VectorParams,
    )

    client, names = _connect_qdrant(
        cloud_url, cloud_key, use_grpc=(args.use_grpc and not args.no_grpc)
    )
    if args.source not in names:
        print(
            f"错误：源集合 {args.source!r} 不存在，当前集合：{names}", file=sys.stderr
        )
        return 1

    print(f"读取源集合 {args.source}（仅拉取 payload，不改动源数据）...", flush=True)
    all_rows = _load_or_scroll_points(
        client,
        args.source,
        page_size=args.scroll_page,
        use_cache=(not args.no_cache),
        refresh_cache=args.refresh_cache,
    )
    valid_rows = [
        (pid, pl, _extract_text(pl)[: args.max_chars]) for pid, pl in all_rows
    ]
    valid_rows = [(pid, pl, txt) for pid, pl, txt in valid_rows if txt.strip()]
    total_chars = sum(len(t) for _, _, t in valid_rows)
    est_tokens = int(total_chars * 0.75)
    print(
        f"源集合总数: {len(all_rows)} | 有效文本条数: {len(valid_rows)} | "
        f"总字符: {total_chars:,} | 粗估 Tokens: ~{est_tokens:,}",
        flush=True,
    )
    if args.dry_run:
        print(
            f"[dry-run] 目标: {args.target} (dim={args.dim}) | 模型: {args.model} | "
            f"端点: {args.api_base} | batch={args.batch_size}, 并发={args.concurrency} | "
            "未调用嵌入接口，未写入。",
            flush=True,
        )
        return 0

    api_key = _resolve_embed_key(args.api_base)
    if not api_key:
        print(
            "错误：缺少与 --api-base 匹配的 EMBEDDING_API_KEY / 对应平台密钥",
            file=sys.stderr,
        )
        return 1

    if args.target in names and args.overwrite:
        print(f"按 --overwrite 重建目标集合 {args.target}...", flush=True)
        client.delete_collection(args.target)
        names.remove(args.target)

    done_ids: set[str] = set()
    deferred_hnsw = False
    if args.target not in names:
        # 写入期关闭后台 HNSW 构建，写完统一打开，避免 CPU/内存争抢
        client.create_collection(
            collection_name=args.target,
            vectors_config=VectorParams(size=args.dim, distance=Distance.COSINE),
            optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
        )
        deferred_hnsw = True
        print(
            f"已创建新集合 {args.target} (dim={args.dim}, COSINE, 写入期暂缓 HNSW 索引)",
            flush=True,
        )
    else:
        done_ids = _existing_ids(client, args.target)
        print(
            f"断点续跑：目标集合 {args.target} 已存在 {len(done_ids)} 条，将自动跳过",
            flush=True,
        )

    pending = [(pid, pl, txt) for pid, pl, txt in valid_rows if pid not in done_ids]
    print(
        f"本次待写入: {len(pending)} 条 "
        f"(embed_batch={args.batch_size}, concurrency={args.concurrency}, upsert_batch={args.upsert_batch})",
        flush=True,
    )
    if not pending:
        print("目标集合已齐备，无需写入。", flush=True)
        return 0

    chunks = [
        pending[i : i + args.batch_size]
        for i in range(0, len(pending), max(1, args.batch_size))
    ]
    embedder = _PooledEmbedder(
        model_name=args.model,
        api_base=args.api_base,
        api_key=api_key,
        expected_dim=args.dim,
        timeout=60.0,
        max_connections=max(4, args.concurrency * 2),
    )

    t0 = time.time()
    written = 0
    buffer_points: List = []
    lock = threading.Lock()
    upsert_batch = max(1, args.upsert_batch)

    def _flush_buffer(force: bool = False) -> None:
        nonlocal written
        while True:
            with lock:
                if not buffer_points or (not force and len(buffer_points) < upsert_batch):
                    return
                take = buffer_points[:upsert_batch] if not force else buffer_points[:]
                del buffer_points[: len(take)]
            _upsert_with_retry(client, args.target, take)
            with lock:
                written += len(take)
                done_now = written
            elapsed = time.time() - t0
            rate = done_now / max(elapsed, 0.001)
            eta = (len(pending) - done_now) / max(rate, 0.001)
            print(
                f"  进度 {done_now}/{len(pending)} ({done_now * 100 // len(pending)}%) "
                f"· {rate:.1f} 条/s · 预计剩余 {eta:.0f}s",
                flush=True,
            )

    def _work(chunk):
        texts = [txt for _, _, txt in chunk]
        vecs = embedder.encode_batch(texts)
        return [
            PointStruct(id=_normalize_point_id(pid), vector=vec, payload=pl)
            for (pid, pl, _), vec in zip(chunk, vecs)
        ]

    workers = max(1, min(args.concurrency, len(chunks)))
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(_work, ch) for ch in chunks]
            for fut in as_completed(futs):
                pts = fut.result()
                with lock:
                    buffer_points.extend(pts)
                _flush_buffer(force=False)
        _flush_buffer(force=True)
    finally:
        embedder.close()

    if deferred_hnsw:
        try:
            client.update_collection(
                collection_name=args.target,
                optimizers_config=OptimizersConfigDiff(indexing_threshold=20000),
            )
            print("已恢复 HNSW 自动索引构建（indexing_threshold=20000）", flush=True)
        except Exception as e:
            print(f"  [警告] 恢复 indexing_threshold 失败：{e}", flush=True)

    time.sleep(1.0)
    final_count = client.get_collection(args.target).points_count or 0
    print(
        f"完成：{args.target} 当前共 {final_count} 条向量（耗时 {time.time() - t0:.1f}s）。",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
