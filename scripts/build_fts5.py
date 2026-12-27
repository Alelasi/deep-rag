"""流式构建磁盘型 SQLite FTS5 BM25 索引（常驻内存 <100MB）。

用法：
  python scripts/build_fts5.py                       # 为全部有旧 BM25 缓存的集合建库
  python scripts/build_fts5.py --collections multidisc_kb core_kb
  python scripts/build_fts5.py --from-pickle multidisc_kb   # 从旧 pickle 迁移（一次性内存较高）

默认从 Qdrant scroll 分批读取 payload，逐批写入 FTS5，不把全量文档列表
物化到 Python 内存，适合服务器 1GB / 本机 2GB 内存上限。
"""

from __future__ import annotations

import argparse
import gc
import logging
import sys
import time
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.retrieval.cache import CACHE_DIR, fts5_path
from src.retrieval.fts5_bm25 import build_from_docs

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
)
log = logging.getLogger("build_fts5")


def discover_collections() -> list[str]:
    names = []
    for p in sorted(CACHE_DIR.glob("bm25_*.pkl*")):
        stem = p.name[len("bm25_") :]
        for suffix in (".pkl.zst", ".pkl.gz", ".pkl"):
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                break
        if stem and not stem.startswith("test_") and stem not in names:
            names.append(stem)
    return names


def iter_qdrant_docs(collection_name: str, batch_size: int = 5000):
    """从 Qdrant 流式迭代，不保留全量文档。"""
    from src.retrieval.qdrant_client_factory import get_qdrant_client

    client = get_qdrant_client()
    offset = None
    total = 0
    while True:
        pts, offset = client.scroll(
            collection_name=collection_name,
            limit=batch_size,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in pts:
            payload = point.payload or {}
            doc_id = payload.get("doc_id") or str(point.id)
            yield {
                "doc_id": doc_id,
                "content": payload.get("content", ""),
                "source": payload.get("source", ""),
                "page": payload.get("page", 0),
                "metadata": payload,
            }
            total += 1
        if offset is None or not pts:
            break
        if total % 50000 < batch_size:
            log.info("[%s] 已流式读取 %d 块", collection_name, total)
    log.info("[%s] Qdrant 读取完成，共 %d 块", collection_name, total)


def iter_pickle_docs(collection_name: str):
    """从旧 docs_*.pkl.zst 迁移（一次性加载，完成后立即释放）。"""
    from src.retrieval.cache import _doc_cache_path, _load_disk_pickle

    data = _load_disk_pickle(_doc_cache_path(collection_name))
    if isinstance(data, dict):
        docs = data.get("docs", [])
    elif isinstance(data, list):
        docs = data
    else:
        docs = []
    log.info("[%s] 旧 pickle 载入 %d 块，即将写入 FTS5", collection_name, len(docs))
    yield from docs
    docs.clear()
    del data, docs
    gc.collect()


def main() -> int:
    ap = argparse.ArgumentParser(description="流式构建 FTS5 BM25 磁盘索引")
    ap.add_argument(
        "--collections",
        nargs="*",
        default=None,
        help="集合名列表，默认自动发现有旧 BM25 缓存的集合",
    )
    ap.add_argument(
        "--from-pickle",
        action="store_true",
        help="从旧 docs pickle 迁移而非 Qdrant scroll",
    )
    ap.add_argument("--batch-size", type=int, default=5000)
    args = ap.parse_args()

    cols = args.collections or discover_collections()
    if not cols:
        log.error("未发现需要建库的集合")
        return 1
    log.info("待建库集合: %s", cols)

    if not args.from_pickle:
        from src.retrieval.qdrant_client_factory import get_qdrant_client

        existing = {c.name for c in get_qdrant_client().get_collections().collections}
        skip = [c for c in cols if c not in existing]
        if skip:
            log.warning("以下集合在 Qdrant 不存在，跳过（旧缓存残留）: %s", skip)
        cols = [c for c in cols if c in existing]

    for col in cols:
        t0 = time.time()
        target = fts5_path(col)
        src_iter = (
            iter_pickle_docs(col)
            if args.from_pickle
            else iter_qdrant_docs(col, args.batch_size)
        )
        n = build_from_docs(src_iter, target, batch_size=args.batch_size)
        size_mb = target.stat().st_size / 1024 / 1024
        log.info(
            "[%s] 完成: %d 块, %.1f MB, %.1fs -> %s",
            col,
            n,
            size_mb,
            time.time() - t0,
            target,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
