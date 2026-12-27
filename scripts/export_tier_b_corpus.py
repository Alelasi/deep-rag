# -*- coding: utf-8 -*-
"""导出档 B 去重纯文本语料包（`.jsonl.gz`），供 GitHub Actions / Kaggle 无本机依赖离线灌库。

输出位于已 `.gitignore` 的 `temp/` 目录，严禁提交到公开 Git 仓库：
  - `temp/tier_b_corpus.jsonl.gz` : 紧凑 JSONL 数组 `[md5, discipline, is_wiki2, source, page, content]`
  - `temp/tier_b_corpus.meta.json`: 行数、压缩字节数、SHA-256、学科数、字符数统计

默认规则与 `scripts/reindex_fts5_ab.py` 完全一致：
  - 读取 `data/cache/fts5_multidisc_kb.sqlite3`（只读 `mode=ro`）
  - 剔除 `<80` 字残片 + MD5 全库去重
  - 按「非 wiki2 学科轮询优先 -> wiki2 学科轮询」交叉排序（保证第 1 天先灌完的切片也覆盖全部学科）
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sqlite3
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = ROOT / "data" / "cache"
TEMP_DIR = ROOT / "temp"


def _discipline_of(source: str) -> Tuple[str, bool]:
    norm = (source or "").replace("\\", "/")
    is_w2 = "wiki2/" in norm.lower() or "/wiki2" in norm.lower()
    first = norm.split("/", 1)[0].strip() if norm else "未分类"
    return (first or "未分类"), is_w2


def _round_robin_indices(groups: Dict[str, List[tuple]]) -> List[tuple]:
    keys = sorted(groups.keys())
    max_len = max((len(groups[k]) for k in keys), default=0)
    out: List[tuple] = []
    for idx in range(max_len):
        for k in keys:
            bucket = groups[k]
            if idx < len(bucket):
                out.append(bucket[idx])
    return out


def export_corpus(
    *,
    out_path: Path,
    meta_path: Optional[Path] = None,
    min_chars: int = 80,
    max_chars: int = 1600,
    include_wiki2: bool = True,
    include_extra_dbs: bool = False,
    limit: int = 0,
    compresslevel: int = 6,
    verify: bool = True,
) -> Dict:
    """导出并可选回读校验 `.jsonl.gz` 语料包，返回元数据字典。"""
    db_names = ["fts5_multidisc_kb.sqlite3"]
    if include_extra_dbs:
        db_names.extend(["fts5_core_kb.sqlite3", "fts5_multidisc_en.sqlite3"])

    seen: set[str] = set()
    non_wiki_groups: Dict[str, List[tuple]] = defaultdict(list)
    wiki2_groups: Dict[str, List[tuple]] = defaultdict(list)
    raw = 0
    short = 0
    dup = 0
    wiki2_skipped = 0

    for db_name in db_names:
        db_path = CACHE_DIR / db_name
        if not db_path.is_file():
            continue
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        for src, page, content in con.execute('SELECT "source", "page", "content" FROM docs'):
            raw += 1
            text = (content or "").strip()
            src_s = src or ""
            disc, is_w2 = _discipline_of(src_s)
            if is_w2 and not include_wiki2:
                wiki2_skipped += 1
                continue
            if len(text) < min_chars:
                short += 1
                continue
            # 去重与编码均以截断前全文计算 md5，保持与 reindex_fts5_ab.py ID 完全一致
            md5 = hashlib.md5(text.encode("utf-8", errors="ignore")).hexdigest()
            if md5 in seen:
                dup += 1
                continue
            seen.add(md5)
            rec = (md5, disc, bool(is_w2), src_s, int(page or 0), text[:max_chars])
            if is_w2:
                wiki2_groups[disc].append(rec)
            else:
                non_wiki_groups[disc].append(rec)
        con.close()

    ordered = _round_robin_indices(non_wiki_groups)
    if include_wiki2:
        ordered.extend(_round_robin_indices(wiki2_groups))
    if limit > 0:
        ordered = ordered[:limit]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    t0 = time.perf_counter()
    total_chars = 0
    with tmp_path.open("wb") as raw_fh:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, compresslevel=compresslevel, mtime=0) as gz:
            for rec in ordered:
                total_chars += len(rec[5])
                line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
                gz.write(line.encode("utf-8"))
    tmp_path.replace(out_path)

    sha256 = hashlib.sha256()
    with out_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            sha256.update(chunk)
    gz_bytes = out_path.stat().st_size
    elapsed = round(time.perf_counter() - t0, 2)

    if verify:
        read_count = 0
        with gzip.open(out_path, "rt", encoding="utf-8") as gz_in:
            for line in gz_in:
                if line.strip():
                    read_count += 1
        if read_count != len(ordered):
            raise RuntimeError(f"回读行数不一致: expect={len(ordered)} got={read_count}")

    non_w2_cnt = sum(1 for r in ordered if not r[2])
    w2_cnt = len(ordered) - non_w2_cnt
    discs = len({r[1] for r in ordered})
    head_1k_discs = len({r[1] for r in ordered[:1000]})
    meta = {
        "file": str(out_path),
        "rows": len(ordered),
        "raw": raw,
        "short_dropped": short,
        "dup_dropped": dup,
        "wiki2_skipped": wiki2_skipped,
        "non_wiki2": non_w2_cnt,
        "wiki2": w2_cnt,
        "disciplines": discs,
        "head_1000_disciplines": head_1k_discs,
        "total_chars": total_chars,
        "max_chars_stored": max_chars,
        "min_chars": min_chars,
        "gzip_bytes": gz_bytes,
        "gzip_mb": round(gz_bytes / (1024 * 1024), 2),
        "sha256": sha256.hexdigest(),
        "elapsed_s": elapsed,
        "verified": verify,
        "dbs": db_names,
    }
    if meta_path is not None:
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return meta


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="导出档 B 去重纯文本 .jsonl.gz 供云端无人值守灌库")
    p.add_argument("--out", default=str(TEMP_DIR / "tier_b_corpus.jsonl.gz"), help="输出 .jsonl.gz 路径")
    p.add_argument("--meta", default=str(TEMP_DIR / "tier_b_corpus.meta.json"), help="输出元数据 JSON 路径")
    p.add_argument("--min-chars", type=int, default=80)
    p.add_argument("--max-chars", type=int, default=1600, help="导出单块截断字符上限（默认 1600，与入库一致）")
    p.add_argument("--no-wiki2", action="store_true")
    p.add_argument("--include-extra-dbs", action="store_true", help="附加 core_kb 与 multidisc_en")
    p.add_argument("--limit", type=int, default=0, help="仅导出前 N 条（调试用）")
    p.add_argument("--compresslevel", type=int, default=6, help="gzip 压缩等级 1–9（默认 6）")
    p.add_argument("--no-verify", action="store_true")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    meta = export_corpus(
        out_path=Path(args.out),
        meta_path=Path(args.meta) if args.meta else None,
        min_chars=args.min_chars,
        max_chars=args.max_chars,
        include_wiki2=(not args.no_wiki2),
        include_extra_dbs=args.include_extra_dbs,
        limit=args.limit,
        compresslevel=max(1, min(9, args.compresslevel)),
        verify=(not args.no_verify),
    )
    print(json.dumps(meta, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
