# -*- coding: utf-8 -*-
"""Kaggle Notebooks 零成本全精度向量化 + Qdrant Cloud 批量写入脚本（档 B 406,352 条）。

设计目标：
- 在 Kaggle 免费 `2×T4 16GB`（点 **Save & Run All** 可关机后台运行）上，
  直接读取私有 Dataset 里的 `tier_b_corpus.jsonl.gz`（由本地 `scripts/export_tier_b_corpus.py` 导出），
  零量化误差（FP16）编码并可选保存向量产物或直传 Qdrant Cloud。
- **不硬编码任何密钥**：优先从 Kaggle Secrets 读取 `QDRANT_CLOUD_URL` 与 `QDRANT_CLOUD_KEY`，
  未配置 Secrets 时自动进入「仅计算并保存 `/kaggle/working/` 向量产物」模式，跑完可随时再传。

Kaggle 三步用法：
1. 新建私有 Dataset，上传本地 `temp/tier_b_corpus.jsonl.gz`（`179.73 MB`）。
2. 新建 Notebook：Settings -> Accelerator 选 `GPU T4 x2`，挂载刚才的私有 Dataset；
   如需直传 Qdrant，在 Add-ons -> Secrets 添加 `QDRANT_CLOUD_URL`、`QDRANT_CLOUD_KEY`。
3. 整文件粘进一个 Cell（或运行 `!python kaggle_reindex_tier_b.py`），点 **Save & Run All** 后即可关机。
"""

from __future__ import annotations

import gzip
import json
import os
import sqlite3
import sys
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# ---------------- 可调配置（也可通过环境变量覆盖） ----------------
MODEL_CHOICE = os.getenv("MODEL_CHOICE", "bge-m3").strip().lower()
# 可选："bge-m3"（兼容现网 Render 1024d）、"qwen3-0.6b"（C-MTEB 0.6746 1024d）、"embeddinggemma-2"（768d）

MODEL_SPECS: Dict[str, Dict] = {
    "bge-m3": {
        "hf_id": "BAAI/bge-m3",
        "dim": 1024,
        "default_target": "multidisc_b_m3",
        "batch_size": 128,
        "max_seq_len": 1024,
        "doc_prefix_tpl": "",
    },
    "qwen3-0.6b": {
        "hf_id": "Qwen/Qwen3-Embedding-0.6B",
        "dim": 1024,
        "default_target": "multidisc_b_qwen3_06b",
        "batch_size": 128,
        "max_seq_len": 1024,
        "doc_prefix_tpl": "",
    },
    "embeddinggemma-2": {
        "hf_id": "google/embeddinggemma-2",
        "dim": 768,
        "default_target": "multidisc_b_gemma2_768",
        "batch_size": 128,
        "max_seq_len": 1024,
        "doc_prefix_tpl": "title: {stem} | text: ",
    },
}

POINT_ID_NS = uuid.UUID("c4b7f8d2-5a31-4f8e-9b1c-8e2d6a1f0b93")
PROTECTED_COLLECTIONS = frozenset({"general_kb", "general_kb_m3", "multidisc_lite_m3"})
WORK_DIR = Path(os.getenv("KAGGLE_WORK_DIR", "/kaggle/working" if Path("/kaggle/working").is_dir() else "."))
INPUT_ROOT = Path(os.getenv("KAGGLE_INPUT_ROOT", "/kaggle/input"))
START_IDX = int(os.getenv("START_IDX", "0"))  # >0 时跳过前 N 条，配合 REINDEX_LIMIT 分片
LIMIT = int(os.getenv("REINDEX_LIMIT", "0"))  # >0 时仅跑本片 N 条做冒烟或分段
SAVE_LOCAL_NPY = os.getenv("SAVE_LOCAL_NPY", "1").strip() == "1"
STORE_CONTENT = os.getenv("STORE_CONTENT", "1").strip() == "1"  # 0 可省约 0.63 GiB 磁盘
CONTENT_MAX_CHARS = max(0, int(os.getenv("CONTENT_MAX_CHARS", "1600")))
INDEXING_THRESHOLD_KB = int(os.getenv("INDEXING_THRESHOLD_KB", "10000"))  # Qdrant 官方默认单位为 KB
DEFAULT_UPSERT_BATCH = int(os.getenv("UPSERT_BATCH", "128"))  # 官方建议 64-256，默认取稳妥中值
SEED_FROM_QDRANT = os.getenv("SEED_FROM_QDRANT", "1").strip() == "1"


def _validate_target(name: str) -> None:
    t = (name or "").strip()
    if not t:
        raise ValueError("目标集合名不能为空")
    if t.startswith("proj_") or t in PROTECTED_COLLECTIONS:
        raise ValueError(f"安全护栏拒绝写入现网/生产集合：{t}")


def _get_secret(key: str) -> str:
    val = os.getenv(key, "").strip()
    if val:
        return val
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore

        return str(UserSecretsClient().get_secret(key) or "").strip()
    except Exception:
        return ""


def _find_corpus_file() -> Path:
    explicit = os.getenv("CORPUS_PATH", "").strip()
    if explicit:
        p = Path(explicit)
        if not p.is_file():
            raise FileNotFoundError(f"CORPUS_PATH 不存在：{p}")
        return p
    if INPUT_ROOT.is_dir():
        hits = sorted(INPUT_ROOT.rglob("tier_b_corpus.jsonl.gz"))
        if hits:
            return hits[0]
        hits_any = sorted(INPUT_ROOT.rglob("*.jsonl.gz"))
        if hits_any:
            return hits_any[0]
    local_fallback = Path("temp/tier_b_corpus.jsonl.gz")
    if local_fallback.is_file():
        return local_fallback
    raise FileNotFoundError("未找到 tier_b_corpus.jsonl.gz，请在 Kaggle 挂载私有 Dataset 或设置 CORPUS_PATH。")


def _load_rows(
    corpus_path: Path,
    doc_prefix_tpl: str,
    limit: int = 0,
    start_idx: int = 0,
) -> Tuple[List[dict], List[str]]:
    if start_idx < 0:
        raise ValueError(f"start_idx 不能为负数：{start_idx}")
    rows: List[dict] = []
    texts: List[str] = []
    seen_valid = 0
    with gzip.open(corpus_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            if seen_valid < start_idx:
                seen_valid += 1
                continue
            seen_valid += 1
            item = json.loads(s)
            md5, disc, is_w2, src_s, page, content = (
                str(item[0]),
                str(item[1]),
                bool(item[2]),
                str(item[3]),
                int(item[4] or 0),
                str(item[5] or ""),
            )
            stem = Path(src_s.replace("\\", "/")).stem if src_s else "document"
            prefix = doc_prefix_tpl.format(stem=stem) if doc_prefix_tpl else ""
            rows.append(
                {
                    "md5": md5,
                    "point_id": str(uuid.uuid5(POINT_ID_NS, md5)),
                    "discipline": disc,
                    "is_wiki2": is_w2,
                    "source": src_s,
                    "page": page,
                    "content": content,
                }
            )
            texts.append(prefix + content)
            if limit > 0 and len(rows) >= limit:
                break
    return rows, texts


def _build_payload(
    row: dict,
    model_id: str,
    dim: int,
    store_content: bool = True,
    content_max_chars: int = 1600,
) -> Dict[str, object]:
    payload: Dict[str, object] = {
        "source": row["source"],
        "page": row["page"],
        "discipline": row["discipline"],
        "is_wiki2": row["is_wiki2"],
        "md5": row["md5"],
        "embed_model": model_id,
        "embed_dim": dim,
    }
    if store_content:
        payload["content"] = str(row["content"])[:content_max_chars]
    return payload


def _reorder_to_fp16(vecs_ordered, order: List[int], num_rows: int, dim: int):
    """向量化重排回原始顺序并转 float16，减少 Python 循环与内存峰值。"""
    import numpy as np

    vecs_f16 = np.empty((num_rows, dim), dtype=np.float16)
    if num_rows == 0:
        return vecs_f16
    order_arr = np.asarray(order, dtype=np.int64)
    ordered_f16 = np.asarray(vecs_ordered, dtype=np.float16)
    vecs_f16[order_arr] = ordered_f16
    return vecs_f16


def _seed_done_from_qdrant(qcli, target: str, valid_md5s: set[str], ckpt: sqlite3.Connection, done: set[str]) -> int:
    """从目标 Qdrant 集合回填已有 md5（仅拉 payload.md5 或按 uuid 映射）。"""
    info = qcli.get_collection(target)
    if not (info.points_count or 0):
        return 0
    pid_to_md5 = {str(uuid.uuid5(POINT_ID_NS, m)): m for m in valid_md5s}
    offset = None
    added = 0
    batch: List[Tuple[str]] = []
    while True:
        pts, next_offset = qcli.scroll(
            collection_name=target,
            limit=1000,
            offset=offset,
            with_payload=False,
            with_vectors=False,
        )
        for pt in pts:
            m = pid_to_md5.get(str(pt.id))
            if m and m not in done:
                done.add(m)
                batch.append((m,))
        if len(batch) >= 2000:
            ckpt.executemany("INSERT OR IGNORE INTO done(md5) VALUES(?)", batch)
            ckpt.commit()
            added += len(batch)
            batch.clear()
        if next_offset is None or not pts:
            break
        offset = next_offset
    if batch:
        ckpt.executemany("INSERT OR IGNORE INTO done(md5) VALUES(?)", batch)
        ckpt.commit()
        added += len(batch)
    return added


def _ensure_deps(need_qdrant: bool) -> None:
    import importlib.util
    import subprocess

    pkgs = []
    if importlib.util.find_spec("sentence_transformers") is None:
        pkgs.append("sentence-transformers")
    if need_qdrant and importlib.util.find_spec("qdrant_client") is None:
        pkgs.append("qdrant-client")
    if pkgs:
        print(f"[setup] 安装缺失依赖：{pkgs}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


def _open_ckpt(ckpt_path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(str(ckpt_path))
    con.execute("CREATE TABLE IF NOT EXISTS done (md5 TEXT PRIMARY KEY)")
    con.commit()
    return con


def _create_or_open_qdrant(q_url: str, q_key: str, target: str, dim: int):
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        OptimizersConfigDiff,
        ScalarQuantization,
        ScalarQuantizationConfig,
        ScalarType,
        VectorParams,
    )

    cli = QdrantClient(url=q_url, api_key=q_key, timeout=90, prefer_grpc=False, check_compatibility=False)
    existing = [c.name for c in cli.get_collections().collections]
    created = False
    if target not in existing:
        cli.create_collection(
            collection_name=target,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE, on_disk=True),
            quantization_config=ScalarQuantization(
                scalar=ScalarQuantizationConfig(type=ScalarType.INT8, quantile=0.99, always_ram=True)
            ),
            optimizers_config=OptimizersConfigDiff(indexing_threshold=0),
        )
        created = True
        print(f"[qdrant] 已创建 {target} (dim={dim}, on_disk=True, SQ int8, 暂缓 HNSW)", flush=True)
    return cli, created


def main() -> int:
    if MODEL_CHOICE not in MODEL_SPECS:
        raise ValueError(f"不支持的 MODEL_CHOICE={MODEL_CHOICE}，可选：{list(MODEL_SPECS)}")
    spec = MODEL_SPECS[MODEL_CHOICE]
    dim = int(spec["dim"])
    target = os.getenv("QDRANT_TARGET", spec["default_target"]).strip()
    _validate_target(target)

    q_url = _get_secret("QDRANT_CLOUD_URL")
    q_key = _get_secret("QDRANT_CLOUD_KEY")
    upload_mode = bool(q_url and q_key)
    _ensure_deps(need_qdrant=upload_mode)

    import numpy as np
    import torch
    from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

    corpus_path = _find_corpus_file()
    print(f"[corpus] {corpus_path} ({corpus_path.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)
    rows, texts = _load_rows(corpus_path, spec["doc_prefix_tpl"], limit=LIMIT, start_idx=START_IDX)
    print(
        f"[corpus] 已加载 {len(rows):,} 条 (start={START_IDX}, limit={LIMIT}) | "
        f"model={spec['hf_id']} ({dim}d) | upload_qdrant={upload_mode} | store_content={STORE_CONTENT}",
        flush=True,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_gpus = torch.cuda.device_count() if device == "cuda" else 0
    print(f"[hw] device={device} gpus={n_gpus}", flush=True)
    model_kwargs = {"torch_dtype": torch.float16} if device == "cuda" else {}
    model = SentenceTransformer(spec["hf_id"], device=device, model_kwargs=model_kwargs)
    model.max_seq_length = int(spec["max_seq_len"])

    # 按文本长度排序编码可显著减少 padding，吞吐提升约 2-3 倍
    lengths = [len(t) for t in texts]
    order = sorted(range(len(lengths)), key=lengths.__getitem__)
    del lengths
    ordered_texts = [texts[i] for i in order]
    del texts  # 及时释放未排序文本引用，降低主进程峰值内存

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    batch_sz = int(os.getenv("EMBED_BATCH_SIZE", str(spec["batch_size"])))
    t0 = time.perf_counter()

    if n_gpus >= 2:
        print(f"[embed] 启用多卡池 ({n_gpus} GPUs) FP16 编码...", flush=True)
        pool = model.start_multi_process_pool()
        try:
            vecs_ordered = model.encode_multi_process(
                ordered_texts,
                pool,
                batch_size=batch_sz,
                normalize_embeddings=True,
                chunk_size=max(2048, batch_sz * 16),
            )
        finally:
            model.stop_multi_process_pool(pool)
    else:
        print(f"[embed] 单卡 {device} FP16 编码 (batch={batch_sz})...", flush=True)
        vecs_ordered = model.encode(
            ordered_texts,
            batch_size=batch_sz,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=True,
        )

    del ordered_texts
    vecs_f16 = _reorder_to_fp16(vecs_ordered, order, len(rows), dim)
    del vecs_ordered, order
    embed_s = time.perf_counter() - t0
    print(f"[embed] 完成 {len(rows):,} 条，耗时 {embed_s:.1f}s ({len(rows) / max(0.1, embed_s):.1f} 条/s)", flush=True)

    if SAVE_LOCAL_NPY:
        suffix = f"_s{START_IDX}" if START_IDX > 0 else ""
        npy_path = WORK_DIR / f"{target}{suffix}_fp16.npy"
        ids_path = WORK_DIR / f"{target}{suffix}_md5.json"
        np.save(npy_path, vecs_f16)
        ids_path.write_text(json.dumps([r["md5"] for r in rows]), encoding="utf-8")
        print(f"[save] 已保存 {npy_path} ({npy_path.stat().st_size / (1024 * 1024):.1f} MB)", flush=True)

    if not upload_mode:
        print("[done] 未配置 QDRANT_CLOUD_URL / QDRANT_CLOUD_KEY Secrets，已完成向量计算并落盘 Kaggle Output。", flush=True)
        return 0

    from qdrant_client.models import OptimizersConfigDiff, PointStruct

    qcli, created = _create_or_open_qdrant(q_url, q_key, target, dim)
    ckpt = _open_ckpt(WORK_DIR / f".kaggle_ckpt_{target}.sqlite")
    done = {r[0] for r in ckpt.execute("SELECT md5 FROM done").fetchall()}
    if SEED_FROM_QDRANT:
        seeded = _seed_done_from_qdrant(qcli, target, {r["md5"] for r in rows}, ckpt, done)
        if seeded:
            print(f"[ckpt] 从 Qdrant 云端回填 {seeded:,} 条已完成 md5", flush=True)
    upsert_batch = max(1, DEFAULT_UPSERT_BATCH)
    t1 = time.perf_counter()
    uploaded = 0

    for start in range(0, len(rows), upsert_batch):
        chunk_rows = rows[start : start + upsert_batch]
        pts = []
        new_md5s = []
        for offset, r in enumerate(chunk_rows):
            if r["md5"] in done:
                continue
            vec = vecs_f16[start + offset].astype(np.float32).tolist()
            pts.append(
                PointStruct(
                    id=r["point_id"],
                    vector=vec,
                    payload=_build_payload(
                        r,
                        model_id=spec["hf_id"],
                        dim=dim,
                        store_content=STORE_CONTENT,
                        content_max_chars=CONTENT_MAX_CHARS,
                    ),
                )
            )
            new_md5s.append((r["md5"],))
        if not pts:
            continue
        is_last = start + upsert_batch >= len(rows)
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                qcli.upsert(collection_name=target, points=pts, wait=is_last)
                last_err = None
                break
            except Exception as e:
                last_err = e
                time.sleep(min(20.0, 2.0**attempt))
        if last_err is not None:
            ckpt.close()
            raise RuntimeError(f"Qdrant upsert 失败：{last_err}")
        ckpt.executemany("INSERT OR IGNORE INTO done(md5) VALUES(?)", new_md5s)
        ckpt.commit()
        uploaded += len(pts)
        if uploaded % (upsert_batch * 20) == 0 or is_last:
            print(f"[qdrant] 已上传 +{uploaded:,}/{len(rows):,} ({time.perf_counter() - t1:.1f}s)", flush=True)

    ckpt.close()
    if created or (LIMIT == 0 and START_IDX == 0):
        qcli.update_collection(
            collection_name=target,
            optimizers_config=OptimizersConfigDiff(indexing_threshold=INDEXING_THRESHOLD_KB),
        )
        print(f"[qdrant] 已恢复 HNSW indexing_threshold={INDEXING_THRESHOLD_KB} KB", flush=True)
    final_cnt = qcli.get_collection(target).points_count or 0
    print(f"[done] 集合 {target} 当前共 {final_cnt:,} 条向量。", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
