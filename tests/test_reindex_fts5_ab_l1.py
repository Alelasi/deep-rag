# -*- coding: utf-8 -*-
"""L1 离线单测：档 B 语料包导出、Cloudflare 自动续跑、断点回填与安全护栏。"""

from __future__ import annotations

import gzip
import json
import sqlite3
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.L1


def test_validate_target_blocks_protected_and_proj():
    import scripts.reindex_fts5_ab as mod

    for bad in ("", "proj_social", "proj_work", "multidisc_lite_m3", "general_kb"):
        with pytest.raises(ValueError):
            mod._validate_target(bad)
    mod._validate_target("multidisc_b_m3")
    mod._validate_target("multidisc_b_gemma2_768")


def test_cf_daily_quota_error_detection():
    import scripts.reindex_fts5_ab as mod

    assert mod._is_cf_daily_quota_error(429, '{"errors":[{"message":"daily free allocation exceeded"}]}')
    assert mod._is_cf_daily_quota_error(400, '{"errors":[{"code":4006,"message":"You have used up your neurons"}]}')
    assert not mod._is_cf_daily_quota_error(500, "internal server error")
    assert not mod._is_cf_daily_quota_error(200, "daily free allocation")


def test_load_chunks_from_corpus_gz_and_deterministic_uuid(tmp_path: Path):
    import scripts.reindex_fts5_ab as mod

    gz_path = tmp_path / "sample.jsonl.gz"
    body_a = "甲" * 100
    body_b = "乙" * 120
    body_short = "短" * 20
    lines = [
        ["md5a", "历史", False, "历史/a.md", 1, body_a],
        ["md5a", "历史", False, "历史/a_dup.md", 2, body_a],
        ["md5b", "法学", True, "法学/wiki2/b.md", 3, body_b],
        ["md5s", "金融", False, "金融/s.md", 1, body_short],
    ]
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        for row in lines:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    rows, stats = mod._load_chunks_from_corpus_file(gz_path, min_chars=80, include_wiki2=True)
    assert stats["kept"] == 2
    assert stats["dup"] == 1
    assert stats["short"] == 1
    assert rows[0].point_id == str(uuid.uuid5(mod.POINT_ID_NS, "md5a"))
    assert rows[1].is_wiki2 is True

    rows_no_w2, stats_no_w2 = mod._load_chunks_from_corpus_file(gz_path, min_chars=80, include_wiki2=False)
    assert stats_no_w2["kept"] == 1
    assert stats_no_w2["wiki2_skipped"] == 1
    assert rows_no_w2[0].md5 == "md5a"


def test_seed_done_from_qdrant_backfills_sqlite(tmp_path: Path):
    import scripts.reindex_fts5_ab as mod

    rows = [
        mod.ChunkRow("m1", str(uuid.uuid5(mod.POINT_ID_NS, "m1")), "d", "历史", False, "s1", 1, "x" * 90),
        mod.ChunkRow("m2", str(uuid.uuid5(mod.POINT_ID_NS, "m2")), "d", "法学", False, "s2", 1, "y" * 90),
    ]

    class _FakeQdrant:
        def get_collection(self, name):
            assert name == "multidisc_b_m3"
            return SimpleNamespace(points_count=1)

        def scroll(self, **kwargs):
            assert kwargs.get("with_payload") is False
            return [SimpleNamespace(id=rows[0].point_id)], None

    ckpt_path = tmp_path / "ckpt.sqlite"
    ckpt = mod._open_checkpoint(ckpt_path)
    done_set: set[str] = set()
    added = mod._seed_done_from_qdrant(_FakeQdrant(), "multidisc_b_m3", rows, ckpt, done_set)
    assert added == 1
    assert done_set == {"m1"}
    stored = {r[0] for r in ckpt.execute("SELECT md5 FROM done").fetchall()}
    assert stored == {"m1"}
    ckpt.close()


def test_export_corpus_round_robin_and_verify(tmp_path: Path, monkeypatch):
    import scripts.export_tier_b_corpus as exp

    db_path = tmp_path / "fts5_multidisc_kb.sqlite3"
    con = sqlite3.connect(str(db_path))
    con.execute('CREATE TABLE docs ("source" TEXT, "page" INTEGER, "content" TEXT)')
    con.executemany(
        'INSERT INTO docs VALUES (?, ?, ?)',
        [
            ("心理学/a.md", 1, "心" * 90),
            ("心理学/b.md", 2, "理" * 90),
            ("法学/c.md", 1, "法" * 90),
            ("法学/wiki2/d.md", 1, "典" * 90),
            ("法学/dup.md", 2, "法" * 90),
            ("金融/short.md", 1, "短" * 10),
        ],
    )
    con.commit()
    con.close()

    monkeypatch.setattr(exp, "CACHE_DIR", tmp_path)
    out_gz = tmp_path / "out.jsonl.gz"
    meta_json = tmp_path / "out.meta.json"
    meta = exp.export_corpus(out_path=out_gz, meta_path=meta_json, min_chars=80, verify=True)

    assert meta["rows"] == 4
    assert meta["short_dropped"] == 1
    assert meta["dup_dropped"] == 1
    assert meta["non_wiki2"] == 3
    assert meta["wiki2"] == 1
    assert meta["verified"] is True
    assert len(meta["sha256"]) == 64

    with gzip.open(out_gz, "rt", encoding="utf-8") as fh:
        loaded = [json.loads(line) for line in fh if line.strip()]
    # 非 wiki2 轮询优先：心理学/法学交叉，wiki2 排最后
    assert loaded[0][1] == "心理学"
    assert loaded[1][1] == "法学"
    assert loaded[2][1] == "心理学"
    assert loaded[3][2] is True


def test_kaggle_reindex_slice_payload_reorder_and_seed(tmp_path: Path):
    import numpy as np
    import scripts.kaggle_reindex_tier_b as kg

    gz_path = tmp_path / "tier_b.jsonl.gz"
    lines = [
        ["m1", "物理", False, "物理/a.md", 1, "甲" * 120],
        ["m2", "化学", False, "化学/b.md", 2, "乙" * 150],
        ["m3", "历史", True, "历史/wiki2/c.md", 3, "丙" * 180],
    ]
    with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
        for row in lines:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    rows, texts = kg._load_rows(gz_path, "title: {stem} | text: ", limit=1, start_idx=1)
    assert len(rows) == 1
    assert rows[0]["md5"] == "m2"
    assert texts[0].startswith("title: b | text: 乙")

    p_with = kg._build_payload(rows[0], "BAAI/bge-m3", 1024, store_content=True, content_max_chars=50)
    assert len(str(p_with["content"])) == 50
    p_without = kg._build_payload(rows[0], "BAAI/bge-m3", 1024, store_content=False, content_max_chars=50)
    assert "content" not in p_without
    assert p_without["md5"] == "m2"

    # 向量化重排核对：order=[2, 0, 1] 时 pos=0 归回 idx=2
    ordered = np.array([[20.0, 21.0], [0.0, 1.0], [10.0, 11.0]], dtype=np.float32)
    restored = kg._reorder_to_fp16(ordered, [2, 0, 1], 3, 2)
    assert restored.dtype == np.float16
    assert restored[0].tolist() == [0.0, 1.0]
    assert restored[1].tolist() == [10.0, 11.0]
    assert restored[2].tolist() == [20.0, 21.0]

    class _FakeQdrant:
        def get_collection(self, name):
            assert name == "multidisc_b_m3"
            return SimpleNamespace(points_count=1)

        def scroll(self, **kwargs):
            return [SimpleNamespace(id=rows[0]["point_id"])], None

    ckpt = kg._open_ckpt(tmp_path / "k.sqlite")
    done: set[str] = set()
    assert kg._seed_done_from_qdrant(_FakeQdrant(), "multidisc_b_m3", {"m2"}, ckpt, done) == 1
    assert done == {"m2"}
    ckpt.close()


def test_validate_qdrant_url_and_ingest_fail_fast(monkeypatch, capsys):
    import scripts.reindex_fts5_ab as mod

    assert mod._validate_qdrant_url(" https://example.cloud.qdrant.io:6333\n") == "https://example.cloud.qdrant.io:6333"
    secret_multi = "https://secret-a.example:6333\n  https://secret-b.example:6333"
    with pytest.raises(ValueError, match="换行或空白字符"):
        mod._validate_qdrant_url(secret_multi)
    with pytest.raises(ValueError, match="换行或空白字符"):
        mod._validate_qdrant_url("https://bad host.example:6333")
    with pytest.raises(ValueError, match="http/https"):
        mod._validate_qdrant_url("example.cloud.qdrant.io:6333")
    with pytest.raises(ValueError, match="端口号"):
        mod._validate_qdrant_url("https://example.cloud.qdrant.io:notaport")

    called = {"corpus": False}

    def _fail_if_called(_args, _env):
        called["corpus"] = True
        raise AssertionError("不应在 URL 校验前拉取语料包")

    monkeypatch.setattr(mod, "_resolve_corpus_rows", _fail_if_called)
    import argparse

    args = argparse.Namespace(provider="cf-m3", dim=1024, target="multidisc_b_m3")
    env = {
        "CLOUDFLARE_ACCOUNT_ID": "0" * 32,
        "CLOUDFLARE_API_TOKEN": "dummy-cf-token",
        "QDRANT_CLOUD_URL": secret_multi,
        "QDRANT_CLOUD_KEY": "dummy-qdrant-key",
    }
    rc = mod._run_ingest(args, env)
    assert rc == 1
    assert called["corpus"] is False
    err = capsys.readouterr().err
    assert "换行或空白字符" in err
    assert "secret-a.example" not in err
    assert "secret-b.example" not in err

    env_bad_key = dict(env)
    env_bad_key["QDRANT_CLOUD_URL"] = "https://example.cloud.qdrant.io:6333"
    env_bad_key["QDRANT_CLOUD_KEY"] = "line1\nline2"
    rc_key = mod._run_ingest(args, env_bad_key)
    assert rc_key == 1
    err_key = capsys.readouterr().err
    assert "QDRANT_CLOUD_KEY 包含换行或空白字符" in err_key
    assert "line1" not in err_key
    assert "line2" not in err_key

