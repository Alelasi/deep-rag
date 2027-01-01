# -*- coding: utf-8 -*-
"""针对五大低覆盖核心模块的纯离线 L1 单元测试。

覆盖模块：
1. src/retrieval/qdrant_indexer.py
2. src/config.py
3. src/pipeline/run.py
4. src/rag/react.py
5. src/observability/tracer.py

约束：零外网、零新增依赖、全部外部依赖均通过 monkeypatch / SimpleNamespace 模拟。
"""

from __future__ import annotations

import builtins
import json
import logging
import sys
import types
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

pytestmark = pytest.mark.L1


# =============================================================================
# 1. src/retrieval/qdrant_indexer.py
# =============================================================================


class _FakeEmbedder:
    """返回固定维度向量的假嵌入器。"""

    def __init__(self, dim: int = 3, fail: bool = False):
        self.dim = dim
        self.fail = fail
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]):
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("embed failure")

        class _Arr:
            def __init__(self, rows):
                self._rows = rows

            def tolist(self):
                return self._rows

        return _Arr([[0.1] * self.dim for _ in texts])


class _FakePoint:
    def __init__(self, pid: int, payload: dict):
        self.id = pid
        self.payload = payload


class _FakeQdrantClient:
    def __init__(self, points=None):
        self.points = list(points or [])
        self.deleted_calls: list[dict] = []

    def scroll(
        self,
        collection_name,
        limit=1000,
        offset=None,
        with_payload=True,
        with_vectors=False,
    ):
        return list(self.points), None

    def delete(self, collection_name, points_selector):
        self.deleted_calls.append(
            {"collection_name": collection_name, "points_selector": points_selector}
        )


class _FakeRetriever:
    def __init__(
        self,
        collection_name: str = "test_kb",
        ready: bool = False,
        existing_count: int = 0,
        client=None,
        fail_times: int = 0,
    ):
        self.collection_name = collection_name
        self._ready = ready
        self._count = existing_count
        self.client = client
        self._fail_times = fail_times
        self.added: list[dict] = []

    def is_ready(self) -> bool:
        return self._ready

    def count(self) -> int:
        return self._count

    def add_documents(self, documents, embeddings, metadatas, ids):
        if self._fail_times > 0:
            self._fail_times -= 1
            raise RuntimeError("transient qdrant error")
        self.added.append(
            {
                "documents": list(documents),
                "embeddings": list(embeddings),
                "metadatas": list(metadatas),
                "ids": list(ids),
            }
        )
        self._count += len(documents)
        self._ready = True


def _make_fake_indexer(monkeypatch, retriever: _FakeRetriever, embedder=None):
    import src.retrieval.qdrant_indexer as qi

    # 离线单测隔离 tiktoken 词表下载，避免干净 Runner 无缓存触发 SocketBlockedError
    monkeypatch.setattr(qi, "_token_length", len)
    monkeypatch.setattr(qi, "get_qdrant_retriever", lambda name: retriever)
    idx = qi.QdrantIndexer(retriever.collection_name)
    idx._embedder = embedder or _FakeEmbedder()
    return qi, idx


def test_qi_token_length_and_cfg_fallback(monkeypatch):
    import src.retrieval.qdrant_indexer as qi

    # _cfg 当 _config 为 None 时回落默认值
    monkeypatch.setattr(qi, "_config", None)
    assert qi._cfg("NON_EXISTENT", 42) == 42

    # 强制 ImportError 走 CJK/ASCII 启发式估算路径
    real_import = builtins.__import__

    def _no_tiktoken(name, *args, **kwargs):
        if name == "tiktoken":
            raise ImportError("mocked missing tiktoken")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_tiktoken)
    assert qi._token_length("你好世界abcd") == int(4 * 1.5 + 4 * 0.25)

    # 模拟 tiktoken 正常编码分支
    fake_tiktoken = types.SimpleNamespace(
        get_encoding=lambda enc: types.SimpleNamespace(encode=lambda t: [1] * len(t))
    )
    monkeypatch.setitem(sys.modules, "tiktoken", fake_tiktoken)
    monkeypatch.setattr(builtins, "__import__", real_import)
    assert qi._token_length("abc") == 3


def test_qi_active_exts_fallback_and_common_section(monkeypatch):
    import src.retrieval.qdrant_indexer as qi

    # 正常调用包含基础纯文本格式
    assert qi.BASE_EXTS.issubset(qi._active_exts())

    # parsers.supported_exts 抛异常时自动退回 BASE_EXTS
    import src.retrieval.parsers as parsers_mod

    monkeypatch.setattr(
        parsers_mod,
        "supported_exts",
        lambda: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    assert qi._active_exts() == qi.BASE_EXTS

    # _common_section 覆盖相同、公共前缀、无公共前缀三分支
    assert qi._common_section("A > B", "A > B") == "A > B"
    assert qi._common_section("A > B > C", "A > B > D") == "A > B"
    assert qi._common_section("X", "Y > Z") == "X"
    assert qi._common_section("X > Y", "Z") == "Z"


def test_qi_coalesce_small_blocks_rules(monkeypatch):
    import src.retrieval.qdrant_indexer as qi

    # 单块或关闭阈值原样返回
    single = [{"text": "hi", "file_page": 1, "section": "A"}]
    assert qi._coalesce_small_blocks(single) == single

    monkeypatch.setattr(qi, "COALESCE_MIN_CHARS", 0)
    two = [
        {"text": "a", "file_page": 1, "section": "A"},
        {"text": "b", "file_page": 1, "section": "B"},
    ]
    assert qi._coalesce_small_blocks(two) == two

    monkeypatch.setattr(qi, "COALESCE_MIN_CHARS", 100)
    # 1) 同页两小块合并并取公共标题前缀
    blocks_same_page = [
        {"text": "short one", "file_page": 1, "section": "Chap > Sec1"},
        {"text": "short two", "file_page": 1, "section": "Chap > Sec2"},
    ]
    merged = qi._coalesce_small_blocks(blocks_same_page)
    assert len(merged) == 1
    assert merged[0]["section"] == "Chap"
    assert "short one" in merged[0]["text"] and "short two" in merged[0]["text"]
    # 不原地修改输入
    assert blocks_same_page[0]["text"] == "short one"

    # 2) 不跨 file_page 合并
    blocks_diff_page = [
        {"text": "short one", "file_page": 1, "section": "Chap > Sec1"},
        {"text": "short two", "file_page": 2, "section": "Chap > Sec2"},
    ]
    assert len(qi._coalesce_small_blocks(blocks_diff_page)) == 2

    # 3) 大块不吸进前面的小块
    blocks_small_then_big = [
        {"text": "tiny", "file_page": 1, "section": "Chap > S1"},
        {"text": "x" * 150, "file_page": 1, "section": "Chap > Big"},
    ]
    res = qi._coalesce_small_blocks(blocks_small_then_big)
    assert len(res) == 2
    assert res[1]["section"] == "Chap > Big"


def test_qi_index_directory_ex_skip_and_force_and_write_protect(monkeypatch, tmp_path):
    from src import config as cfg

    # 准备测试文件
    (tmp_path / "a.txt").write_text(
        "这是用于测试 QdrantIndexer 分块和写入的较长中文文本内容。",
        encoding="utf-8",
    )
    (tmp_path / "short.txt").write_text("太短", encoding="utf-8")
    (tmp_path / ".hidden.txt").write_text("should ignore hidden file", encoding="utf-8")
    (tmp_path / "~$lock.txt").write_text("should ignore temp lock", encoding="utf-8")
    (tmp_path / "skip.bin").write_text("unsupported extension", encoding="utf-8")

    # 1) skip 模式：集合已就绪时直接跳过
    ret_ready = _FakeRetriever(collection_name="test_kb", ready=True, existing_count=7)
    qi, idx = _make_fake_indexer(monkeypatch, ret_ready)
    stats_skip = idx.index_directory_ex(str(tmp_path), mode="skip")
    assert stats_skip.added == 0 and stats_skip.updated == 0
    assert ret_ready.added == []

    # 2) skip 模式：空集合首次写入（含非受保护集合）
    ret_empty = _FakeRetriever(collection_name="test_kb", ready=False)
    qi, idx_empty = _make_fake_indexer(monkeypatch, ret_empty)
    stats_first = idx_empty.index_directory_ex(
        str(tmp_path), mode="skip", max_workers=1
    )
    assert stats_first.added >= 1
    assert idx_empty.get_bm25()[0] is not None
    assert idx_empty.get_collection() is ret_empty
    assert idx_empty.get_all_collections() == [ret_empty]

    # 3) force 模式：已有数据计入 updated 且不删集合
    monkeypatch.setattr(cfg, "INDEX_PRUNE_DELETED", False)
    stats_force = idx_empty.index_directory_ex(
        str(tmp_path), mode="force", prune=True, max_workers=2
    )
    assert stats_force.updated >= 1
    assert stats_force.deleted == 0

    # 4) index_directory 契约返回 int
    ret_int = _FakeRetriever(collection_name="test_kb2", ready=False)
    _, idx_int = _make_fake_indexer(monkeypatch, ret_int)
    written = idx_int.index_directory(str(tmp_path), batch_size=10, max_workers=1)
    assert isinstance(written, int) and written >= 1

    # 5) proj_* 写保护拒绝 incremental / force / prune / index_texts
    monkeypatch.setattr(cfg, "ALLOW_WRITE_PROJ", False)
    ret_proj = _FakeRetriever(collection_name="proj_prod", ready=False)
    _, idx_proj = _make_fake_indexer(monkeypatch, ret_proj)
    with pytest.raises(PermissionError):
        idx_proj.index_directory_ex(str(tmp_path), mode="incremental")
    with pytest.raises(PermissionError):
        idx_proj.index_directory_ex(str(tmp_path), mode="force")
    with pytest.raises(PermissionError):
        idx_proj.index_directory_ex(str(tmp_path), mode="skip", prune=True)
    with pytest.raises(PermissionError):
        idx_proj.index_texts([{"content": "blocked"}])

    # 空 proj_* + mode="skip" 留警告但不拦截（历史兼容行为）
    stats_proj_skip = idx_proj.index_directory_ex(str(tmp_path), mode="skip")
    assert stats_proj_skip.added >= 1

    # 6) 非法 mode 与不存在目录
    with pytest.raises(ValueError):
        idx_empty.index_directory_ex(str(tmp_path), mode="invalid_mode")
    with pytest.raises(FileNotFoundError):
        idx_empty.index_directory_ex(str(tmp_path / "missing_dir"), mode="skip")


def test_qi_incremental_prune_retry_and_index_texts(monkeypatch, tmp_path):
    from src import config as cfg
    from src.retrieval.incremental import file_fingerprint

    f_same = tmp_path / "same.txt"
    f_changed = tmp_path / "changed.txt"
    f_new = tmp_path / "new.txt"
    f_same.write_text("保持不变的文件内容，用于测试指纹跳过逻辑。", encoding="utf-8")
    f_changed.write_text(
        "修改后的文件内容，用于测试增量更新与孤儿块清理。", encoding="utf-8"
    )
    f_new.write_text("新增的文件内容，用于测试增量新增写入分支。", encoding="utf-8")

    same_hash, _ = file_fingerprint(f_same)
    client = _FakeQdrantClient(
        points=[
            _FakePoint(
                1,
                {
                    "source": "same.txt",
                    "doc_id": "d_same_0",
                    "chunk_index": 0,
                    "content_hash": same_hash,
                },
            ),
            _FakePoint(
                2,
                {
                    "source": "changed.txt",
                    "doc_id": "d_chg_0",
                    "chunk_index": 0,
                    "content_hash": "old_hash",
                },
            ),
            _FakePoint(
                3,
                {
                    "source": "changed.txt",
                    "doc_id": "d_chg_1",
                    "chunk_index": 1,
                    "content_hash": "old_hash",
                },
            ),
            _FakePoint(
                4,
                {
                    "source": "deleted.txt",
                    "doc_id": "d_del_0",
                    "chunk_index": 0,
                    "content_hash": "dead_hash",
                },
            ),
        ]
    )
    ret = _FakeRetriever(collection_name="test_inc", client=client, fail_times=1)
    qi, idx = _make_fake_indexer(monkeypatch, ret)
    monkeypatch.setattr(qi.time, "sleep", lambda _s: None)
    monkeypatch.setattr(cfg, "INDEX_PRUNE_DELETED", True)
    monkeypatch.setenv("INDEX_PII_REDACT", "false")

    stats = idx.index_directory_ex(
        str(tmp_path), mode="incremental", prune=True, batch_size=2, max_workers=1
    )
    assert stats.skipped == 1
    assert stats.added >= 1
    assert stats.updated >= 1
    # 孤儿块 d_chg_1（point 3）与已删文件 d_del_0（point 4）都被删除
    assert stats.deleted == 2
    assert len(client.deleted_calls) >= 2

    # 全部未变化分支
    f_changed_hash, _ = file_fingerprint(f_changed)
    f_new_hash, _ = file_fingerprint(f_new)
    client_unchanged = _FakeQdrantClient(
        points=[
            _FakePoint(
                1,
                {
                    "source": "same.txt",
                    "doc_id": "a",
                    "chunk_index": 0,
                    "content_hash": same_hash,
                },
            ),
            _FakePoint(
                2,
                {
                    "source": "changed.txt",
                    "doc_id": "b",
                    "chunk_index": 0,
                    "content_hash": f_changed_hash,
                },
            ),
            _FakePoint(
                3,
                {
                    "source": "new.txt",
                    "doc_id": "c",
                    "chunk_index": 0,
                    "content_hash": f_new_hash,
                },
            ),
        ]
    )
    ret_u = _FakeRetriever(collection_name="test_inc_u", client=client_unchanged)
    _, idx_u = _make_fake_indexer(monkeypatch, ret_u)
    stats_u = idx_u.index_directory_ex(str(tmp_path), mode="incremental", prune=True)
    assert stats_u.skipped == 3 and stats_u.added == 0 and stats_u.deleted == 0

    # 写入失败时回滚新增点并抛出异常
    bad_embed = _FakeEmbedder(fail=True)
    ret_fail = _FakeRetriever(collection_name="test_rb", client=_FakeQdrantClient())
    _, idx_fail = _make_fake_indexer(monkeypatch, ret_fail, embedder=bad_embed)
    with pytest.raises(RuntimeError, match="embed failure"):
        idx_fail.index_directory_ex(str(tmp_path), mode="incremental")
    assert len(ret_fail.client.deleted_calls) == 1

    # index_texts 空内容返回 0，正常内容返回写入块数
    assert idx.index_texts([{"content": "   "}]) == 0
    assert idx.index_texts([{"content": "内存文本测试内容", "source": "mem.txt"}]) == 1

    # _delete_points 边界：空列表 / 无 client / delete 抛异常不崩
    assert idx._delete_points([None]) == 0
    ret_noclient = _FakeRetriever(collection_name="test_nc", client=None)
    _, idx_nc = _make_fake_indexer(monkeypatch, ret_noclient)
    assert idx_nc._delete_points([1]) == 0

    class _FailDeleteClient(_FakeQdrantClient):
        def delete(self, collection_name, points_selector):
            raise RuntimeError("delete boom")

    ret_fd = _FakeRetriever(collection_name="test_fd", client=_FailDeleteClient())
    _, idx_fd = _make_fake_indexer(monkeypatch, ret_fd)
    assert idx_fd._delete_points([1, 2]) == 0


def test_qi_parse_fallback_and_cache(monkeypatch, tmp_path):
    import src.retrieval.parsers as parsers_mod
    import src.retrieval.qdrant_indexer as qi

    f = tmp_path / "doc.md"
    f.write_text("这是一段超过二十个字符的 Markdown 回落解析正文。", encoding="utf-8")
    f_nonbase = tmp_path / "doc.pdf"
    f_nonbase.write_bytes(b"%PDF")

    monkeypatch.setattr(
        parsers_mod,
        "parse_file",
        lambda fp: (_ for _ in ()).throw(RuntimeError("parser crash")),
    )
    ret = _FakeRetriever(collection_name="test_parse")
    _, idx = _make_fake_indexer(monkeypatch, ret)
    blocks = idx._parse_blocks(f)
    assert len(blocks) == 1 and blocks[0]["ext"] == ".md"
    assert idx._parse_blocks(f_nonbase) == []

    # _read_file_chunks_ex 解析异常返回 ([], False)
    monkeypatch.setattr(
        idx, "_parse_blocks", lambda fp: (_ for _ in ()).throw(OSError("bad read"))
    )
    chunks, ok = idx._read_file_chunks_ex(f, tmp_path)
    assert chunks == [] and ok is False
    assert idx._read_file_chunks(f, tmp_path) == []

    # _get_embedder 懒加载分支（强制走 local，隔离本机 .env 的 http 后端）
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    fake_mc = types.SimpleNamespace(get_embedding_model=lambda m, d: ("loaded", m, d))
    monkeypatch.setitem(sys.modules, "src.ui.model_cache", fake_mc)
    idx._embedder = None
    assert idx._get_embedder()[0] == "loaded"

    # get_qdrant_indexer 缓存分支
    monkeypatch.setattr(qi, "_indexers", {})
    monkeypatch.setattr(qi, "get_qdrant_retriever", lambda name: _FakeRetriever(name))
    a = qi.get_qdrant_indexer("cache_col")
    b = qi.get_qdrant_indexer("cache_col")
    assert a is b


# =============================================================================
# 2. src/config.py
# =============================================================================


def test_config_env_parsers_and_warnings(monkeypatch, caplog):
    from src import config as cfg

    # _env_int
    monkeypatch.delenv("T_INT", raising=False)
    assert cfg._env_int("T_INT", 17) == 17
    monkeypatch.setenv("T_INT", "  ")
    assert cfg._env_int("T_INT", 17) == 17
    monkeypatch.setenv("T_INT", " 42 ")
    assert cfg._env_int("T_INT", 17) == 42
    monkeypatch.setenv("T_INT", "abc")
    with caplog.at_level(logging.WARNING, logger="src.config"):
        assert cfg._env_int("T_INT", 17) == 17
    assert "T_INT" in caplog.text

    caplog.clear()
    # _env_float
    monkeypatch.delenv("T_FLT", raising=False)
    assert cfg._env_float("T_FLT", 0.5) == 0.5
    monkeypatch.setenv("T_FLT", " 0.75 ")
    assert cfg._env_float("T_FLT", 0.5) == 0.75
    monkeypatch.setenv("T_FLT", "not-a-float")
    with caplog.at_level(logging.WARNING, logger="src.config"):
        assert cfg._env_float("T_FLT", 0.5) == 0.5
    assert "T_FLT" in caplog.text

    # _env_bool
    monkeypatch.delenv("T_BOOL", raising=False)
    assert cfg._env_bool("T_BOOL", True) is True
    for raw, expected in [
        ("true", True),
        ("1", True),
        ("YES", True),
        (" on ", True),
        ("false", False),
        ("0", False),
        ("no", False),
        ("", True),
    ]:
        monkeypatch.setenv("T_BOOL", raw)
        assert cfg._env_bool("T_BOOL", True) is expected


def test_config_temperature_retrieval_mode_and_gpu(monkeypatch):
    from src import config as cfg

    # get_temperature 边界
    assert cfg.get_temperature("fact_check") == 0.0
    assert cfg.get_temperature("doc_grading") == 0.0
    assert cfg.get_temperature("query_rewrite") == 0.5
    assert cfg.get_temperature("creative") == 0.7
    assert cfg.get_temperature("unknown_task") == 0.3

    # get_retrieval_mode 字符串、枚举、大小写与非法值回落
    class _Mode(Enum):
        REACT = "agentic_react"

    monkeypatch.setattr(cfg, "RETRIEVAL_MODE", " HYBRID ")
    assert cfg.get_retrieval_mode() == "hybrid"
    monkeypatch.setattr(cfg, "RETRIEVAL_MODE", _Mode.REACT)
    assert cfg.get_retrieval_mode() == "agentic_react"
    monkeypatch.setattr(cfg, "RETRIEVAL_MODE", "bogus")
    assert cfg.get_retrieval_mode() == "enhanced"
    monkeypatch.setattr(cfg, "RETRIEVAL_MODE", None)
    assert cfg.get_retrieval_mode() == "enhanced"

    # gpu_policy & assert_gpu_ready（纯 mock torch，隔离本机 .env 的 http 后端）
    monkeypatch.setenv("EMBEDDING_BACKEND", "local")
    fake_torch_cpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(
            is_available=lambda: False, get_device_name=lambda i: "none"
        )
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_cpu)
    monkeypatch.setenv("DEEP_RAG_GPU_POLICY", "require")
    monkeypatch.delenv("DEEP_RAG_ALLOW_CPU", raising=False)
    assert cfg.gpu_policy() == "require"
    with pytest.raises(RuntimeError, match="GPU 自检失败"):
        cfg.assert_gpu_ready("test")

    monkeypatch.setenv("DEEP_RAG_ALLOW_CPU", "1")
    assert cfg.assert_gpu_ready("test") == "cpu"

    monkeypatch.setenv("DEEP_RAG_GPU_POLICY", "prefer")
    monkeypatch.delenv("DEEP_RAG_ALLOW_CPU", raising=False)
    assert cfg.assert_gpu_ready("test") == "cpu"


def test_config_resolve_backend_and_pool_chain(monkeypatch):
    import src.llm.key_pool as kp
    from src import config as cfg

    # 非 auto 原样返回
    assert cfg._resolve_backend("zhipu") == "zhipu"

    # 清空全部 key 以便逐个测优先级
    for attr in (
        "ANTHROPIC_API_KEY",
        "ZHIPU_API_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        "LLM_MODEL",
    ):
        monkeypatch.setattr(cfg, attr, "")
    monkeypatch.setattr(kp, "get_env_key_pool", lambda provider=None: [])

    # urllib 探测失败 -> none
    import urllib.request

    monkeypatch.setattr(
        urllib.request,
        "urlopen",
        lambda req, timeout=1: (_ for _ in ()).throw(OSError("no ollama")),
    )
    assert cfg._resolve_backend("auto") == "none"

    # urllib 返回 200 -> ollama
    @contextmanager
    def _ok_resp(req, timeout=1):
        yield SimpleNamespace(status=200)

    monkeypatch.setattr(urllib.request, "urlopen", _ok_resp)
    assert cfg._resolve_backend("auto") == "ollama"

    # lmstudio 模型名前缀
    monkeypatch.setattr(cfg, "LLM_MODEL", "google/gemma-3-4b")
    assert cfg._resolve_backend("auto") == "lmstudio"

    # openai
    monkeypatch.setattr(cfg, "OPENAI_API_KEY", "sk-openai")
    assert cfg._resolve_backend("auto") == "openai"

    # key pool: 未知 provider -> "pool"；已知 provider -> 返回对应名
    pool_entry_custom = kp.KeyPoolEntry(
        "custom_gw", "http://x", "key123456", "m1", "s1"
    )
    pool_entry_amd = kp.KeyPoolEntry("amd", "http://amd", "keyabcdef", "qwen4", "s2")
    monkeypatch.setattr(
        kp, "get_env_key_pool", lambda provider=None: [pool_entry_custom]
    )
    assert cfg._resolve_backend("auto") == "pool"
    monkeypatch.setattr(kp, "get_env_key_pool", lambda provider=None: [pool_entry_amd])
    assert cfg._resolve_backend("auto") == "amd"

    # openrouter > zhipu > anthropic 优先级
    monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "sk-or-1")
    assert cfg._resolve_backend("auto") == "openrouter"
    monkeypatch.setattr(cfg, "ZHIPU_API_KEY", "zp-1")
    assert cfg._resolve_backend("auto") == "zhipu"
    monkeypatch.setattr(cfg, "ANTHROPIC_API_KEY", "ant-1")
    assert cfg._resolve_backend("auto") == "anthropic"

    # _build_pool_chain: 排序 + 跳过冷却槽位 + primary_model 覆盖
    entries = [
        kp.KeyPoolEntry("openrouter", "http://or", "k1", "or-m", "slot_or"),
        kp.KeyPoolEntry("amd", "http://amd", "k2", "amd-m", "slot_amd_cool"),
        kp.KeyPoolEntry("amd", "http://amd", "k3", "amd-m", "slot_amd_ok"),
    ]
    monkeypatch.setattr(kp, "get_env_key_pool", lambda provider=None: entries)
    monkeypatch.setattr(kp, "is_slot_available", lambda sid: sid != "slot_amd_cool")
    captured = []
    monkeypatch.setattr(
        cfg,
        "_build_openai_compatible",
        lambda backend, temp, model, api_key=None, base_url=None: captured.append(
            (backend, temp, model, api_key, base_url)
        )
        or f"llm:{backend}:{model}",
    )
    chain = cfg._build_pool_chain(
        0.2, primary_provider="amd", primary_model="override-m"
    )
    assert [label for label, _ in chain] == [
        "slot_amd_ok|override-m",
        "slot_or|or-m",
    ]
    assert chain[0][1]() == "llm:amd:override-m"
    assert captured[0] == ("amd", 0.2, "override-m", "k3", "http://amd")


def test_config_builders_runtime_and_fallback(monkeypatch, tmp_path):
    import src.llm.key_pool as kp
    import src.llm.rate_limiter as rl
    from src import config as cfg

    # 替换 ChatOpenAI 和 get_cached_llm
    created_kwargs: list[dict] = []

    class _FakeChatOpenAI:
        def __init__(self, **kwargs):
            created_kwargs.append(kwargs)
            self.kwargs = kwargs

    fake_lc_openai = types.SimpleNamespace(ChatOpenAI=_FakeChatOpenAI)
    monkeypatch.setitem(sys.modules, "langchain_openai", fake_lc_openai)
    monkeypatch.setattr(rl, "get_cached_llm", lambda b, m, t, factory: factory())

    # OpenRouter 非强制思考 vs 强制思考 & 裸模型名回落
    monkeypatch.setattr(cfg, "LLM_MODEL", "bare-model")
    monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "or-key")
    llm_or = cfg._build_openrouter(0.1)
    assert llm_or.kwargs["model"] == "nvidia/nemotron-3.5-lightning:free"
    assert llm_or.kwargs["extra_body"] == {"reasoning": {"enabled": False}}

    llm_or_think = cfg._build_openai_compatible(
        "openrouter", 0.1, "vendor/glm-5.3", "k", "http://x"
    )
    assert llm_or_think.kwargs["extra_body"] == {"reasoning": {"effort": "low"}}

    # Zhipu glm-4.5+ 关闭思考且默认显式禁用内部 retries，把切模权收口给 RuntimeFailoverLLM
    llm_zp = cfg._build_openai_compatible(
        "zhipu", 0.2, "glm-4.5-flash", "k", "http://z"
    )
    assert llm_zp.kwargs["extra_body"] == {"thinking": {"type": "disabled"}}
    assert llm_zp.kwargs["max_retries"] == 0

    # AMD / ModelScope reasoning_effort=none
    monkeypatch.setattr(kp, "get_env_key_pool", lambda provider=None: [])
    monkeypatch.setattr(cfg, "LLM_MODEL", "")
    llm_amd = cfg._build_amd(0.2)
    assert llm_amd.kwargs["extra_body"] == {"reasoning_effort": "none"}
    llm_ms = cfg._build_modelscope(0.2)
    assert llm_ms.kwargs["extra_body"] == {"reasoning_effort": "none"}

    # _build_lmstudio / _build_siliconcloud / _build_groq / _build_cerebras / _build_openai
    assert cfg._build_lmstudio(0.2).kwargs["api_key"] == "lm-studio"
    assert cfg._build_siliconcloud(0.2).kwargs["model"] == "THUDM/GLM-Z1-9B-0414"
    assert cfg._build_groq(0.2).kwargs["model"] == "llama-3.1-8b-instant"
    assert cfg._build_cerebras(0.2).kwargs["model"] == "gpt-oss-120b"
    assert cfg._build_openai(0.2).kwargs["model"] == "gpt-4o-mini"

    # _build_anthropic & _build_ollama（含 TypeError 退回无 reasoning）
    monkeypatch.setitem(
        sys.modules,
        "langchain_anthropic",
        types.SimpleNamespace(ChatAnthropic=lambda **kw: kw),
    )
    assert cfg._build_anthropic(0.3)["temperature"] == 0.3

    def _old_ollama(**kw):
        if "reasoning" in kw:
            raise TypeError("unexpected reasoning")
        return kw

    monkeypatch.setitem(
        sys.modules,
        "langchain_ollama",
        types.SimpleNamespace(ChatOllama=_old_ollama),
    )
    assert cfg._build_ollama(0.1)["model"] == "qwen2.5:1.5b"

    # _build_pool_only 空池返回 None
    assert cfg._build_pool_only(0.2) is None

    # set_runtime_llm / get_runtime_llm_info / llm_fallback_chain
    ok, err = cfg.set_runtime_llm("no_such_backend")
    assert ok is False and "未知后端" in err
    ok, err = cfg.set_runtime_llm("zhipu", "glm-4.5-flash")
    assert ok is True and err == ""
    assert cfg.get_runtime_llm_info() == {"backend": "zhipu", "model": "glm-4.5-flash"}
    chain_zp = cfg.llm_fallback_chain()
    assert chain_zp[0] == "glm-4.5-flash" and "glm-4-flash" in chain_zp

    ok, _ = cfg.set_runtime_llm("openai", "")
    assert ok is True and cfg.LLM_MODEL == ""
    assert cfg.llm_fallback_chain() == ["openai"]

    # get_llm 未知后端抛 ValueError；zhipu 包 RuntimeFailoverLLM
    monkeypatch.setattr(cfg, "LLM_BACKEND", "invalid_backend")
    with pytest.raises(ValueError, match="Unknown LLM_BACKEND"):
        cfg.get_llm()

    monkeypatch.setattr(cfg, "LLM_BACKEND", "zhipu")
    monkeypatch.setattr(cfg, "ZHIPU_API_KEY", "zp-test")
    zp_llm = cfg.get_llm(0.2)
    assert type(zp_llm).__name__ == "RuntimeFailoverLLM"

    # get_llm_with_fallback: 主后端失败 -> 降级 zhipu；全部失败 -> ollama / None
    monkeypatch.setattr(
        cfg, "get_llm", lambda t=None: (_ for _ in ()).throw(RuntimeError("down"))
    )
    monkeypatch.setattr(cfg, "LLM_BACKEND", "none")
    monkeypatch.setattr(cfg, "ZHIPU_API_KEY", "zp-fallback")
    monkeypatch.setattr(cfg, "OPENROUTER_API_KEY", "")
    fb = cfg.get_llm_with_fallback(0.1)
    assert fb.kwargs["model"] == "glm-4-flash"

    # get_embedding_dim: 未知模型触发 ValueError
    fake_st = types.SimpleNamespace(
        SentenceTransformer=lambda name: (_ for _ in ()).throw(RuntimeError("no model"))
    )
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)
    with pytest.raises(ValueError, match="未知 embedding 模型"):
        cfg.get_embedding_dim("unknown/model-xyz")

    # get_chroma_client mock
    monkeypatch.setattr(cfg, "_chroma_client", None)
    monkeypatch.setitem(
        sys.modules,
        "chromadb",
        types.SimpleNamespace(HttpClient=lambda host, port: ("chroma", host, port)),
    )
    assert cfg.get_chroma_client()[0] == "chroma"


# =============================================================================
# 3. src/pipeline/run.py
# =============================================================================


class _FakeGraphApp:
    def __init__(self, state_values=None, stream_error=None):
        self._state_values = dict(state_values or {})
        self._stream_error = stream_error

    def stream(self, initial_state, config=None):
        if self._stream_error is not None:
            raise self._stream_error
        yield {"node": "done"}

    def get_state(self, config=None):
        return SimpleNamespace(values=self._state_values)


def test_run_query_empty_realtime_chitchat_and_error_fallback(monkeypatch):
    import src.agents.generator as gen_mod
    import src.pipeline.run as run_mod

    monkeypatch.setattr(
        run_mod, "_auto_route_collection", lambda q, c: (c, ["[router] kept"])
    )
    monkeypatch.setattr(run_mod, "_maybe_record_error", lambda q, s: None)

    # 1) 空问题直接拒答（no_knowledge=True, hallucination_score=0.0）
    res_empty = run_mod.query("", collection_name="test_kb")
    assert res_empty["no_knowledge"] is True
    assert res_empty["hallucination_score"] == 0.0
    assert "未找到可靠依据" in res_empty["answer"]

    # 2) 时效问题走 _query_realtime_web 分支
    monkeypatch.setattr(
        run_mod,
        "_query_realtime_web",
        lambda q, c, notes, why: {
            "question": q,
            "collection_name": c,
            "answer": "实时新闻 mock",
            "citations": [],
            "retrieved_docs": [],
            "graded_docs": [],
            "relevant_count": 0,
            "history": notes + [why],
            "current_step": "done",
            "hallucination_score": 0.0,
            "fact_check_passed": True,
            "unsupported_claims": [],
            "conflicts": [],
            "web_results": [],
            "retry_count": 0,
            "need_human_review": False,
            "errors": [],
        },
    )
    res_rt = run_mod.query("今日新闻有什么")
    assert res_rt["answer"] == "实时新闻 mock"

    # 3) 闲聊跳过 RAG 直接生成
    monkeypatch.setattr(gen_mod, "generate_direct_answer", lambda q: "你好，我是助手")
    res_chat = run_mod.query("你好")
    assert res_chat["answer"] == "你好，我是助手"
    assert res_chat["hallucination_score"] == 1.0

    # 4) 主 Pipeline 流抛异常不崩，降级到拒答兜底且保留 errors
    monkeypatch.setattr(
        run_mod,
        "create_app",
        lambda: _FakeGraphApp(stream_error=RuntimeError("qdrant down")),
    )
    monkeypatch.setattr(run_mod, "_guard_domain_mismatch", lambda q, out: out)
    res_err = run_mod.query("什么是 RAG 混合检索架构？", mode="enhanced")
    assert res_err["errors"] == ["qdrant down"]
    assert res_err["no_knowledge"] is True
    assert res_err["answer"].strip() != ""

    # 5) agentic_react 分支带 dialog_turns（构建失败吞掉不崩）
    monkeypatch.setattr(
        run_mod,
        "create_agentic_app",
        lambda: _FakeGraphApp(
            state_values={
                "question": "什么是 RAG 混合检索？",
                "answer": "来自 ReAct 的答案",
                "relevant_count": 1,
                "history": ["[ReAct] ok"],
            }
        ),
    )
    res_react = run_mod.query(
        "什么是 RAG 混合检索？",
        mode="agentic_react",
        dialog_turns=[{"q": "q1", "a": "a1"}],
    )
    assert res_react["answer"] == "来自 ReAct 的答案"
    assert "[router] kept" in res_react["history"]


def test_run_stream_query_branches_and_no_docs_fallback(monkeypatch):
    import src.agents.citation_extractor as cite_mod
    import src.agents.conflict_resolver as conf_mod
    import src.agents.doc_grader as grader_mod
    import src.agents.fact_checker as fc_mod
    import src.agents.generator as gen_mod
    import src.agents.query_analyzer as qa_mod
    import src.pipeline.run as run_mod
    import src.pipeline_routing as pr_mod
    import src.retrieval.web_fallback as wf_mod

    monkeypatch.setattr(run_mod, "_maybe_record_error", lambda q, s: None)

    # 1) 空问题 / 不可答
    events_empty = list(run_mod.stream_query(""))
    assert events_empty[-1]["type"] == "metadata"
    assert events_empty[-1]["state"]["no_knowledge"] is True

    # 2) 时效路由
    monkeypatch.setattr(
        run_mod,
        "_query_realtime_web",
        lambda q, c, notes, why: {"answer": "今日头条mock", "question": q},
    )
    events_rt = list(run_mod.stream_query("今日新闻"))
    assert events_rt[0] == {"type": "token", "content": "今日头条mock"}
    assert events_rt[-1]["type"] == "metadata"

    # 3) 闲聊直答流
    monkeypatch.setattr(
        gen_mod, "generate_direct_answer_stream", lambda q: iter(["你", "好"])
    )
    events_chat = list(run_mod.stream_query("你好"))
    assert "".join(e["content"] for e in events_chat if e["type"] == "token") == "你好"
    assert events_chat[-1]["type"] == "metadata"

    # 4) enhanced 模式无文档 + Web 空兜底 + 生成空串触发离线兜底 + run_checks=False
    monkeypatch.setattr(
        qa_mod,
        "analyze_query_offline",
        lambda q: {
            "rewritten_query": q,
            "question_type": "factual",
            "search_queries": [q],
        },
    )
    fake_enh = SimpleNamespace(
        retrieve=lambda q, top_k=8, mode="enhanced": {"results": []}
    )
    monkeypatch.setattr(run_mod, "get_enhanced_retriever", lambda col: fake_enh)
    monkeypatch.setattr(grader_mod, "grade_documents_offline", lambda q, docs: [])
    monkeypatch.setattr(grader_mod, "check_confidence", lambda g: False)
    monkeypatch.setattr(wf_mod, "web_search_fallback", lambda q: [])
    monkeypatch.setattr(pr_mod, "filter_real_web_results", lambda rs: [])
    monkeypatch.setattr(
        gen_mod, "generate_answer_stream", lambda *a, **kw: iter(["   "])
    )
    monkeypatch.setattr(
        gen_mod,
        "generate_answer_offline",
        lambda q, docs: {"answer": "离线兜底答案"},
    )
    monkeypatch.setattr(
        fc_mod,
        "check_facts_offline",
        lambda a, d: {
            "passed": True,
            "hallucination_score": 0.0,
            "unsupported_claims": [],
        },
    )
    monkeypatch.setattr(conf_mod, "resolve_conflicts_offline", lambda q, d: [])
    monkeypatch.setattr(
        cite_mod, "extract_citations", lambda a, d, mode="hybrid", **_kw: []
    )

    events_nodoc = list(
        run_mod.stream_query(
            "什么是向量索引分片机制？",
            mode="enhanced",
            run_checks=False,
            allow_web=True,
            prior_context="",
        )
    )
    meta = events_nodoc[-1]
    assert meta["type"] == "metadata"
    assert meta["state"]["answer"] == "离线兜底答案"
    assert meta["state"]["no_knowledge"] is True
    assert meta["state"]["fact_check_skipped"] is True

    # 5) agentic_react 流式降级到普通 query
    monkeypatch.setattr(run_mod, "query", lambda q, c, mr, m: {"answer": "sync react"})
    events_react = list(run_mod.stream_query("什么是向量索引？", mode="agentic_react"))
    assert events_react[0]["content"] == "sync react"
    assert events_react[-1]["type"] == "metadata"

    # 6) generate_answer_stream 零 token 异常 -> 回落离线答案且 metadata 记录 errors
    monkeypatch.setattr(run_mod, "query", run_mod.query)

    def _boom_before_token(*args, **kwargs):
        raise RuntimeError("upstream stream timeout")
        yield  # pragma: no cover

    monkeypatch.setattr(gen_mod, "generate_answer_stream", _boom_before_token)
    events_err0 = list(
        run_mod.stream_query(
            "什么是向量索引分片机制？",
            mode="enhanced",
            run_checks=False,
            allow_web=False,
            prior_context="",
        )
    )
    assert events_err0[-1]["type"] == "metadata"
    assert events_err0[-1]["state"]["answer"] == "离线兜底答案"
    assert events_err0[-1]["state"]["errors"] == ["upstream stream timeout"]

    # 7) generate_answer_stream 输出部分 token 后异常 -> 保留片段、补提示并记录 errors
    def _boom_after_token(*args, **kwargs):
        yield "部分正文"
        raise RuntimeError("stream reset")

    monkeypatch.setattr(gen_mod, "generate_answer_stream", _boom_after_token)
    events_err1 = list(
        run_mod.stream_query(
            "什么是向量索引分片机制？",
            mode="enhanced",
            run_checks=False,
            allow_web=False,
            prior_context="",
        )
    )
    assert events_err1[-1]["type"] == "metadata"
    assert "部分正文" in events_err1[-1]["state"]["answer"]
    assert "中途中断" in events_err1[-1]["state"]["answer"]
    assert events_err1[-1]["state"]["errors"] == ["stream reset"]


def test_run_batch_and_precision_query(monkeypatch):
    import src.agents.conflict_resolver as conf_mod
    import src.agents.doc_grader as grader_mod
    import src.agents.dual_agent as dual_mod
    import src.agents.fact_checker as fc_mod
    import src.agents.generator as gen_mod
    import src.agents.query_analyzer as qa_mod
    import src.pipeline.run as run_mod
    import src.pipeline_routing as pr_mod
    import src.retrieval.cache as cache_mod
    import src.retrieval.web_fallback as wf_mod

    monkeypatch.setattr(run_mod, "_maybe_record_error", lambda q, s: None)

    # batch_query 保持与输入等长，单题失败写占位
    def _mock_q(q, **kw):
        if q == "bad":
            raise RuntimeError("single fail")
        return {"question": q, "answer": "ok"}

    monkeypatch.setattr(run_mod, "query", _mock_q)
    batch = run_mod.batch_query(["good", "bad"])
    assert len(batch) == 2
    assert batch[0]["answer"] == "ok"
    assert batch[1]["current_step"] == "error"

    # precision_query 闲聊跳过分支
    monkeypatch.setattr(gen_mod, "generate_direct_answer", lambda q: "direct")
    pq_chat = run_mod.precision_query("你好")
    assert pq_chat["verdict"] == "skipped" and pq_chat["answer"] == "direct"

    # precision_query 完整 mock 分支（含 Qdrant 路径 + _precision_re_search）
    fake_client = SimpleNamespace(
        scroll=lambda **kw: (
            [
                SimpleNamespace(
                    id=1,
                    payload={
                        "doc_id": "d1",
                        "content": "RAG 文档",
                        "source": "a.md",
                        "page": 1,
                    },
                )
            ],
            None,
        )
    )
    fake_indexer = SimpleNamespace(
        collection_name="test_col",
        retriever=SimpleNamespace(client=fake_client),
        get_all_collections=lambda: [],
    )
    monkeypatch.setattr(run_mod, "USE_QDRANT", True)
    monkeypatch.setattr(run_mod, "get_indexer", lambda col: fake_indexer)
    monkeypatch.setattr(cache_mod, "get_cached_documents", lambda col, fn: fn())
    monkeypatch.setattr(cache_mod, "get_cached_bm25", lambda col, fn: SimpleNamespace())
    monkeypatch.setattr(
        run_mod,
        "QdrantHybridRetriever",
        lambda indexer, **kw: SimpleNamespace(
            search=lambda q, top_k=15: [
                {"doc_id": "d1", "content": "RAG 文档", "source": "a.md", "page": 1}
            ]
        ),
    )
    monkeypatch.setattr(
        qa_mod,
        "analyze_query_offline",
        lambda q: {
            "rewritten_query": q,
            "question_type": "factual",
            "search_queries": [],
        },
    )
    monkeypatch.setattr(
        grader_mod,
        "grade_documents_offline",
        lambda q, docs: [{**d, "grade": "relevant"} for d in docs],
    )
    monkeypatch.setattr(
        dual_mod,
        "precision_generate",
        lambda *a, **kw: {
            "answer": "精准答案",
            "citations": [],
            "history": ["dual ok"],
            "answer_a": "A",
            "answer_b": "B",
            "verdict": "agree",
            "conflict_points": [],
            "recommendation": "use_a",
            "re_searched": False,
        },
    )
    monkeypatch.setattr(
        fc_mod,
        "check_facts_offline",
        lambda a, d: {
            "passed": True,
            "hallucination_score": 0.1,
            "unsupported_claims": [],
        },
    )
    monkeypatch.setattr(conf_mod, "resolve_conflicts_offline", lambda q, d: [])
    monkeypatch.setattr(wf_mod, "web_search_fallback", lambda q: [])
    monkeypatch.setattr(pr_mod, "filter_real_web_results", lambda rs: [])

    import src.config as cfg

    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    re_docs = run_mod._precision_re_search("什么是 RAG？", ["冲突点"])
    assert len(re_docs) == 1

    pq_full = run_mod.precision_query("什么是 RAG 架构原理？")
    assert pq_full["answer"] == "精准答案"
    assert pq_full["current_step"] == "precision_completed"
    assert pq_full["relevant_count"] == 1


# =============================================================================
# 4. src/rag/react.py
# =============================================================================


def test_react_summarize_parse_and_route():
    from src.rag import react

    # _summarize_docs
    assert react._summarize_docs([]) == "（暂无文档）"
    docs = [{"content": "内容" * 80, "source": f"s{i}.md"} for i in range(6)] + [
        SimpleNamespace(content="对象文档", source="obj.md")
    ]
    summary = react._summarize_docs(docs, max_chars=200)
    assert len(summary) <= 200
    assert "[1] (s0.md)" in summary and "[6]" not in summary

    # _parse_json_response: 裸 JSON / Markdown 围栏 JSON / 坏 JSON 回退
    assert (
        react._parse_json_response('{"action": "kb_stats", "reason": "ok"}')["action"]
        == "kb_stats"
    )
    fenced = '思考中...\n```json\n{"action": "web_search", "reason": "need", "query": "q"}\n```'
    parsed = react._parse_json_response(fenced)
    assert parsed["action"] == "web_search" and parsed["query"] == "q"
    nested = '前导说明 {"action": "vector_search", "params": {"top_k": 5, "filter": {"lang": "zh"}}, "reason": "nested"} 尾注'
    parsed_nested = react._parse_json_response(nested)
    assert parsed_nested["action"] == "vector_search"
    assert parsed_nested["params"]["filter"]["lang"] == "zh"
    # 前面存在非法 '{' 时仍应继续定位后续合法 dict
    prefixed_bad = '说明 {非JSON} 后面才是 {"action": "kb_stats", "reason": "ok"}'
    assert react._parse_json_response(prefixed_bad)["action"] == "kb_stats"
    # 非 dict JSON（如数组）不应被当作决策对象
    assert react._parse_json_response("[1, 2, 3]")["reason"] == "parse_error"
    assert react._parse_json_response("{bad json}")["reason"] == "parse_error"
    assert react._parse_json_response("完全没有 JSON")["action"] == "generate"

    # route_react_agent: 轮次上限强制跳 generate + 各有效动作 + 非法动作兜底
    assert (
        react.route_react_agent(
            {"next_action": "vector_search", "retrieval_round": 3, "max_retries": 3}
        )
        == "generate"
    )
    for tool in (
        "vector_search",
        "exact_match",
        "graph_search",
        "web_search",
        "kb_stats",
        "generate",
    ):
        assert (
            react.route_react_agent(
                {"next_action": tool, "retrieval_round": 1, "max_retries": 3}
            )
            == tool
        )
    assert (
        react.route_react_agent(
            {"next_action": "unknown_tool", "retrieval_round": 0, "max_retries": 3}
        )
        == "generate"
    )


def test_react_node_agent_decision_paths(monkeypatch):
    from src import config as cfg
    from src.rag import react

    # 1) 0 文档且未搜向量 -> 强制 vector_search
    r1 = react.node_agent_decision(
        {"question": "Q", "retrieved_docs": [], "used_tools": [], "retrieval_round": 0}
    )
    assert r1["next_action"] == "vector_search" and r1["retrieval_round"] == 1

    # 2) 向量检索 0 结果且未联网 -> 强制 web_search
    r2 = react.node_agent_decision(
        {
            "question": "Q",
            "retrieved_docs": [],
            "used_tools": ["vector_search"],
            "retrieval_round": 1,
        }
    )
    assert r2["next_action"] == "web_search" and r2["retrieval_round"] == 2

    # 3) llm is None: 有文档 -> generate；无文档（已 web）-> web_search
    monkeypatch.setattr(cfg, "get_llm_with_fallback", lambda: None)
    r3 = react.node_agent_decision(
        {
            "question": "Q",
            "retrieved_docs": [{"content": "c"}],
            "used_tools": ["vector_search"],
            "retrieval_round": 1,
        }
    )
    assert r3["next_action"] == "generate" and r3["agent_reason"] == "no_llm_has_docs"

    # 4) llm 返回 JSON 含 query -> 更新 rewritten_query
    monkeypatch.setattr(
        cfg,
        "get_llm_with_fallback",
        lambda: SimpleNamespace(
            invoke=lambda msgs: SimpleNamespace(
                content='{"action": "exact_match", "reason": "find id", "query": "DOC-1"}'
            )
        ),
    )
    r4 = react.node_agent_decision(
        {
            "question": "Q",
            "retrieved_docs": [{"content": "c"}],
            "used_tools": ["vector_search"],
            "retrieval_round": 1,
            "max_retries": 3,
        }
    )
    assert r4["next_action"] == "exact_match" and r4["rewritten_query"] == "DOC-1"

    # 5) llm 抛异常：有文档 -> generate；无文档且已试过 vector+web -> generate
    monkeypatch.setattr(
        cfg,
        "get_llm_with_fallback",
        lambda: SimpleNamespace(
            invoke=lambda msgs: (_ for _ in ()).throw(RuntimeError("llm down"))
        ),
    )
    r5 = react.node_agent_decision(
        {
            "question": "Q",
            "retrieved_docs": [{"content": "c"}],
            "used_tools": ["vector_search"],
            "retrieval_round": 1,
        }
    )
    assert r5["next_action"] == "generate"
    r6 = react.node_agent_decision(
        {
            "question": "Q",
            "retrieved_docs": [],
            "used_tools": ["vector_search", "web_search"],
            "retrieval_round": 2,
        }
    )
    assert (
        r6["next_action"] == "generate" and r6["agent_reason"] == "llm_fail_after_web"
    )


def test_react_tool_nodes_generate_and_graph(monkeypatch):
    import src.graph as graph_mod
    import src.retrieval.agentic_tools as tools_mod
    import src.retrieval.cache as cache_mod
    from src import config as cfg
    from src.rag import react

    # vector_search Qdrant 正常路径
    fake_client = SimpleNamespace(
        scroll=lambda **kw: (
            [
                SimpleNamespace(
                    id=1,
                    payload={
                        "doc_id": "d1",
                        "content": "text",
                        "source": "s",
                        "page": 1,
                    },
                )
            ],
            None,
        )
    )
    fake_indexer = SimpleNamespace(
        collection_name="c",
        retriever=SimpleNamespace(client=fake_client),
        get_all_collections=lambda: [],
    )
    monkeypatch.setattr(react, "USE_QDRANT", True)
    monkeypatch.setattr(react, "get_indexer", lambda col: fake_indexer)
    monkeypatch.setattr(cache_mod, "get_cached_documents", lambda col, fn: fn())
    monkeypatch.setattr(cache_mod, "get_cached_bm25", lambda col, fn: SimpleNamespace())
    monkeypatch.setattr(
        react,
        "QdrantHybridRetriever",
        lambda idx: SimpleNamespace(
            search=lambda q, top_k=10: [{"doc_id": "d1", "content": "vec"}],
            retrieve=lambda q, top_k=5: [{"doc_id": "fb", "content": "fallback"}],
        ),
    )
    monkeypatch.setattr(cfg, "ENABLE_RERANKER", False)
    base_state = {
        "question": "Q",
        "collection_name": "c",
        "retrieved_docs": [],
        "used_tools": [],
        "history": [],
    }
    out_vec = react.node_react_vector_search(base_state)
    assert (
        out_vec["used_tools"] == ["vector_search"]
        and len(out_vec["retrieved_docs"]) == 1
    )

    # vector_search 异常回落到基础 retrieve
    monkeypatch.setattr(
        cache_mod,
        "get_cached_documents",
        lambda col, fn: (_ for _ in ()).throw(RuntimeError("cache err")),
    )
    out_vec_fb = react.node_react_vector_search(base_state)
    assert out_vec_fb["retrieved_docs"][0]["doc_id"] == "fb"

    # exact_match / graph_search / web_search / kb_stats
    monkeypatch.setattr(
        tools_mod,
        "ExactMatchTool",
        lambda: SimpleNamespace(search=lambda q: [{"content": f"exact:{q}"}]),
    )
    monkeypatch.setattr(
        tools_mod,
        "GraphSearchTool",
        lambda: SimpleNamespace(search=lambda q: [{"content": f"graph:{q}"}]),
    )
    monkeypatch.setattr(
        react,
        "web_search_fallback",
        lambda q, max_results=3: [{"content": f"web:{q}", "source": "web"}],
    )
    monkeypatch.setattr(
        tools_mod,
        "KBStatsTool",
        lambda: SimpleNamespace(
            search=lambda q: [
                {"page_content": "stats1", "metadata": {"source": "sys"}},
                SimpleNamespace(page_content="stats2", metadata={"source": "sys2"}),
            ]
        ),
    )
    assert react.node_react_exact_match(base_state)["used_tools"] == ["exact_match"]
    assert react.node_react_graph_search(base_state)["used_tools"] == ["graph_search"]
    assert react.node_react_web_search(base_state)["used_tools"] == ["web_search"]
    out_stats = react.node_react_kb_stats(base_state)
    assert (
        out_stats["used_tools"] == ["kb_stats"]
        and len(out_stats["retrieved_docs"]) == 2
    )

    # node_react_generate: 0 docs 自动 web 兜底 + 最终仍空标记 hallucination_score=1.0
    monkeypatch.setattr(
        graph_mod,
        "generate_answer",
        lambda q, docs, prior_context="": {
            "answer": "生成的答案",
            "citations": [],
            "hallucination_score": 0.2,
        },
    )
    out_gen = react.node_react_generate({**base_state, "prior_context": "前轮事实"})
    assert out_gen["current_step"] == "react_generated"
    assert out_gen["relevant_count"] == 2  # prior + web result

    monkeypatch.setattr(react, "web_search_fallback", lambda q: [])
    out_gen_empty = react.node_react_generate(base_state)
    assert out_gen_empty["relevant_count"] == 0
    assert out_gen_empty["hallucination_score"] == 1.0

    # build_agentic_graph / create_agentic_app 编译成功
    app = react.create_agentic_app()
    assert app is not None


# =============================================================================
# 5. src/observability/tracer.py
# =============================================================================


@pytest.fixture
def _reset_langfuse_cache():
    import importlib

    tr = importlib.import_module("src.observability.tracer")

    prev_mod = tr._LANGFUSE_MODULES
    prev_resolved = tr._load_langfuse._resolved
    prev_enabled = tr.tracer.enabled
    prev_backend = tr.tracer.backend
    prev_client = tr.tracer._langfuse_client
    yield tr
    tr._LANGFUSE_MODULES = prev_mod
    tr._load_langfuse._resolved = prev_resolved
    tr.tracer.enabled = prev_enabled
    tr.tracer.backend = prev_backend
    tr.tracer._langfuse_client = prev_client


def test_tracer_langfuse_degrade_and_mock_init(_reset_langfuse_cache, monkeypatch):
    tr = _reset_langfuse_cache

    # 1) 无 langfuse 密钥 -> 降级为 console
    tr._LANGFUSE_MODULES = None
    tr._load_langfuse._resolved = False
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)
    assert tr._load_langfuse() is None
    t_degraded = tr.Tracer(backend="langfuse")
    assert t_degraded.backend == "console"
    assert t_degraded._langfuse_client is None

    # 2) 有密钥但未安装 langfuse -> ImportError 降级
    tr._LANGFUSE_MODULES = None
    tr._load_langfuse._resolved = False
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-test")
    real_import = builtins.__import__

    def _block_langfuse(name, *args, **kwargs):
        if name == "langfuse" or name.startswith("langfuse."):
            raise ImportError("no langfuse")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _block_langfuse)
    assert tr._load_langfuse() is None

    # 3) 注入假 langfuse 模块验证 observe 与 span.update 分支
    monkeypatch.setattr(builtins, "__import__", real_import)
    updated_meta: list[dict] = []

    class _FakeSpan:
        def update(self, metadata):
            updated_meta.append(metadata)

    @contextmanager
    def _fake_observe_cm(name=""):
        yield _FakeSpan()

    fake_lf_client = MagicMock()
    fake_langfuse_mod = types.SimpleNamespace(
        Langfuse=lambda public_key, secret_key, host: fake_lf_client
    )
    fake_decorators_mod = types.SimpleNamespace(
        observe=lambda name="": (lambda fn: fn),
        langfuse_context=types.SimpleNamespace(observe=_fake_observe_cm),
    )
    monkeypatch.setitem(sys.modules, "langfuse", fake_langfuse_mod)
    monkeypatch.setitem(sys.modules, "langfuse.decorators", fake_decorators_mod)
    tr._LANGFUSE_MODULES = None
    tr._load_langfuse._resolved = False

    t_lf = tr.Tracer(backend="langfuse")
    assert t_lf.backend == "langfuse" and t_lf._langfuse_client is fake_lf_client

    @t_lf.trace_node("lf_node")
    def _fn(x):
        return x + 1

    assert _fn(4) == 5
    with t_lf.span("lf_span", metadata={"k": "v"}) as sp:
        assert sp is not None
    assert updated_meta == [{"k": "v"}]


def test_tracer_json_logs_trace_node_and_llm_call(_reset_langfuse_cache, caplog):
    tr = _reset_langfuse_cache
    tr.tracer.backend = "console"
    tr.tracer.enabled = True

    # @trace_node 正常返回
    @tr.trace_node("custom_step")
    def _ok(x):
        return x * 2

    with caplog.at_level(logging.INFO, logger="src.observability.tracer"):
        assert _ok(3) == 6
    events = [json.loads(r.message) for r in caplog.records]
    assert any(
        e["event"] == "trace" and e["node"] == "custom_step" and e["status"] == "OK"
        for e in events
    )

    # @trace_node 异常透传并输出 trace_error JSON
    caplog.clear()

    @tr.trace_node()
    def _boom():
        raise ValueError("node crashed")

    with caplog.at_level(logging.INFO, logger="src.observability.tracer"):
        with pytest.raises(ValueError, match="node crashed"):
            _boom()
    err_events = [json.loads(r.message) for r in caplog.records]
    assert any(
        e["event"] == "trace" and e["node"] == "_boom" and e["status"] == "ERROR"
        for e in err_events
    )
    assert any(
        e["event"] == "trace_error" and e["error_type"] == "ValueError"
        for e in err_events
    )

    # enabled=False 跳过日志
    caplog.clear()
    tr.tracer.enabled = False
    assert _ok(5) == 10
    assert caplog.records == []
    tr.tracer.enabled = True

    # @trace_llm_call 正常返回（含 token_usage）与异常透传
    caplog.clear()

    @tr.trace_llm_call(model="mock-model")
    def _call_ok():
        return SimpleNamespace(
            response_metadata={
                "token_usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                }
            }
        )

    with caplog.at_level(logging.INFO, logger="src.observability.tracer"):
        resp = _call_ok()
    assert resp.response_metadata["token_usage"]["total_tokens"] == 15
    llm_events = [json.loads(r.message) for r in caplog.records]
    assert any(
        e["event"] == "llm_call"
        and e["model"] == "mock-model"
        and e["tokens"]["total_tokens"] == 15
        for e in llm_events
    )

    caplog.clear()

    @tr.trace_llm_call(model="mock-model")
    def _call_err():
        raise RuntimeError("api 500")

    with caplog.at_level(logging.INFO, logger="src.observability.tracer"):
        with pytest.raises(RuntimeError, match="api 500"):
            _call_err()
    err_llm_events = [json.loads(r.message) for r in caplog.records]
    assert any(
        e["event"] == "llm_call_error" and e["error_type"] == "RuntimeError"
        for e in err_llm_events
    )


def test_performance_monitor_and_percentile():
    from src.observability.tracer import (
        PerformanceMonitor,
        _percentile,
        performance_monitor,
    )

    # _percentile 越界钳位
    vals = [10.0, 20.0, 30.0]
    assert _percentile(vals, -0.5) == 10.0
    assert _percentile(vals, 0.5) == 20.0
    assert _percentile(vals, 1.0) == 30.0

    # 独立实例滑动窗口淘汰语义：count/sum/min/max 全量累计，window <= window_size
    pm = PerformanceMonitor(window_size=3)
    assert pm.get_stats("missing") == {}
    for v in (10.0, 20.0, 30.0, 40.0):
        pm.record("lat", v, "ms")
    stats = pm.get_stats("lat")
    assert stats["count"] == 4
    assert stats["window"] == 3
    assert stats["min"] == 10.0
    assert stats["max"] == 40.0
    assert stats["mean"] == 25.0
    assert stats["p50"] == 30.0
    assert "lat: mean=25.0ms" in pm.report()
    assert "lat" in pm.snapshot()
    pm.reset()
    assert pm.snapshot() == {}

    # 全局单例记录与重置
    performance_monitor.reset()
    performance_monitor.record("unit_probe", 12.5, "ms")
    gstats = performance_monitor.get_stats("unit_probe")
    assert gstats["count"] == 1 and gstats["unit"] == "ms"
    performance_monitor.reset()
