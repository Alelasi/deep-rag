"""端到端索引/检索用例（Qdrant 版）。

原文件是 Chroma 时代的：引用 `src.retrieval.indexer.Indexer`，随向量库迁移已经不存在，
collection.count() / get_bm25() 这类接口也一起没了，所以整文件长期报 ImportError。
这里按现在的 Qdrant 栈重写，只盯两件必须保证的事：
  1. 目录能索引成向量
  2. 给定查询能检索到带来源的片段
旧文件备份在 temp/_test_e2e.legacy.bak。
"""
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

COLLECTION = "e2e_pytest_tmp"
DOCS_DIR = PROJECT_ROOT / "data" / "sample_docs"

pytestmark = pytest.mark.L3


@pytest.fixture(scope="module")
def indexer():
    from src.retrieval.qdrant_client_factory import get_qdrant_client
    from src.retrieval.qdrant_indexer import QdrantIndexer

    client = get_qdrant_client()
    # 直接删集合再重建：只清点会留下残留目录，下次建同名集合会 400 报"数据已存在"
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass

    idx = QdrantIndexer(COLLECTION)
    added = idx.index_directory(str(DOCS_DIR), batch_size=32, max_workers=2)
    yield idx, added
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass


def test_index_directory_writes_vectors(indexer):
    idx, added = indexer
    assert added > 0, "sample_docs 应当索引出至少一个块"
    assert idx.retriever.count() == added


def test_search_returns_sources(indexer):
    idx, _ = indexer
    from src.config import DEVICE, EMBEDDING_MODEL
    from src.ui.model_cache import get_embedding_model

    model = get_embedding_model(EMBEDDING_MODEL, DEVICE)
    vec = model.encode(["牛顿第二定律"], normalize_embeddings=True)[0].tolist()
    hits = idx.retriever.search(vec, top_k=5)
    assert hits, "检索应当至少返回一条"
    assert hits[0].get("source"), "命中片段必须带来源文件名"
