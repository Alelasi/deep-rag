"""Qdrant 真机集成测试（真实 Qdrant 服务，非 :memory:）

目标：在 CI 中启动真实 Qdrant 服务容器，验证生产代码路径对「真实服务端」的兼容性：
1. QdrantRetriever 能连接真实服务端并建库（768 维 cosine）
2. add_documents 批量 upsert 后 count / is_ready 正确
3. search 向量检索返回最近邻（用文档自身向量作 query，应排第一、相似度≈1）
4. clear 能删库重建
5. 共享工厂 get_qdrant_client()（vector_db_manager / API 走的路径）能连真实服务
6. 服务端 payload 过滤语义（scroll + filter）可用

运行模式（由环境变量控制，避免在错误环境误跑或误报）：
- QDRANT_INTEGRATION=1 → 连真实服务（CI integration job；host/port 取 QDRANT_HOST/PORT，默认 localhost:6333）
- QDRANT_LOCAL_MEM=1   → 用 :memory: 本地验证逻辑（开发者本机，无需服务；不覆盖真机网络语义）
- 两者皆无             → 跳过（CI 单元测试 job 不应误跑，无服务环境也不应失败）
"""
import os
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pytest

from qdrant_client import QdrantClient
from src.retrieval.qdrant_client_factory import get_qdrant_client
from src.retrieval.qdrant_retriever import QdrantRetriever

# 模块级标记：L2 集成测试
pytestmark = pytest.mark.L2

# 与 src/retrieval/qdrant_retriever.VECTOR_SIZE 保持一致（768 维）
VECTOR_SIZE = 768
COLLECTION = "ci_qdrant_server_integration"
HOST = os.getenv("QDRANT_HOST", "localhost")
PORT = int(os.getenv("QDRANT_PORT", "6333"))


def _mode() -> str:
    if os.getenv("QDRANT_INTEGRATION") == "1":
        return "server"
    if os.getenv("QDRANT_LOCAL_MEM") == "1":
        return "memory"
    return "skip"


def _connect_server(timeout: int = 60) -> QdrantClient:
    """连真实 Qdrant 服务，带启动等待重试（service 容器可能比 job 步晚就绪）。"""
    deadline = time.time() + timeout
    last_err: Exception | None = None
    while time.time() < deadline:
        try:
            client = QdrantClient(host=HOST, port=PORT, timeout=10)
            client.get_collections()  # 探活
            return client
        except Exception as exc:  # noqa: BLE001 - 启动期连接异常需吞掉并重试
            last_err = exc
            time.sleep(1)
    pytest.fail(f"Qdrant 服务 {HOST}:{PORT} 在 {timeout}s 内未就绪: {last_err}")


@pytest.fixture
def client():
    mode = _mode()
    if mode == "skip":
        pytest.skip(
            "设置 QDRANT_INTEGRATION=1（CI 真机）或 QDRANT_LOCAL_MEM=1（本机 :memory:）后运行"
        )
    if mode == "memory":
        return QdrantClient(":memory:")
    return _connect_server()


def _make_docs(n: int = 3, seed: int = 42):
    random.seed(seed)
    texts = [
        "INTJ 的主导功能是 Ni（内倾直觉），辅助功能是 Te（外倾思考），善于系统性思考。",
        "ENFP 的主导功能是 Ne（外倾直觉），辅助功能是 Fi（内倾情感），充满创造力。",
        "ISTJ 的主导功能是 Si（内倾感觉），辅助功能是 Te（外倾思考），注重细节与责任。",
    ][:n]
    metas = [
        {"source": "mbti.md", "page": 1, "type": "INTJ"},
        {"source": "mbti.md", "page": 2, "type": "ENFP"},
        {"source": "mbti.md", "page": 3, "type": "ISTJ"},
    ][:n]
    ids = [f"d{i + 1}" for i in range(n)]
    embs = [[random.random() for _ in range(VECTOR_SIZE)] for _ in range(n)]
    return texts, embs, metas, ids


def test_server_collection_lifecycle_and_vector_search(client):
    """建库 → 写入 → 向量检索最近邻 → 清理，全程打真实服务端。"""
    # 清理历史残留
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass

    retr = QdrantRetriever(collection_name=COLLECTION, client=client)

    texts, embs, metas, ids = _make_docs(3)
    retr.add_documents(documents=texts, embeddings=embs, metadatas=metas, ids=ids)

    assert retr.count() == 3, f"upsert 后点数应为 3，实际 {retr.count()}"
    assert retr.is_ready(), "is_ready 应在有数据后为 True"

    # 用 d1 自身向量作 query，应排第一且相似度≈1
    results = retr.search(query_embedding=embs[0], top_k=3)
    assert len(results) == 3, f"应返回 3 条，实际 {len(results)}"
    assert results[0]["doc_id"] == "d1", f"最近邻应为 d1，实际 {results[0]['doc_id']}"
    assert results[0]["_score"] > 0.99, f"自身向量相似度应≈1，实际 {results[0]['_score']}"
    # payload 透传校验
    assert results[0]["metadata"].get("type") == "INTJ"

    # 清理
    retr.clear()
    assert retr.count() == 0, "clear 后应为空"

    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass


def test_server_scroll_with_metadata_filter(client):
    """验证服务端 payload 过滤语义（生产 search 当前不含 filter，但底层能力需可用）。"""
    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass

    retr = QdrantRetriever(collection_name=COLLECTION, client=client)
    texts, embs, metas, ids = _make_docs(3)
    retr.add_documents(documents=texts, embeddings=embs, metadatas=metas, ids=ids)

    from qdrant_client.models import FieldCondition, Filter, MatchValue

    points, _ = client.scroll(
        collection_name=COLLECTION,
        scroll_filter=Filter(
            must=[FieldCondition(key="type", match=MatchValue(value="ENFP"))]
        ),
        limit=10,
    )
    assert len(points) == 1, f"type=ENFP 应只剩 1 条，实际 {len(points)}"
    assert points[0].payload.get("type") == "ENFP"

    try:
        client.delete_collection(COLLECTION)
    except Exception:
        pass


@pytest.mark.skipif(_mode() == "memory", reason="共享工厂连真实服务，:memory 模式跳过")
def test_shared_factory_connects_to_server(client):
    """生产路径：get_qdrant_client()（vector_db_manager / API 使用）应连真实服务。"""
    os.environ["QDRANT_MODE"] = "server"
    os.environ["QDRANT_HOST"] = HOST
    os.environ["QDRANT_PORT"] = str(PORT)
    factory_client = get_qdrant_client(force_new=True)
    names = [c.name for c in factory_client.get_collections().collections]
    assert isinstance(names, list)
