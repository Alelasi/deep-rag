"""
统一迁移到 LanceDB
将所有 ChromaDB 数据迁移到 LanceDB

🔴 违反项目红线，禁止运行（2026-09-20 复核）
    第 79 行 `chromadb.PersistentClient(path=str(chroma_path))` 对下面
    MIGRATIONS 里列出的**真实库路径**建直连。CLAUDE.md 规定：任何在已有库
    路径上创建 PersistentClient 的行为都会损坏 HNSW 索引（已发生 5～6 次），
    读取也不例外。

⚠️ 路径基准陷阱：下面的 chroma_path 写的是 "./deep-rag/chroma_db" 这种形式，
    只有**工作目录是项目上级**时才指向项目内的库；在别处运行会指向完全
    不同的位置——而脚本的行为是"迁移并可能清源"，配错基准的后果不可逆。

正确做法：把 Chroma 库整体复制到临时目录，对副本建 PersistentClient。
当前生产默认后端是 Qdrant，LanceDB 属于历史路径。
"""
import sys
sys.path.insert(0, '.')

import chromadb
import lancedb
import pyarrow as pa
from pathlib import Path
import shutil
from tqdm import tqdm
from sentence_transformers import SentenceTransformer

print("=" * 70)
print("🔄 统一迁移到 LanceDB")
print("=" * 70)
print()

# 配置
# 待迁移的库清单：每条给出「源 Chroma 路径/集合」与「目标 Lance 路径/表」。
# 路径均为相对路径，解析基准见文件头"路径基准陷阱"。
MIGRATIONS = [
    {
        "name": "核心数据库",
        "chroma_path": "./deep-rag/chroma_db",
        "chroma_collection": "full_docs",
        "lance_path": "./deep-rag/lancedb_core",
        "lance_table": "core_docs",
    },
    {
        "name": "外围数据库",
        "chroma_path": "./deep-rag/chroma_db_extended",
        "chroma_collection": "extended_docs",
        "lance_path": "./deep-rag/lancedb_extended",
        "lance_table": "extended_docs",
    },
]

BATCH_SIZE = 1000

# 加载 Embedding 模型
print("📦 加载 Embedding 模型...")
model = SentenceTransformer("BAAI/bge-small-zh-v1.5")
print("✅ 模型已加载")
print()

# 定义 LanceDB Schema
schema = pa.schema([
    pa.field("doc_id", pa.string()),
    pa.field("content", pa.string()),
    pa.field("source", pa.string()),
    pa.field("page", pa.int32()),
    pa.field("vector", pa.list_(pa.float32(), 512)),
])

# 迁移每个数据库
# 逐个处理 MIGRATIONS 里的条目：找不到源库就跳过（打警告，不中断整批），
# 这样部分库存在、部分库已清理的环境也能跑通。
for migration in MIGRATIONS:
    print(f"📊 迁移: {migration['name']}")
    print("-" * 70)

    # 注意：这两个 Path 都是**相对当前工作目录**解析的（见文件头"路径基准陷阱"）。
    # 同一个脚本在不同目录下运行，指向的库完全不同。
    chroma_path = Path(migration["chroma_path"])
    lance_path = Path(migration["lance_path"])

    # 检查 ChromaDB 是否存在
    if not chroma_path.exists():
        print(f"⚠️  ChromaDB 不存在: {chroma_path}")
        print()
        continue

    # 检查是否为空
    if not any(chroma_path.iterdir()):
        print(f"⚠️  ChromaDB 为空: {chroma_path}")
        print()
        continue

    try:
        # ══════════════════════════════════════════════════════════════
        # 🔴 运行守卫（2026-09-20 加）：禁止在真实 Chroma 库上建 PersistentClient
        # 该操作会损坏 HNSW 索引（项目已因此损坏 5～6 次，见 CLAUDE.md 红线），
        # **读取同样会触发**——建立客户端本身就会写索引文件。
        # ══════════════════════════════════════════════════════════════
        import os as _os
        import sys as _sys

        if _os.getenv("ALLOW_LEGACY_CHROMA_DIRECT") != "1":
            _sys.exit(
                "[已停用] 本脚本会在真实 Chroma 库上创建 PersistentClient，"
                "会损坏 HNSW 索引。\n"
                "  正确做法：先把库整体复制到临时目录，改脚本指向副本；\n"
                "  当前后端推荐 Qdrant（scripts/build_all_projects_qdrant.py）。\n"
                "  确需强制执行：设 ALLOW_LEGACY_CHROMA_DIRECT=1（自负风险）。"
            )
        # ══════════════════════════════════════════════════════════════

        # 加载 ChromaDB
        print(f"📦 加载 ChromaDB: {chroma_path}")
        chroma_client = chromadb.PersistentClient(path=str(chroma_path))

        try:
            chroma_collection = chroma_client.get_collection(migration["chroma_collection"])
            total_docs = chroma_collection.count()
            print(f"✅ ChromaDB: {total_docs:,} 个文档块")
        except Exception as e:
            print(f"⚠️  集合不存在: {migration['chroma_collection']}")
            print()
            continue

        if total_docs == 0:
            print(f"⚠️  ChromaDB 为空")
            print()
            continue

        # 创建 LanceDB
        print(f"📦 创建 LanceDB: {lance_path}")
        lance_db = lancedb.connect(str(lance_path))

        # 删除旧表（如果存在）
        try:
            lance_db.drop_table(migration["lance_table"])
            print(f"🗑️  删除旧表: {migration['lance_table']}")
        except Exception:
            pass

        # 创建新表
        lance_table = lance_db.create_table(migration["lance_table"], schema=schema)
        print(f"✅ LanceDB 表已创建")
        print()

        # 分批迁移
        print(f"🔄 开始迁移（批次大小: {BATCH_SIZE}）...")
        num_batches = (total_docs + BATCH_SIZE - 1) // BATCH_SIZE

        migrated_count = 0
        for batch_idx in tqdm(range(num_batches), desc="迁移进度"):
            offset = batch_idx * BATCH_SIZE
            limit = min(BATCH_SIZE, total_docs - offset)

            # 从 ChromaDB 读取
            result = chroma_collection.get(
                limit=limit,
                offset=offset,
                include=["documents", "metadatas"]
            )

            if not result["ids"]:
                continue

            # 准备数据
            data = []
            for i, doc_id in enumerate(result["ids"]):
                content = result["documents"][i]
                metadata = result["metadatas"][i] if result["metadatas"] else {}

                # 生成向量（如果 ChromaDB 没有存储向量）
                vector = model.encode([content])[0]

                data.append({
                    "doc_id": doc_id,
                    "content": content,
                    "source": metadata.get("source", "unknown"),
                    "page": metadata.get("page", 1),
                    "vector": vector.tolist(),
                })

            # 写入 LanceDB
            if data:
                lance_table.add(data)
                migrated_count += len(data)

        print()
        print(f"✅ 迁移完成: {migrated_count:,} 个文档块")

        # 验证
        lance_count = len(lance_table.to_pandas())
        print(f"✅ 验证: LanceDB 有 {lance_count:,} 个文档块")

        if lance_count == total_docs:
            print(f"✅ 数据完整性验证通过")
        else:
            print(f"⚠️  数据不一致: ChromaDB={total_docs}, LanceDB={lance_count}")

        print()

    except Exception as e:
        print(f"❌ 迁移失败: {e}")
        print()
        continue

print("=" * 70)
print("🎉 迁移完成")
print("=" * 70)
print()

# 统计
print("📊 迁移统计:")
print()
for migration in MIGRATIONS:
    lance_path = Path(migration["lance_path"])
    if lance_path.exists():
        try:
            lance_db = lancedb.connect(str(lance_path))
            lance_table = lance_db.open_table(migration["lance_table"])
            count = len(lance_table.to_pandas())
            size = sum(f.stat().st_size for f in lance_path.rglob("*") if f.is_file())
            size_mb = size / (1024 * 1024)
            print(f"✅ {migration['name']}: {count:,} 文档, {size_mb:.1f} MB")
        except Exception:
            print(f"⚠️  {migration['name']}: 无法读取")
    else:
        print(f"⚠️  {migration['name']}: 不存在")

print()
print("🗑️  下一步: 清理 ChromaDB 目录")
print("   运行: python cleanup_chromadb.py")
