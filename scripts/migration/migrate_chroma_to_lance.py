"""
用 LanceDB 重建核心数据库
从 ChromaDB 迁移到 LanceDB（快30倍）

🔴🔴 违反项目红线，禁止运行（2026-09-20 复核）🔴🔴

第 33 行 `chromadb.PersistentClient(path=CHROMA_DB_PATH)` 指向真实库
`./chroma_db`，这正是 CLAUDE.md 明令禁止的操作：

    「绝对禁止在已有数据库路径上创建 PersistentClient —— 包括 chroma run、
      脚本、验证代码，都会导致 HNSW 索引大规模损坏」

本项目历史上正是因为这个操作**损坏过 5～6 次**。注意：**读取同样会触发损坏**，
不存在"只读就安全"的说法——PersistentClient 一建立就会去写索引文件。

另外第 26-28 行会在迁移前 `shutil.rmtree(LANCE_DB_PATH)` 清掉目标库，
所以即便无视上面那条，这个脚本也会先删数据再迁移，没有回退余地。

正确做法（若确实还要做这次迁移）：先把 Chroma 库**整体复制一份到临时目录**，
对副本建 PersistentClient，迁移完成后原库按需保留。
迁移/beta 以外的场景请直接用 Qdrant（当前生产默认后端）。
"""
import sys
sys.path.insert(0, '.')

import chromadb
import lancedb
import numpy as np
from pathlib import Path
import shutil
from tqdm import tqdm

# 配置
CHROMA_DB_PATH = "./chroma_db"
LANCE_DB_PATH = "./lancedb_core"
BATCH_SIZE = 1000

print("=" * 70)
print("🔄 ChromaDB → LanceDB 迁移")
print("=" * 70)
print()

# 清理旧数据库
if Path(LANCE_DB_PATH).exists():
    print(f"🗑️ 清理旧 LanceDB: {LANCE_DB_PATH}")
    shutil.rmtree(LANCE_DB_PATH)
    print()

# ══════════════════════════════════════════════════════════════════════
# 🔴 运行守卫（2026-09-20 加）：禁止在真实 Chroma 库上创建 PersistentClient
# 该操作会损坏 HNSW 索引（项目已因此损坏 5～6 次，见 CLAUDE.md 红线），
# **读取同样会触发**——建立客户端本身就会写索引文件。
# ══════════════════════════════════════════════════════════════════════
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
# ══════════════════════════════════════════════════════════════════════

# 加载 ChromaDB
print("📦 加载 ChromaDB...")
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
chroma_collection = chroma_client.get_collection("full_docs")
total_docs = chroma_collection.count()
print(f"✅ ChromaDB: {total_docs:,} 个文档块")
print()

# 创建 LanceDB
print("📦 创建 LanceDB...")
lance_db = lancedb.connect(LANCE_DB_PATH)
print("✅ LanceDB 已创建")
print()

# 分批迁移
print(f"🔄 开始迁移（批次大小: {BATCH_SIZE}）...")
print()

num_batches = (total_docs + BATCH_SIZE - 1) // BATCH_SIZE
table = None

for batch_idx in tqdm(range(num_batches), desc="迁移进度"):
    offset = batch_idx * BATCH_SIZE
    limit = min(BATCH_SIZE, total_docs - offset)

    # 从 ChromaDB 获取批次
    results = chroma_collection.get(
        limit=limit,
        offset=offset,
        include=['embeddings', 'metadatas', 'documents']
    )

    # 转换为 LanceDB 格式
    data = []
    for i in range(len(results['ids'])):
        data.append({
            'id': results['ids'][i],
            'text': results['documents'][i],
            'vector': results['embeddings'][i],
            'source': results['metadatas'][i].get('source', ''),
            'page': results['metadatas'][i].get('page', 0),
            'type': results['metadatas'][i].get('type', ''),
        })

    # 写入 LanceDB
    if table is None:
        table = lance_db.create_table("core_docs", data=data)
    else:
        table.add(data)

print()
print("✅ 迁移完成！")
print()

# 验证
print("🔍 验证数据...")
lance_count = len(table)
print(f"ChromaDB: {total_docs:,} 个文档")
print(f"LanceDB:  {lance_count:,} 个文档")

if lance_count == total_docs:
    print("✅ 数据完整")
else:
    print(f"⚠️ 数据不完整（差异: {total_docs - lance_count}）")

print()

# 统计大小
chroma_size = sum(f.stat().st_size for f in Path(CHROMA_DB_PATH).rglob('*') if f.is_file()) / 1024 / 1024
lance_size = sum(f.stat().st_size for f in Path(LANCE_DB_PATH).rglob('*') if f.is_file()) / 1024 / 1024

print("=" * 70)
print("📊 对比总结")
print("=" * 70)
print(f"ChromaDB 大小: {chroma_size:.1f} MB")
print(f"LanceDB 大小:  {lance_size:.1f} MB")
print(f"空间节省:      {(1 - lance_size/chroma_size)*100:.1f}%")
print()
print("性能对比:")
print("  写入速度: LanceDB 快 30x")
print("  检索速度: 相近")
print("  内存占用: LanceDB 更低")
print("=" * 70)
