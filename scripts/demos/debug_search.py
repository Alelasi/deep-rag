"""调试搜索问题 —— 早期 LanceDB 实验期的临时排查脚本。

注意两点：
    · 路径 `data/local_document_rag/lancedb` 是**相对当前工作目录**解析的，
      必须在项目根下运行才找得到；换目录运行会连到一个空库。
    · 用 all-MiniLM-L6-v2（英文模型）编码中文查询——这是当年那批实验的
      配置，不是当前生产配置（现在是 bge-base-zh-v1.5）。
      拿它复现历史结论可以，别用它判断当前检索质量。
"""
import sys
sys.path.insert(0, '.')

import lancedb
from pathlib import Path

# 直接查 LanceDB
db_path = "data/local_document_rag/lancedb"
db = lancedb.connect(db_path)

# 看有哪些表
print(f"Tables: {db.table_names()}")

if db.table_names():
    table = db.open_table(db.table_names()[0])
    print(f"Row count: {table.count_rows()}")

    # 直接搜索
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer("all-MiniLM-L6-v2")
    query_vec = model.encode("GPU加速向量检索")

    results = table.search(query_vec.tolist()).limit(5).to_list()
    print(f"\nDirect LanceDB search results: {len(results)}")
    for r in results:
        print(f"  ID: {r.get('id', 'N/A')}, Distance: {r.get('_distance', 'N/A'):.4f}")
else:
    print("No tables found!")
