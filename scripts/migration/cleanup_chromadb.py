"""
清理所有 ChromaDB 目录
迁移到 LanceDB 后执行

⚠️⚠️ 破坏性脚本，请谨慎运行 ⚠️⚠️
    本脚本直接 shutil.rmtree 列出的目录，**没有任何确认步骤、没有 dry-run、
    也没有备份**。一旦执行，命中路径的数据即刻消失、无法从脚本侧恢复。

    运行前必须自查两件事：
      1. 确认这些库里确实没有还需要的数据（先跑 scripts/verify_project_kbs.py
         看点数，或手工确认已迁到新后端）
      2. 确认相对路径的解析基准就是你预期的那一层——下面的路径写的是
         "./deep-rag/chroma_db" 这种形式，只有当**工作目录是项目上级**时才
         指向项目内的库；在别处运行会指向完全不同的位置

    目录名里带 corrupted / failed / backup 的那几个是历史上的损坏库与备份。
"""
import shutil
from pathlib import Path

print("=" * 70)
print("🗑️  清理 ChromaDB 目录")
print("=" * 70)
print()

# 要清理的目录（相对路径，见文件头的基准说明）
# 注意包含 chroma_db 本体——这是"迁移完成后彻底清掉旧库"的意思，
# 不是"清理垃圾文件"。如果迁移还没验收完，务必先把它从列表里注释掉。
CHROMADB_DIRS = [
    "./deep-rag/chroma_db",
    "./deep-rag/chroma_db_extended",
    "./deep-rag/chroma_db_backup_1021mb_20260527_190236",
    "./deep-rag/chroma_db_corrupted_20260527_190427",
    "./deep-rag/chroma_db_corrupted_215105",
    "./deep-rag/chroma_db_failed_200527",
    "./deep-rag/benchmark_chroma",
    "./chroma_db",
    "./chroma_db_extended",
]

total_size = 0
deleted_count = 0

for dir_path in CHROMADB_DIRS:
    path = Path(dir_path)
    if path.exists():
        # 计算大小
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        size_mb = size / (1024 * 1024)
        total_size += size

        print(f"🗑️  删除: {dir_path} ({size_mb:.1f} MB)")

        # 删除
        try:
            shutil.rmtree(path)
            deleted_count += 1
            print(f"   ✅ 已删除")
        except Exception as e:
            print(f"   ❌ 删除失败: {e}")
    else:
        print(f"⚠️  不存在: {dir_path}")

    print()

print("=" * 70)
print(f"✅ 清理完成")
print(f"   删除目录: {deleted_count} 个")
print(f"   释放空间: {total_size / (1024 * 1024):.1f} MB")
print("=" * 70)
