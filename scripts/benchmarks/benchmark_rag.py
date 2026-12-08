"""
RAG检索性能基准测试
测试延迟、吞吐量、准确率

测的是**检索环节**（UnifiedRetriever），不含生成——所以这里的延迟
只反映"找到相关文档"有多快，不是端到端问答耗时。两者别混着说。

⚠️ 需要向量库可用且目标集合有数据。空库时延迟测出来会很好看
   （检索不到东西自然快），是典型的假基准——跑之前先确认库非空。

⚠️ 依赖相对路径 sys.path.insert(0, '.')，须在项目根目录下运行。
"""
import sys
sys.path.insert(0, '.')

import time
from src.retrieval.unified_retriever import UnifiedRetriever


def benchmark_latency(retriever, queries, top_k=5):
    """逐条查询并记录耗时，最后算平均值（毫秒）。

    用固定 mode="simple" 单路检索，是为了让不同批次的结果可比；
    混用 enhanced/agentic 会让延迟差异变成"模式差异"而非"性能差异"。
    """
    print("🔍 延迟测试")
    print("-" * 50)

    # 每条查询单独计时并保留原始样本（不只是平均值）——
    # 只报均值会被个别慢查询拉偏，看分布才知道是否稳定。
    latencies = []

    for query in queries:
        start = time.time()
        result = retriever.search(query, top_k=top_k, mode="simple")
        elapsed = (time.time() - start) * 1000  # ms
        latencies.append(elapsed)

    avg_latency = sum(latencies) / len(latencies)
    min_latency = min(latencies)
    max_latency = max(latencies)

    print(f"平均延迟: {avg_latency:.1f} ms")
    print(f"最小延迟: {min_latency:.1f} ms")
    print(f"最大延迟: {max_latency:.1f} ms")
    print()

    return avg_latency


def benchmark_throughput(retriever, queries, duration=10):
    """测试吞吐量"""
    print("⚡ 吞吐量测试")
    print("-" * 50)

    count = 0
    start = time.time()

    while time.time() - start < duration:
        for query in queries:
            retriever.search(query, top_k=3, mode="simple")
            count += 1

            if time.time() - start >= duration:
                break

    elapsed = time.time() - start
    throughput = count / elapsed

    print(f"总查询数: {count}")
    print(f"总耗时: {elapsed:.1f} s")
    print(f"吞吐量: {throughput:.1f} queries/s")
    print()

    return throughput


def benchmark_modes(retriever, queries):
    """测试不同模式"""
    print("🎯 模式对比测试")
    print("-" * 50)

    modes = ['simple', 'smart', 'expanded']

    for mode in modes:
        latencies = []

        for query in queries:
            start = time.time()
            retriever.search(query, top_k=3, mode=mode)
            elapsed = (time.time() - start) * 1000
            latencies.append(elapsed)

        avg = sum(latencies) / len(latencies)
        print(f"{mode:10s}: {avg:6.1f} ms")

    print()


def main():
    print("=" * 70)
    print("🚀 RAG 检索性能基准测试")
    print("=" * 70)
    print()

    # 初始化
    print("📦 初始化检索器...")
    retriever = UnifiedRetriever(
        collection_name='full_docs',
        device='cuda'
    )

    stats = retriever.get_stats()
    print(f"✅ 知识库: {stats['total_docs']} 个文档")
    print()

    # 测试查询
    test_queries = [
        "GPU 加速",
        "内存优化",
        "向量检索",
        "RAG 系统",
        "性能提升",
    ]

    print("=" * 70)
    print("📊 基准测试")
    print("=" * 70)
    print()

    # 延迟测试
    avg_latency = benchmark_latency(retriever, test_queries)

    # 吞吐量测试
    throughput = benchmark_throughput(retriever, test_queries, duration=5)

    # 模式对比
    benchmark_modes(retriever, test_queries)

    # 总结
    print("=" * 70)
    print("📈 性能总结")
    print("=" * 70)
    print(f"知识库大小: {stats['total_docs']} 个文档")
    print(f"平均延迟: {avg_latency:.1f} ms")
    print(f"吞吐量: {throughput:.1f} queries/s")
    print()

    # 性能评级
    if avg_latency < 100:
        print("✅ 延迟: 优秀 (<100ms)")
    elif avg_latency < 200:
        print("✅ 延迟: 良好 (100-200ms)")
    else:
        print("⚠️ 延迟: 需优化 (>200ms)")

    if throughput > 10:
        print("✅ 吞吐量: 优秀 (>10 q/s)")
    elif throughput > 5:
        print("✅ 吞吐量: 良好 (5-10 q/s)")
    else:
        print("⚠️ 吞吐量: 需优化 (<5 q/s)")


if __name__ == "__main__":
    main()
