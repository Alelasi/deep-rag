"""DeepRAG完整测试运行器
按测试金字塔顺序执行所有测试套件

按 TEST_SUITES 里列出的顺序**逐文件启子进程**运行，而不是交给
`pytest tests/` 一次性跑。这样做的好处是：某个套件挂死/崩溃不会
带走整轮结果，前面的套件结果照样保留。

⚠️ 但要注意 TEST_SUITES 是**手工维护的清单**，只列了 9 个套件——
   它不等于 `tests/` 下的全部测试文件（实际有 40 多个）。
   所以要"跑全部测试"请用 temp/run_tests_per_file.py，那是按目录自动枚举的。
   本脚本的定位是"跑核心几层做快速回归"。

⚠️ L1 层里的 test_v2_4_react.py 描述写着"免费LLM"，说明该套件会真的
   调用外部 LLM 接口。无网络或未配 Key 时会失败——那属于环境问题。
"""
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

TEST_SUITES = [
    # (test_file, description, level)
    ("tests/test_agentic_tools.py",  "Agentic RAG工具箱", "L1"),
    ("tests/test_agent_router.py",   "Agent决策路由器",  "L1"),
    ("tests/test_v2_4_react.py",     "v2.4 ReAct循环+免费LLM", "L1"),
    ("tests/test_qdrant_retriever.py", "Qdrant检索器",     "L1"),
    ("tests/test_reranker.py",       "Reranker重排序",   "L1"),
    ("tests/test_mcp_server.py",     "MCP Server",       "L1"),
    ("tests/test_e2e.py",            "端到端Pipeline",   "L2"),
    ("tests/test_agentic_integration.py", "Agentic集成",  "L2"),
    ("tests/test_api.py",            "FastAPI接口",      "L2"),
]


def run_suite(test_file, description, level):
    """运行单个测试套件，返回(passed, failed)"""
    print(f"\n{'='*60}")
    print(f"  [{level}] {description}")
    print(f"  File: {test_file}")
    print(f"{'='*60}")

    result = subprocess.run(
        [sys.executable, test_file],
        cwd=str(PROJECT_ROOT),
        env={"PYTHONIOENCODING": "utf-8", **__import__("os").environ},
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    output = (result.stdout or "") + (result.stderr or "")
    # 提取最后的 "Results: X/Y passed"
    for line in reversed(output.split("\n")):
        if "Results:" in line and "passed" in line:
            print(f"  {line.strip()}")
            return result.returncode == 0
        if "全部测试通过" in line:
            print(f"  All e2e tests passed")
            return True

    if result.returncode != 0:
        print(f"  FAILED (exit code {result.returncode})")
        # 打印tail供debug
        tail_lines = output.strip().split("\n")[-5:]
        print(f"  Last lines: {tail_lines}")
        return False
    return True


if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  DeepRAG 完整测试运行器")
    print("=" * 60)

    results = []
    for test_file, description, level in TEST_SUITES:
        success = run_suite(test_file, description, level)
        results.append((description, level, success))

    print("\n" + "=" * 60)
    print("  测试套件汇总")
    print("=" * 60)
    for desc, level, success in results:
        status = "PASS" if success else "FAIL"
        print(f"  [{level}] {desc}: {status}")

    total = len(results)
    passed = sum(1 for _, _, s in results if s)
    print(f"\n  总计: {passed}/{total} 套件通过")
    sys.exit(0 if passed == total else 1)
