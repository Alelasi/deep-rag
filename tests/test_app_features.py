"""前端功能自动化测试 — 测试队列、查询、缓存等所有功能"""
import os
import sys
import time

os.environ['no_proxy'] = 'localhost,127.0.0.1'
os.environ['NO_PROXY'] = 'localhost,127.0.0.1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
sys.path.insert(0, '.')

def test_1_dedup_queue():
    """测试1：队列去重"""
    print("[测试1] 队列去重...", end=" ")
    queue = []

    def add_to_queue(q, queue):
        """模拟添加到队列（带去重）"""
        if q.strip() and q.strip() not in [x["text"] for x in queue]:
            queue.append({"text": q.strip(), "selected": True})

    add_to_queue("INTJ的主导功能是什么？", queue)
    add_to_queue("INTJ的主导功能是什么？", queue)  # 重复
    add_to_queue("什么是MBTI？", queue)
    add_to_queue("什么是MBTI？", queue)  # 重复

    if len(queue) == 2:
        print(f"✅ 通过 (2个唯一问题)")
        return True
    else:
        print(f"❌ 失败 (期望2个，实际{len(queue)}个)")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
def test_2_queue_select_deselect():
    """测试2：队列全选/全不选"""
    print("[测试2] 队列全选/全不选...", end=" ")
    queue = [
        {"text": "问题1", "selected": True},
        {"text": "问题2", "selected": False},
        {"text": "问题3", "selected": True},
    ]

    # 全选
    for q in queue:
        q["selected"] = True
    n_selected = sum(1 for q in queue if q["selected"])

    if n_selected != 3:
        print(f"❌ 全选失败 (期望3，实际{n_selected})")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
    # 全不选
    for q in queue:
        q["selected"] = False
    n_selected = sum(1 for q in queue if q["selected"])

    if n_selected != 0:
        print(f"❌ 全不选失败 (期望0，实际{n_selected})")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
    print("✅ 通过")
    return True

def test_3_queue_delete():
    """测试3：队列删除"""
    print("[测试3] 队列删除...", end=" ")
    queue = [
        {"text": "问题1", "selected": True},
        {"text": "问题2", "selected": False},
        {"text": "问题3", "selected": True},
    ]

    # 删除选中的
    queue = [q for q in queue if not q.get("selected", True)]

    if len(queue) == 1 and queue[0]["text"] == "问题2":
        print("✅ 通过")
        return True
    else:
        print(f"❌ 失败 (期望1个，实际{len(queue)}个)")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
def test_4_queue_edit():
    """测试4：队列编辑"""
    print("[测试4] 队列编辑...", end=" ")
    queue = [
        {"text": "原始问题", "selected": True},
    ]

    # 编辑
    queue[0]["text"] = "修改后的问题"

    if queue[0]["text"] == "修改后的问题":
        print("✅ 通过")
        return True
    else:
        print(f"❌ 失败")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
def test_5_qdrant_connection():
    """测试5：Qdrant 连接"""
    print("[测试5] Qdrant 连接...", end=" ")
    try:
        from src.retrieval.qdrant_retriever import get_qdrant_retriever
        retriever = get_qdrant_retriever()
        count = retriever.count()
        if count > 0:
            print(f"✅ 通过 ({count} 篇文档)")
            return True
        else:
            print(f"❌ 失败 (0 篇文档)")
            assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
    except AssertionError:
        raise  # 断言穿透：AssertionError 是 Exception 子类，不加这行会被下面吞掉
    except Exception as e:
        print(f"❌ 失败 ({e})")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
def test_6_embedding_performance():
    """测试6：Embedding 性能"""
    print("[测试6] Embedding 性能...", end=" ")
    try:
        from src.config import EMBEDDING_MODEL, DEVICE
        from src.ui.model_cache import get_embedding_model

        embedder = get_embedding_model(EMBEDDING_MODEL, DEVICE)

        # 首次加载
        t0 = time.time()
        emb1 = embedder.encode(["测试"])
        t1 = time.time()
        first_load = t1 - t0

        # 后续调用
        times = []
        for _ in range(3):
            t0 = time.time()
            embedder.encode(["测试"])
            t1 = time.time()
            times.append(t1 - t0)

        avg = sum(times) / len(times)

        if avg < 0.1:  # 平均小于100ms
            print(f"✅ 通过 (首次{first_load:.3f}s, 平均{avg:.3f}s)")
            return True
        else:
            print(f"❌ 失败 (平均{avg:.3f}s > 0.1s)")
            assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
    except AssertionError:
        raise  # 断言穿透：AssertionError 是 Exception 子类，不加这行会被下面吞掉
    except Exception as e:
        print(f"❌ 失败 ({e})")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
def test_7_llm_performance():
    """测试7：LLM API 性能"""
    print("[测试7] LLM API 性能...", end=" ")
    try:
        from src.config import get_llm

        llm = get_llm(temperature=0.3)
        times = []
        for _ in range(3):
            # 免费档会间歇回 1305「访问量过大」，一次 429 不代表性能问题，退避后重试
            for attempt in range(3):
                t0 = time.time()
                try:
                    llm.invoke("你好")
                except Exception as exc:  # noqa: BLE001
                    if attempt == 2:
                        raise
                    print(f"(retry {attempt + 1}: {str(exc)[:40]})", end=" ")
                    time.sleep(4 * (attempt + 1))
                    continue
                times.append(time.time() - t0)
                break

        avg = sum(times) / len(times)

        # 免费档和付费档不是一个量级：智谱 flash 冷启动能到 20s+，卡 10s 只会天天红
        from src.config import LLM_MODEL
        limit = 40 if "flash" in (LLM_MODEL or "") else 10
        if avg < limit:
            print(f"✅ 通过 (平均{avg:.2f}s, 阈值{limit}s)")
            return True
        else:
            print(f"❌ 失败 (平均{avg:.2f}s > {limit}s)")
            assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
    except AssertionError:
        raise  # 断言穿透：AssertionError 是 Exception 子类，不加这行会被下面吞掉
    except Exception as e:
        print(f"❌ 失败 ({e})")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
def test_8_bm25_cache():
    """测试8：BM25 缓存"""
    print("[测试8] BM25 缓存...", end=" ")
    try:
        from src.retrieval.cache import get_cached_bm25
        from rank_bm25 import BM25Okapi
        import jieba

        # 首次构建
        docs = [{"content": f"测试文档{i}"} for i in range(100)]
        # ⚠️ 计时必须用 perf_counter（高分辨率单调时钟），**不能**用 time.time()：
        #    Windows 上 time.time() 分辨率约 15.6ms，而缓存命中只要 ~0.007ms，
        #    两个数会被**同时量成 0.000**，于是 `0.0 < 0.0 * 0.1` 为假 →
        #    报出"缓存没生效"这个**假的**失败（2026-09-24 实测确认缓存本身正常：
        #    首次 0.241ms / 缓存 0.007ms / 返回同一对象）。
        #    一个测不出差别的量具，报出来的成败都不算数。
        t0 = time.perf_counter()
        bm25 = get_cached_bm25("test_cache", lambda: BM25Okapi([list(jieba.cut(d["content"])) for d in docs]))
        t1 = time.perf_counter()
        first_build = t1 - t0

        # 缓存命中
        t2 = time.perf_counter()
        bm25_cached = get_cached_bm25("test_cache", lambda: BM25Okapi([list(jieba.cut(d["content"])) for d in docs]))
        t3 = time.perf_counter()
        cached = t3 - t2

        # 主判据：缓存必须返回**同一实例**——这才是"缓存生效"的定义，
        # 且完全不依赖计时（计时比值只作旁证，负载一抖就会误判）。
        assert bm25_cached is bm25, "缓存未返回同一实例（缓存没生效）"

        if cached < first_build * 0.1:  # 缓存应该快10倍以上
            print(f"✅ 通过 (首次{first_build*1000:.2f}ms, 缓存{cached*1000:.3f}ms)")
            return True
        else:
            print(f"❌ 失败 (首次{first_build*1000:.2f}ms, 缓存{cached*1000:.3f}ms)")
            assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
    except AssertionError:
        raise  # 断言穿透：AssertionError 是 Exception 子类，不加这行会被下面吞掉
    except Exception as e:
        print(f"❌ 失败 ({e})")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
def test_9_doc_cache():
    """测试9：文档缓存"""
    print("[测试9] 文档缓存...", end=" ")
    try:
        from src.retrieval.cache import get_cached_documents

        # 首次获取
        # ⚠️ 同测试8：用 perf_counter，不用 time.time()（分辨率不足会把两者都量成 0）
        t0 = time.perf_counter()
        docs = get_cached_documents("test_doc_cache", lambda: [{"content": f"doc{i}"} for i in range(100)])
        t1 = time.perf_counter()
        first_fetch = t1 - t0

        # 缓存命中
        t2 = time.perf_counter()
        docs_cached = get_cached_documents("test_doc_cache", lambda: [{"content": f"doc{i}"} for i in range(100)])
        t3 = time.perf_counter()
        cached = t3 - t2

        # 主判据：缓存必须返回**同一实例**（不依赖计时）
        assert len(docs) == 100, f"首次获取到 {len(docs)} 条，期望 100"
        assert docs_cached is docs, "缓存未返回同一实例（缓存没生效）"

        if cached < first_fetch * 0.1:
            print(f"✅ 通过 (首次{first_fetch*1000:.2f}ms, 缓存{cached*1000:.3f}ms)")
            return True
        else:
            # 原写法只打一句"❌ 失败"，看不出是哪个条件不满足、差多少
            print(f"❌ 失败 (缓存未快10倍: 首次{first_fetch*1000:.2f}ms, 缓存{cached*1000:.3f}ms)")
            assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
    except AssertionError:
        raise  # 断言穿透：AssertionError 是 Exception 子类，不加这行会被下面吞掉
    except Exception as e:
        print(f"❌ 失败 ({e})")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
def test_10_vector_search():
    """测试10：向量检索"""
    print("[测试10] 向量检索...", end=" ")
    try:
        from src.retrieval.qdrant_retriever import get_qdrant_retriever
        from src.config import EMBEDDING_MODEL, DEVICE
        from src.ui.model_cache import get_embedding_model

        retriever = get_qdrant_retriever()
        embedder = get_embedding_model(EMBEDDING_MODEL, DEVICE)

        qemb = embedder.encode(["INTJ功能排序"]).tolist()[0]
        results = retriever.search(qemb, top_k=3)

        if len(results) == 3:
            print(f"✅ 通过 (返回{len(results)}条)")
            return True
        else:
            print(f"❌ 失败 (返回{len(results)}条)")
            assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
    except AssertionError:
        raise  # 断言穿透：AssertionError 是 Exception 子类，不加这行会被下面吞掉
    except Exception as e:
        print(f"❌ 失败 ({e})")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
def test_11_qdrant_restart():
    """测试11：Qdrant 重启持久化"""
    print("[测试11] Qdrant 重启持久化...", end=" ")
    try:
        from src.retrieval.qdrant_retriever import get_qdrant_retriever
        import subprocess

        retriever = get_qdrant_retriever()
        count_before = retriever.count()

        # 重启 Qdrant
        docker = r"C:\Program Files\Docker\Docker\resources\bin\docker.exe"
        subprocess.run([docker, "restart", "qdrant"], capture_output=True)
        time.sleep(10)

        # 验证
        retriever2 = get_qdrant_retriever()
        count_after = retriever2.count()

        if count_before == count_after and count_after > 0:
            print(f"✅ 通过 (重启前{count_before}, 重启后{count_after})")
            return True
        else:
            print(f"❌ 失败 (重启前{count_before}, 重启后{count_after})")
            assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"
    except AssertionError:
        raise  # 断言穿透：AssertionError 是 Exception 子类，不加这行会被下面吞掉
    except Exception as e:
        print(f"❌ 失败 ({e})")
        assert False, "见上方 ❌ 失败 行（返回值在 pytest 下会被丢弃，故改为断言）"

def _safe(fn, name: str) -> bool:
    """跑一个检查并用布尔回报；断言失败不让脚本模式的汇总中断。

    2026-09-24 加。背景：本文件的 11 个检查原本只 `return False`，
    而 **pytest 丢弃返回值**——于是它们在被收集时"永远通过"，
    哪怕屏幕上打的是「❌ 失败」。给失败路径补了 `assert False` 之后，
    pytest 能正确判失败；这里再把断言翻回 False，
    好让 `main()` 的汇总表照常往下走（脚本跑法行为不变）。
    """
    try:
        return bool(fn())
    except AssertionError as e:
        print(f"    （{name} 断言失败：{e}）")
        return False


def main():
    print("=" * 60)
    print("前端功能自动化测试")
    print("=" * 60)

    results = []
    results.append(("队列去重", _safe(test_1_dedup_queue, "队列去重")))
    results.append(("队列全选/全不选", _safe(test_2_queue_select_deselect, "队列全选/全不选")))
    results.append(("队列删除", _safe(test_3_queue_delete, "队列删除")))
    results.append(("队列编辑", _safe(test_4_queue_edit, "队列编辑")))
    results.append(("Qdrant 连接", _safe(test_5_qdrant_connection, "Qdrant 连接")))
    results.append(("Embedding 性能", _safe(test_6_embedding_performance, "Embedding 性能")))
    results.append(("LLM API 性能", _safe(test_7_llm_performance, "LLM API 性能")))
    results.append(("BM25 缓存", _safe(test_8_bm25_cache, "BM25 缓存")))
    results.append(("文档缓存", _safe(test_9_doc_cache, "文档缓存")))
    results.append(("向量检索", _safe(test_10_vector_search, "向量检索")))
    results.append(("Qdrant 重启持久化", _safe(test_11_qdrant_restart, "Qdrant 重启持久化")))

    print("\n" + "=" * 60)
    print("测试结果汇总")
    print("=" * 60)
    passed = sum(1 for _, ok in results if ok)
    total = len(results)
    for name, ok in results:
        status = "✅ 通过" if ok else "❌ 失败"
        print(f"  {name}: {status}")
    print(f"\n总计: {passed}/{total} 通过")

    if passed == total:
        print("\n🎉 所有测试通过！")
    else:
        print("\n⚠️ 部分测试失败，需要修复。")

    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

import pytest
pytestmark = pytest.mark.L2
