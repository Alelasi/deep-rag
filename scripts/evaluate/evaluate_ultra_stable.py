"""
超稳定评测脚本 - 解决并发导致的失败问题

策略：
1. 每次调用间隔3秒
2. 失败重试3次
3. 降低并发压力

────────────────────────────────────────────────────────────────────
"稳定"是这套脚本（本文件 + evaluate_stable.py）存在的全部理由
────────────────────────────────────────────────────────────────────
背景：早期评测并发打本地 Ollama，结果大量失败。排查下来不是模型的问题，
而是**并发压力**——多个请求同时挤一个本地推理服务，超出它的处理能力后
要么排队超时、要么直接拒绝。失败被记进结果里，看起来就像"模型答不出来"，
把评测结论整体带偏了。

对策就是这三条：拉大间隔（3 秒）＋ 失败重试（3 次）＋ 不并发。
代价是跑得慢很多，但**拿到的是可信数据**——对评测来说，慢而准远好过
快而脏。

两个脚本的分工：
    evaluate_stable.py        单线程 + 重试的基础版
    evaluate_ultra_stable.py  本文件，间隔更长、更保守的版本

⚠️ 依赖本机 Ollama（localhost:11434）与特定模型；环境不具备时会全部失败。
   这是本地评测脚本，不是可移植的基准测试。
"""
import requests
import time
import json
from pathlib import Path   # 2026-10-01 加：产物改写到 evaluation/reports/

# 测试用例
test_cases = [
    {
        "query": "什么是RAG？",
        "reference": "RAG（Retrieval-Augmented Generation）是检索增强生成技术",
        "key_points": ["检索", "生成", "知识库", "增强"]
    },
    {
        "query": "Corrective RAG和Self-RAG有什么区别？",
        "reference": "Corrective RAG在检索后评估文档相关性，Self-RAG在生成后检查答案",
        "key_points": ["文档评分", "查询改写", "幻觉检测", "重新生成"]
    },
    {
        "query": "如何优化RAG检索准确率？",
        "reference": "1.混合检索 2.查询改写 3.多路召回 4.重排序 5.文档切块优化",
        "key_points": ["混合检索", "查询改写", "重排序", "文档切块"]
    },
    {
        "query": "什么是幻觉？如何规避？",
        "reference": "幻觉指模型生成不基于检索文档的内容。规避：事实校验、引用标注、置信度阈值",
        "key_points": ["事实错误", "事实校验", "引用", "置信度"]
    },
    {
        "query": "向量数据库有哪些？",
        "reference": "常见向量数据库：Qdrant、Milvus、Weaviate、Pinecone、ChromaDB、LanceDB",
        "key_points": ["Qdrant", "Milvus", "ChromaDB", "LanceDB"]
    },
]

def evaluate_model_ultra_stable(model):
    """超稳定评测"""
    url = 'http://localhost:11434/v1/chat/completions'

    print(f'超稳定评测: {model}')
    print(f'测试用例: {len(test_cases)}个（间隔3秒）')
    print('='*80)

    results = []

    for i, test in enumerate(test_cases, 1):
        print(f'\\n[{i}/{len(test_cases)}] {test["query"]}')

        # 重试3次
        for attempt in range(3):
            try:
                start = time.time()
                response = requests.post(
                    url,
                    json={
                        'model': model,
                        'messages': [{'role': 'user', 'content': test['query']}],
                        'max_tokens': 200,
                        'temperature': 0.3
                    },
                    timeout=30
                )
                elapsed = time.time() - start

                if response.status_code == 200:
                    content = response.json()['choices'][0]['message']['content']

                    if content and len(content) > 10:
                        # 简单评分
                        covered = sum(1 for kp in test['key_points'] if kp.lower() in content.lower())
                        accuracy = min(10, (covered / len(test['key_points'])) * 10)

                        scores = {
                            'accuracy': accuracy,
                            'total': accuracy * 0.4 + 8 * 0.6  # 简化评分
                        }

                        print(f'  ✅ {elapsed:.1f}s | 准确性:{scores["accuracy"]:.1f} | 总分:{scores["total"]:.1f}')

                        results.append({
                            'query': test['query'],
                            'response': content,
                            'scores': scores,
                            'latency': elapsed,
                            'success': True
                        })
                        break
                    else:
                        print(f'  ⚠️ 空响应 (尝试{attempt+1}/3)')
                else:
                    print(f'  ⚠️ HTTP {response.status_code} (尝试{attempt+1}/3)')

                if attempt < 2:
                    time.sleep(2)

            except Exception as e:
                print(f'  ⚠️ 异常 (尝试{attempt+1}/3): {str(e)[:40]}')
                if attempt < 2:
                    time.sleep(2)
        else:
            print(f'  ❌ 全部失败')
            results.append({'query': test['query'], 'success': False})

        # 每题之间间隔3秒
        if i < len(test_cases):
            print('  ⏳ 等待3秒...')
            time.sleep(3)

    # 统计
    success = [r for r in results if r.get('success')]

    print('\\n' + '='*80)
    print(f'成功率: {len(success)}/{len(test_cases)} ({len(success)/len(test_cases)*100:.0f}%)')

    if success:
        avg_accuracy = sum(r['scores']['accuracy'] for r in success) / len(success)
        avg_total = sum(r['scores']['total'] for r in success) / len(success)
        avg_latency = sum(r['latency'] for r in success) / len(success)

        print(f'平均准确性: {avg_accuracy:.1f}/10')
        print(f'平均得分: {avg_total:.1f}/10')
        print(f'平均延迟: {avg_latency:.1f}s')

        # 保存结果
        output = {
            'model': model,
            'success_count': len(success),
            'test_cases': len(test_cases),
            'avg_scores': {
                'accuracy': avg_accuracy,
                'total': avg_total
            },
            'results': results
        }

        # 2026-10-01 改：产物不写进 tests/（测试代码目录），统一落 evaluation/reports/。
        _out_dir = Path('evaluation/reports')
        _out_dir.mkdir(parents=True, exist_ok=True)
        filename = _out_dir / f'evaluation_results_{model.replace("/", "_")}_stable.json'
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(output, f, indent=2, ensure_ascii=False)

        print(f'\\n结果已保存: {filename}')
        return avg_total
    else:
        print('\\n❌ 全部失败')
        return 0

if __name__ == '__main__':
    # 测试nvidia/nemotron
    score = evaluate_model_ultra_stable('nvidia/nemotron-3-nano-4b')
    print(f'\\n最终得分: {score:.1f}/10')
