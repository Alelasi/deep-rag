"""
稳定版评测脚本 - 单线程，带重试机制

解决之前批量测试失败的问题

"之前批量测试失败"的根因是**并发压力**而不是模型能力：多个请求同时打
本地 Ollama，超出处理能力后排队超时或被拒，失败被记进结果，看起来像
模型答不出来。所以这里改成单线程 + 每步重试。

更保守的版本见 evaluate_ultra_stable.py（间隔更长）。
"""
import requests
import time
import json
from pathlib import Path   # 2026-10-01 加：产物改写到 evaluation/reports/

def evaluate_model_stable(model, test_cases, output_file):
    """单线程 + 最多 3 次重试地评测一个模型，结果写入 output_file。

    内层是"每题重试 3 次"的循环（见下方 for attempt in range(3)）：
    重试是为了把**瞬时失败**（本地服务排队超时/被拒）与**真实答不出来**
    区分开。没有重试的话，前者会污染结果，让分数虚低。

    代价是失败题会拖长总耗时（每题最多 3 倍时间），这是换取可信数据的
    必要成本。
    """
    url = 'http://localhost:11434/v1/chat/completions'

    print(f'稳定评测: {model}')
    print(f'测试用例: {len(test_cases)}个')
    print('='*80)

    results = []

    for i, test in enumerate(test_cases, 1):
        # 打印题号与问题，便于对照日志定位是哪一题失败（评测跑得慢，
        # 没有进度输出时无法判断是卡住了还是在正常工作）
        print(f'\\n[{i}/{len(test_cases)}] {test["query"]}')

        # 重试机制（最多3次）
        for attempt in range(3):
            try:
                start = time.time()
                response = requests.post(
                    url,
                    json={
                        'model': model,
                        'messages': [{'role': 'user', 'content': test['query']}],
                        'max_tokens': 300,
                        'temperature': 0.3
                    },
                    timeout=30
                )
                elapsed = time.time() - start

                if response.status_code == 200:
                    content = response.json()['choices'][0]['message']['content']

                    # 简单评分
                    from tests.evaluate_llm_quality import evaluate_response
                    scores = evaluate_response(
                        test['query'],
                        content,
                        test['reference'],
                        test['key_points']
                    )

                    print(f'  ✅ {elapsed:.1f}s | 得分:{scores["total"]:.1f}')

                    results.append({
                        'query': test['query'],
                        'response': content,
                        'scores': scores,
                        'latency': elapsed,
                        'success': True
                    })
                    break
                else:
                    print(f'  ⚠️ 失败 (尝试{attempt+1}/3)')
                    if attempt < 2:
                        time.sleep(2)
            except Exception as e:
                print(f'  ⚠️ 异常 (尝试{attempt+1}/3): {str(e)[:40]}')
                if attempt < 2:
                    time.sleep(2)
        else:
            print(f'  ❌ 全部失败')
            results.append({
                'query': test['query'],
                'success': False
            })

    # 统计
    success = [r for r in results if r.get('success')]
    if success:
        avg_scores = {
            'total': sum(r['scores']['total'] for r in success) / len(success),
            'accuracy': sum(r["scores"]["accuracy"] for r in success) / len(success),
        }

        print('\\n' + '='*80)
        print(f'成功率: {len(success)}/{len(test_cases)} ({len(success)/len(test_cases)*100:.0f}%)')
        print(f'综合得分: {avg_scores["total"]:.1f}/10')

        # 保存
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump({
                'model': model,
                'success_count': len(success),
                'test_cases': len(test_cases),
                'avg_scores': avg_scores,
                'results': results
            }, f, indent=2, ensure_ascii=False)

        return avg_scores['total']
    else:
        print('\\n❌ 全部失败')
        return 0

if __name__ == '__main__':
    # 导入测试用例
    import sys
    sys.path.insert(0, 'tests')
    from evaluate_llm_quality import test_cases

    # 评测nemotron
    # 2026-10-01 改：产物不写进 tests/（测试代码目录），统一落 evaluation/reports/。
    _out_dir = Path('evaluation/reports')
    _out_dir.mkdir(parents=True, exist_ok=True)
    score = evaluate_model_stable(
        'nvidia/nemotron-3-nano-4b',
        test_cases,
        str(_out_dir / 'evaluation_results_nvidia-nemotron-stable.json')
    )

    print(f'\\n最终得分: {score:.1f}/10')
