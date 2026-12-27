/* showcase-data.js - 静态兜底数据（保证双击 file:// 打开或离线断网时图表、归档表与时间线依然完整渲染） */

window.DEEPRAG_FALLBACK_DATA = {
  metrics: {
    evaluation_results: {
      data: [
        {
          id: 'e2e_20',
          name: 'e2e_20 主路径回归',
          n: 20,
          eval_method: 'heuristic',
          eval_method_label: '离线启发式',
          is_default_suite: true,
          latest: { label: '最近重跑 (rerank_on)', passed: 12, rate: 60.0, ci95: [38.7, 78.1], date: '2026-10-01 / 10-04', source: 'e2e_20_rerank_on.json · e2e_20_20261004_rerun2.json' },
          best: { label: '历史单次最好', passed: 19, rate: 95.0, ci95: [76.4, 99.1], date: '2026-07-22', source: 'e2e_20_20260722_qdrant_up.json' },
          baseline: { label: '裸跑无库基线', passed: 1, rate: 5.0, ci95: [0.9, 23.6], date: '2026-07-22', source: 'e2e_20_20260722.json' },
          delta_from_best_pp: -35.0,
          markers: [
            { label: 'rerank_off 对照', passed: 14, rate: 70.0, ci95: [48.1, 85.5], date: '2026-10-01', source: 'e2e_20_rerank_off.json' },
            { label: '重跑 #1', passed: 6, rate: 30.0, ci95: [14.5, 51.9], date: '2026-10-04', source: 'e2e_20_20261004_rerun.json' }
          ],
          accuracy: 60.0,
          detail: 'n=20 · 最近重跑 12/20（60.0%，CI95 38.7–78.1%）· 单次最高 19/20（95.0%，回落 -35pp）· 裸跑 1/20'
        },
        {
          id: 'intent_l1',
          name: '意图专项 L1（仅分类）',
          n: 150,
          eval_method: 'intent_only',
          eval_method_label: '仅意图分类',
          is_default_suite: true,
          latest: { label: '规则基线 (v5_rule_only)', passed: 108, rate: 72.0, ci95: [64.3, 78.6], date: '离线复现 2026-10-29', source: 'data/evaluation/intent_eval_results_final.json' },
          best: { label: 'LLM 路由 (use_llm=True)', passed: 118, rate: 78.7, ci95: [71.4, 84.5], date: '存档产物', source: 'data/evaluation/intent_eval_results_v2_llm.json' },
          baseline: { label: '早期规则版', passed: 70, rate: 46.7, ci95: [38.9, 54.6], date: '存档产物', source: 'data/evaluation/intent_eval_results.json' },
          delta_from_best_pp: -6.7,
          markers: [
            { label: '混合路由', passed: 116, rate: 77.3, ci95: [70.0, 83.3], date: '存档产物', source: 'data/evaluation/intent_eval_results_v2_hybrid.json' }
          ],
          accuracy: 72.0,
          detail: 'n=150 · 仅衡量意图分类（非问答准确率）· 规则版 108/150（72.0%）· 混合 116/150 · 早期 70/150'
        },
        {
          id: 'rrf_ablation',
          name: 'RRF 检索消融 Hit@1',
          n: 193,
          eval_method: 'retrieval_only',
          eval_method_label: '纯检索代理',
          is_default_suite: true,
          latest: { label: '严格双词命中 (strict_2kw)', passed: 91, rate: 47.2, ci95: [40.2, 54.2], date: '2026-12-27', source: 'evaluation/reports/rrf_pool_ablation_20261227.json' },
          best: { label: '宽松单词命中 (loose_1kw)', passed: 148, rate: 76.7, ci95: [70.2, 82.1], date: '2026-12-27', source: 'evaluation/reports/rrf_pool_ablation_20261227.json' },
          baseline: null,
          delta_from_best_pp: -29.5,
          markers: [],
          accuracy: 47.2,
          detail: 'n=193 · 纯检索 Hit@1（非生成通过率）· 严格双词 47.2% vs 宽松单词 76.7%（2026-12-27）'
        }
      ],
      non_default_archive: [
        {
          id: 'multidim_39',
          name: '多学科自建子集（已删备份）',
          n: 39,
          passed: 38,
          rate: 97.4,
          ci95: [86.8, 99.5],
          badge: '非默认备份集',
          date: '2026-07-18',
          source: 'evaluation/reports/multidim_latest.json',
          note: '对应已删 39 题子集备份，综合分 7.16/10；默认脚本跑的是 197 题全集，无法复现 97.4%，且答案文本内含召回旧文档的废弃百分比。'
        },
        {
          id: 'multidim_197_partial',
          name: '多学科默认 197 题（未跑完）',
          n: 133,
          passed: 126,
          rate: 94.7,
          ci95: [89.5, 97.4],
          badge: '截断副本 133/197',
          date: '2026-07-18',
          source: 'evaluation/reports/multidim_latest.json.partial.json',
          note: '仅跑至第 133 题（其中 74 题走本地库、59 题走 DuckDuckGo+LLM 回退），不可视作纯本地 RAG 指标。'
        }
      ]
    },
    engineering_scale: {
      data: [
        { name: 'src 代码行数（不含 __init__）', value: 30113, unit: '行' },
        { name: 'AST 测试函数', value: 666, unit: '个' },
        { name: 'src 文件数（不含 __init__）', value: 92, unit: '个' },
        { name: '运行时业务路由', value: 36, unit: '条' },
        { name: 'LangGraph 节点', value: 9, unit: '个' }
      ]
    },
    ragas_scores: {
      data: [
        { metric: 'Context Recall', score: 0.900 },
        { metric: 'Faithfulness', score: 0.904 },
        { metric: 'Context Precision', score: 0.400 },
        { metric: 'RAGAS Score', score: 0.551 }
      ]
    },
    version_evolution: {
      data: [
        { version: 'v0.1', date: '2025.11', milestone: '简单 RAG（111 行）' },
        { version: 'v1.0', date: '2025.12', milestone: 'Corrective RAG（300 行）' },
        { version: 'v2.0', date: '2026.02', milestone: 'Self-RAG 反思（500 行）' },
        { version: 'v2.1', date: '2026.03', milestone: '混合检索 BM25+向量+RRF（800 行）' },
        { version: 'v2.2', date: '2026.06', milestone: '增强检索 + 多层评测体系' },
        { version: 'v2.3', date: '2026.06', milestone: 'LLMOps 工程化（CI / Docker / k8s）' },
        { version: 'v2.4-v2.8', date: '2026.06-07', milestone: 'ReAct Agent + 多模型路由 + Reranker API + Ollama 优化' },
        { version: 'v2.9.x', date: '2026.07-12', milestone: 'GitHub Pages 展示站 + FTS5 BM25 + RRF k=10 离线消融 + 红队回归集' }
      ]
    }
  },
  vectorDb: {
    databases: [
      { name: 'FAISS', index_speed: 1033589 },
      { name: 'LanceDB', index_speed: 35616 },
      { name: 'ChromaDB', index_speed: 2798 }
    ]
  }
};
