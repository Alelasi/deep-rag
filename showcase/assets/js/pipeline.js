/* pipeline.js - 横版可交互 7 层 LangGraph 自纠错管线（无 Mermaid 字体截断与竖向浪费） */

document.addEventListener('DOMContentLoaded', () => {
  const container = document.getElementById('pipeline-stage');
  if (!container) return;

  const stages = [
    {
      id: 'analyze',
      step: '01',
      name: 'Query Analysis',
      zh: '查询分析',
      file: 'src/agents/query_analyzer.py',
      tone: 'accent',
      summary: '识别问题类型（概念 / 版本 / 对比 / 不可答），结合 input_guard 筛查提示词注入与 Base64 编码探测。',
      detail: '默认走离线确定性节点（USE_LLM_PIPELINE_NODES=false）；命中不可答规则时设置 needs_rag=false 直接短路拒答。'
    },
    {
      id: 'retrieve',
      step: '02',
      name: 'Hybrid Retrieval',
      zh: '混合检索',
      file: 'src/config.py:999-1001',
      tone: 'accent',
      summary: '并行召回 Qdrant 稠密语义向量（INT8）与 SQLite FTS5 BM25 关键词索引，经等权 RRF 融合排序。',
      detail: '默认参数：RRF_K = 10，HYBRID_BM25_WEIGHT = 0.5，HYBRID_VECTOR_WEIGHT = 0.5；API 模式可选 bge-reranker-v2-m3 精排候选池。'
    },
    {
      id: 'grade',
      step: '03',
      name: 'Doc Grading',
      zh: '文档评分',
      file: 'src/agents/doc_grader.py',
      tone: 'slate',
      summary: '逐条评估召回片段与原问题的相关性，过滤噪声文档。',
      detail: '无相关文档时触发 Query Rewrite 回流重检；重试耗尽则走 Web Search 兜底（mock Web 结果不入生成证据）。'
    },
    {
      id: 'generate',
      step: '04',
      name: 'Generation',
      zh: '答案生成',
      file: 'src/pipeline/build.py:857-865',
      tone: 'accent',
      summary: '仅基于通过评分的证据片段生成结构化回答，并附带引用来源标注。',
      detail: '证据为空或低于置信阈值时强制进入无证据拒答分支，避免在缺少依据时硬编数字与条款。'
    },
    {
      id: 'fact',
      step: '05',
      name: 'Fact Check',
      zh: '事实校验',
      file: 'src/agents/fact_checker.py',
      tone: 'warn',
      summary: '核对生成文本中的关键事实与检索上下文是否一致，计算幻觉风险评分。',
      detail: '即使默认关闭 Self-RAG 多轮闭环（ENABLE_SELF_RAG_LOOP=false），校验失败仍允许 1 次兜底 Regenerate。'
    },
    {
      id: 'conflict',
      step: '06',
      name: 'Conflicts',
      zh: '冲突检测',
      file: 'src/agents/conflict_resolver.py',
      tone: 'ok',
      summary: '识别多文档之间关于版本、参数或行为描述的矛盾点，向用户明示分歧。',
      detail: '离线正则检测耗时低但会漏抓复杂语义区间；切换 LLM 节点可提升语义召回但耗时升至 11–16s。'
    },
    {
      id: 'final',
      step: '07',
      name: 'Output / Review',
      zh: '输出与复核',
      file: 'src/pipeline/build.py:865',
      tone: 'ok',
      summary: '组装最终回答、证据溯源、告警标记与可选人工复核出口（human_review）。',
      detail: '共 9 个 LangGraph 节点（含 rewrite_query 与 web_search 支路），全程支持 Tracer 记录与离线回放。'
    }
  ];

  let activeId = 'retrieve';

  function render() {
    const active = stages.find(s => s.id === activeId) || stages[0];

    const nodesHtml = stages.map((s, idx) => `
      <div class="pipe-node-wrap">
        <button
          type="button"
          class="pipe-node tone-${s.tone} ${s.id === activeId ? 'active' : ''}"
          data-stage="${s.id}"
          aria-pressed="${s.id === activeId ? 'true' : 'false'}"
        >
          <span class="pipe-step">${s.step}</span>
          <span class="pipe-name">${s.name}</span>
          <span class="pipe-zh">${s.zh}</span>
        </button>
        ${idx < stages.length - 1 ? '<span class="pipe-arrow" aria-hidden="true">→</span>' : ''}
      </div>
    `).join('');

    container.innerHTML = `
      <div class="pipe-rail" role="group" aria-label="7 层自纠错管线节点">${nodesHtml}</div>

      <div class="pipe-loops" aria-label="纠错回环路径">
        <div class="loop-pill warn">
          <span class="loop-dot" aria-hidden="true"></span>
          <span>Corrective 回环：<code>03 评分不足</code> → <code>rewrite_query</code> → <code>02 重检</code> → <code>web_search 兜底</code></span>
        </div>
        <div class="loop-pill ok">
          <span class="loop-dot" aria-hidden="true"></span>
          <span>Self-RAG 护栏：<code>05 校验失败</code> → <code>regenerate (兜底 1 次)</code> → <code>04 重生</code></span>
        </div>
      </div>

      <div class="pipe-inspector tone-${active.tone}">
        <div class="inspector-head">
          <div class="inspector-title">
            <span class="inspector-badge">${active.step}</span>
            <strong>${active.name} · ${active.zh}</strong>
          </div>
          <code class="inspector-file">${active.file}</code>
        </div>
        <p class="inspector-summary">${active.summary}</p>
        <p class="inspector-detail">${active.detail}</p>
      </div>
    `;

    container.querySelectorAll('.pipe-node').forEach(btn => {
      btn.addEventListener('click', () => {
        const next = btn.dataset.stage;
        if (next === activeId) return;
        activeId = next;
        render();
      });
    });
  }

  render();
});
