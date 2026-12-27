/* pipeline.js - 7 层 Pipeline Mermaid 流程图（低饱和图纸风，防字体未就绪截断） */

document.addEventListener('DOMContentLoaded', () => {
  const mermaidConfig = `
    %%{init: {
      'theme': 'base',
      'themeVariables': {
        'primaryColor': '#e9f1f3',
        'primaryTextColor': '#141920',
        'primaryBorderColor': '#1a4d5c',
        'lineColor': '#8c96a2',
        'secondaryColor': '#f3f4f6',
        'tertiaryColor': '#ffffff',
        'fontFamily': 'Inter, "Noto Sans SC", "Microsoft YaHei", sans-serif',
        'fontSize': '13px'
      },
      'flowchart': {
        'htmlLabels': false,
        'padding': 18,
        'nodeSpacing': 52,
        'rankSpacing': 54,
        'curve': 'basis'
      }
    }}%%
    graph TD
      Start([用户查询]) --> A["1. Query Analysis<br/>查询分析"]
      A --> B["2. Retrieval<br/>Qdrant + FTS5 + RRF"]
      B --> C["3. Document Grading<br/>文档评分"]
      C --> D{相关文档?}
      D -->|有相关文档| E["4. Answer Generation<br/>答案生成"]
      D -->|无相关文档| F["Query Rewrite<br/>查询改写"]
      F --> B
      D -->|重试耗尽| G["Web Search<br/>联网兜底"]
      G --> E
      E --> H["5. Fact Checking<br/>事实校验"]
      H --> I{幻觉检测}
      I -->|检测通过| J["6. Conflict Detection<br/>冲突检测"]
      I -->|检测失败| K["Regenerate<br/>重新生成"]
      K --> E
      J --> L["7. Final Answer<br/>最终答案"]
      L --> End([输出结果])

      style Start fill:#141920,stroke:#141920,color:#ffffff
      style End fill:#215a42,stroke:#215a42,color:#ffffff
      style A fill:#e9f1f3,stroke:#1a4d5c,color:#141920
      style B fill:#e9f1f3,stroke:#1a4d5c,color:#141920
      style C fill:#ffffff,stroke:#4f6d7a,color:#141920
      style E fill:#e9f1f3,stroke:#1a4d5c,color:#141920
      style H fill:#f7f2e9,stroke:#815316,color:#141920
      style J fill:#edf3f0,stroke:#215a42,color:#141920
      style L fill:#edf3f0,stroke:#215a42,color:#141920
      style F fill:#f3f4f6,stroke:#8c96a2,color:#48525e
      style G fill:#f3f4f6,stroke:#8c96a2,color:#48525e
      style K fill:#f3f4f6,stroke:#8c96a2,color:#48525e
      style D fill:#ffffff,stroke:#4f6d7a,color:#141920
      style I fill:#f7f2e9,stroke:#815316,color:#141920
  `;

  const container = document.getElementById('mermaid-pipeline');
  if (!container) return;

  const renderMermaid = () => {
    container.innerHTML = `<div class="mermaid">${mermaidConfig}</div>`;
    if (window.mermaid) {
      window.mermaid.initialize({
        startOnLoad: false,
        securityLevel: 'loose',
        flowchart: {
          htmlLabels: false,
          padding: 18,
          nodeSpacing: 52,
          rankSpacing: 54,
          curve: 'basis',
          useMaxWidth: true
        }
      });
      window.mermaid.run({ nodes: container.querySelectorAll('.mermaid') });
    }
  };

  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(renderMermaid).catch(renderMermaid);
  } else {
    renderMermaid();
  }
});
