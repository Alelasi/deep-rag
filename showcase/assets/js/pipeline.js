/* pipeline.js - 7 层 Pipeline Mermaid 流程图（低饱和图纸风） */

document.addEventListener('DOMContentLoaded', () => {
  const mermaidConfig = `
    %%{init: {
      'theme': 'base',
      'themeVariables': {
        'primaryColor': '#eaf1f3',
        'primaryTextColor': '#161b21',
        'primaryBorderColor': '#1d4e5f',
        'lineColor': '#8c96a2',
        'secondaryColor': '#f4f5f6',
        'tertiaryColor': '#ffffff',
        'fontFamily': 'Inter, Noto Sans SC, sans-serif',
        'fontSize': '13px'
      }
    }}%%
    graph TD
      Start([用户查询]) --> A["1. Query Analysis<br/>查询分析"]
      A --> B["2. Retrieval<br/>混合检索 Qdrant + FTS5 + RRF"]
      B --> C["3. Document Grading<br/>文档评分"]
      C --> D{相关文档?}
      D -->|有相关文档| E["4. Answer Generation<br/>答案生成"]
      D -->|无相关文档| F["Query Rewrite<br/>查询改写"]
      F --> B
      D -->|重试耗尽| G["Web Search Fallback<br/>网络搜索兜底"]
      G --> E
      E --> H["5. Fact Checking<br/>事实校验"]
      H --> I{幻觉检测}
      I -->|检测通过| J["6. Conflict Detection<br/>冲突检测"]
      I -->|检测失败| K["Regenerate<br/>重新生成"]
      K --> E
      J --> L["7. Final Answer<br/>最终答案"]
      L --> End([输出结果])

      style Start fill:#161b21,stroke:#161b21,color:#ffffff
      style End fill:#235c45,stroke:#235c45,color:#ffffff
      style A fill:#eaf1f3,stroke:#1d4e5f,color:#161b21
      style B fill:#eaf1f3,stroke:#1d4e5f,color:#161b21
      style C fill:#ffffff,stroke:#4f6d7a,color:#161b21
      style E fill:#eaf1f3,stroke:#1d4e5f,color:#161b21
      style H fill:#f7f2e9,stroke:#805518,color:#161b21
      style J fill:#edf3f0,stroke:#235c45,color:#161b21
      style L fill:#edf3f0,stroke:#235c45,color:#161b21
      style F fill:#f4f5f6,stroke:#8c96a2,color:#4a5460
      style G fill:#f4f5f6,stroke:#8c96a2,color:#4a5460
      style K fill:#f4f5f6,stroke:#8c96a2,color:#4a5460
      style D fill:#ffffff,stroke:#4f6d7a,color:#161b21
      style I fill:#f7f2e9,stroke:#805518,color:#161b21
  `;

  const container = document.getElementById('mermaid-pipeline');
  if (container) {
    container.innerHTML = `<div class="mermaid">${mermaidConfig}</div>`;
    if (window.mermaid) {
      window.mermaid.initialize({ startOnLoad: false, securityLevel: 'loose' });
      window.mermaid.run({ nodes: container.querySelectorAll('.mermaid') });
    }
  }
});
