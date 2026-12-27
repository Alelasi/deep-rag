/* routing.js - D3.js 动态工具路由示意（低饱和哑光工程图） */

document.addEventListener('DOMContentLoaded', () => {
  const container = document.getElementById('routing-graph');
  if (!container || !window.d3) return;

  const width = Math.max(container.clientWidth || 860, 640);
  const height = 390;

  const svg = d3.select('#routing-graph')
    .append('svg')
    .attr('viewBox', `0 0 ${width} ${height}`)
    .attr('preserveAspectRatio', 'xMidYMid meet')
    .attr('width', '100%')
    .attr('height', height);

  const palette = {
    accent: '#1a4d5c',
    accentSoft: '#e9f1f3',
    ok: '#215a42',
    okSoft: '#edf3f0',
    ink: '#141920',
    secondary: '#48525e',
    muted: '#b5bdc7',
    surface: '#ffffff',
    surfaceSubtle: '#f3f4f6',
    border: '#c3c9d1',
  };

  const nodes = [
    { id: 'router', label: 'Agent Router', sub: '意图与策略分发', type: 'router', x: width / 2, y: 62, w: 168, h: 52 },
    { id: 'exact', label: 'Exact Match', sub: '版本号 / 专名编号', type: 'tool', x: width * 0.14, y: 205, w: 142, h: 56 },
    { id: 'vector', label: 'Vector Search', sub: '语义向量召回', type: 'tool', x: width * 0.38, y: 205, w: 142, h: 56 },
    { id: 'graph', label: 'Graph Search', sub: '依赖 / 对比关系', type: 'tool', x: width * 0.62, y: 205, w: 142, h: 56 },
    { id: 'web', label: 'Web Search', sub: '实时信息兜底', type: 'tool', x: width * 0.86, y: 205, w: 142, h: 56 },
    { id: 'aggregate', label: 'Result Aggregation', sub: 'RRF 融合与引用归并', type: 'aggregate', x: width / 2, y: 336, w: 186, h: 52 },
  ];

  const nodeById = Object.fromEntries(nodes.map(n => [n.id, n]));

  const links = [
    { source: 'router', target: 'exact', dir: 'down' },
    { source: 'router', target: 'vector', dir: 'down' },
    { source: 'router', target: 'graph', dir: 'down' },
    { source: 'router', target: 'web', dir: 'down' },
    { source: 'exact', target: 'aggregate', dir: 'merge' },
    { source: 'vector', target: 'aggregate', dir: 'merge' },
    { source: 'graph', target: 'aggregate', dir: 'merge' },
    { source: 'web', target: 'aggregate', dir: 'merge' },
  ];

  const scenarios = {
    concept: { tools: ['vector'] },
    version: { tools: ['exact', 'web'] },
    compare: { tools: ['vector', 'graph'] },
    complex: { tools: ['vector', 'web', 'graph'] },
  };

  function linkPath(d) {
    const s = nodeById[d.source];
    const t = nodeById[d.target];
    const x1 = s.x;
    const y1 = s.y + s.h / 2;
    const x2 = t.x;
    const y2 = t.y - t.h / 2;
    const midY = (y1 + y2) / 2;
    return `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`;
  }

  const linkElements = svg.append('g')
    .selectAll('path')
    .data(links)
    .enter()
    .append('path')
    .attr('d', linkPath)
    .attr('fill', 'none')
    .attr('stroke', palette.muted)
    .attr('stroke-width', 1.5)
    .attr('stroke-dasharray', '4 4');

  const nodeElements = svg.append('g')
    .selectAll('g.node')
    .data(nodes)
    .enter()
    .append('g')
    .attr('class', 'node')
    .attr('transform', d => `translate(${d.x - d.w / 2}, ${d.y - d.h / 2})`);

  nodeElements.append('rect')
    .attr('width', d => d.w)
    .attr('height', d => d.h)
    .attr('rx', 6)
    .attr('ry', 6)
    .attr('fill', d => d.type === 'router' ? palette.accentSoft : d.type === 'aggregate' ? palette.okSoft : palette.surface)
    .attr('stroke', d => d.type === 'router' ? palette.accent : d.type === 'aggregate' ? palette.ok : palette.border)
    .attr('stroke-width', 1.5);

  nodeElements.append('text')
    .attr('x', d => d.w / 2)
    .attr('y', d => d.h / 2 - 5)
    .attr('text-anchor', 'middle')
    .attr('fill', palette.ink)
    .attr('font-size', '12.5px')
    .attr('font-weight', '600')
    .attr('font-family', 'Inter, Noto Sans SC, sans-serif')
    .text(d => d.label);

  nodeElements.append('text')
    .attr('x', d => d.w / 2)
    .attr('y', d => d.h / 2 + 12)
    .attr('text-anchor', 'middle')
    .attr('fill', palette.secondary)
    .attr('font-size', '11px')
    .attr('font-family', 'Inter, Noto Sans SC, sans-serif')
    .text(d => d.sub);

  function highlightRoute(key) {
    const scenario = scenarios[key];
    if (!scenario) return;

    linkElements
      .attr('stroke', palette.muted)
      .attr('stroke-width', 1.25)
      .attr('stroke-dasharray', '4 4')
      .attr('opacity', 0.45);

    nodeElements.filter(d => d.type === 'tool')
      .select('rect')
      .attr('fill', palette.surfaceSubtle)
      .attr('stroke', palette.border)
      .attr('stroke-width', 1.25);

    nodeElements.filter(d => d.type === 'tool')
      .selectAll('text')
      .attr('opacity', 0.55);

    scenario.tools.forEach(toolId => {
      linkElements
        .filter(d => d.source === 'router' && d.target === toolId)
        .attr('stroke', palette.accent)
        .attr('stroke-width', 2.2)
        .attr('stroke-dasharray', 'none')
        .attr('opacity', 1);

      linkElements
        .filter(d => d.source === toolId && d.target === 'aggregate')
        .attr('stroke', palette.ok)
        .attr('stroke-width', 2.2)
        .attr('stroke-dasharray', 'none')
        .attr('opacity', 1);

      nodeElements
        .filter(d => d.id === toolId)
        .select('rect')
        .attr('fill', palette.accentSoft)
        .attr('stroke', palette.accent)
        .attr('stroke-width', 1.8);

      nodeElements
        .filter(d => d.id === toolId)
        .selectAll('text')
        .attr('opacity', 1);
    });
  }

  document.querySelectorAll('.routing-btn').forEach(btn => {
    btn.addEventListener('click', () => {
      document.querySelectorAll('.routing-btn').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      highlightRoute(btn.dataset.scenario);
    });
  });

  highlightRoute('concept');
});
