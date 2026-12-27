/* routing.js - HTML 真磨砂玻璃节点 + 精确 DOM 锚点 SVG 清晰连线（支持双主题、Resize 自适应与克制 3D 景深） */

document.addEventListener('DOMContentLoaded', () => {
  const container = document.getElementById('routing-graph');
  if (!container) return;

  const SVG_NS = 'http://www.w3.org/2000/svg';

  const toolsMeta = [
    { id: 'exact', label: 'Exact Match', sub: '版本号 / 专名编号', tag: '精确' },
    { id: 'vector', label: 'Vector Search', sub: 'Qdrant 语义召回', tag: '向量' },
    { id: 'graph', label: 'Graph Search', sub: '依赖 / 对比关系', tag: '图谱' },
    { id: 'web', label: 'Web Search', sub: '实时信息兜底', tag: '联网' },
  ];

  const scenarios = {
    concept: { tools: ['vector'], note: '单概念定义查询 → 仅启用 Qdrant 语义召回，控制延迟与成本。' },
    version: { tools: ['exact', 'web'], note: '版本变更与实时缺陷 → 精确匹配版本号 + 联网兜底补齐最新 Issue。' },
    compare: { tools: ['vector', 'graph'], note: '方案与组件对比 → 语义向量召回正文 + 图关系串联依赖与差异。' },
    complex: { tools: ['vector', 'graph', 'web'], note: '复杂多跳排查 → 三路并行召回后再做 RRF 融合与冲突检查。' },
  };

  // 构建分层 HTML 舞台（底层干净细网格 + 均匀折射光带 → 中间 SVG 锐利连线 → 上层真磨砂玻璃节点）
  container.innerHTML = `
    <div class="route-viewport" id="route-viewport">
      <div class="route-stage" id="route-stage">
        <div class="route-backdrop" aria-hidden="true"></div>
        <svg class="route-wires" id="route-wires" aria-hidden="true"></svg>

        <div class="route-row route-row-top">
          <div class="route-card route-card-router is-elevated" data-node="router">
            <span class="route-port route-port-bottom" aria-hidden="true"></span>
            <div class="route-card-head">
              <span class="route-indicator" aria-hidden="true"></span>
              <span class="route-card-title">Agent Router</span>
            </div>
            <div class="route-card-sub">意图识别与策略分发</div>
          </div>
        </div>

        <div class="route-row route-row-mid">
          ${toolsMeta.map(t => `
            <button type="button" class="route-card route-card-tool" data-node="${t.id}" aria-pressed="false">
              <span class="route-port route-port-top" aria-hidden="true"></span>
              <span class="route-port route-port-bottom" aria-hidden="true"></span>
              <div class="route-card-head">
                <span class="route-indicator" aria-hidden="true"></span>
                <span class="route-card-title">${t.label}</span>
              </div>
              <div class="route-card-sub">${t.sub}</div>
            </button>
          `).join('')}
        </div>

        <div class="route-row route-row-bottom">
          <div class="route-card route-card-agg is-elevated" data-node="aggregate">
            <span class="route-port route-port-top" aria-hidden="true"></span>
            <div class="route-card-head">
              <span class="route-indicator" aria-hidden="true"></span>
              <span class="route-card-title">Result Aggregation</span>
            </div>
            <div class="route-card-sub">RRF 融合与引用归并</div>
          </div>
        </div>
      </div>
    </div>
  `;

  const stage = document.getElementById('route-stage');
  const wiresSvg = document.getElementById('route-wires');
  const viewport = document.getElementById('route-viewport');
  const noteEl = document.getElementById('routing-note');

  const connections = [
    ...toolsMeta.map(t => ({ id: `r-${t.id}`, from: 'router', to: t.id, kind: 'down' })),
    ...toolsMeta.map(t => ({ id: `${t.id}-a`, from: t.id, to: 'aggregate', kind: 'merge' })),
  ];

  function svgEl(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, String(v)));
    if (parent) parent.appendChild(node);
    return node;
  }

  let activeTools = new Set(scenarios.concept.tools);

  // 根据真实 DOM 位置绘制锐利矢量连线（无模糊光晕，双层线：底轨 + 流动脉冲）
  function drawWires() {
    if (!stage || !wiresSvg) return;
    const stageRect = stage.getBoundingClientRect();
    const w = Math.max(1, stage.offsetWidth);
    const h = Math.max(1, stage.offsetHeight);

    wiresSvg.setAttribute('viewBox', `0 0 ${w} ${h}`);
    wiresSvg.setAttribute('width', String(w));
    wiresSvg.setAttribute('height', String(h));
    wiresSvg.innerHTML = '';

    const defs = svgEl('defs', {}, wiresSvg);
    const makeArrow = (id, cls) => {
      const m = svgEl('marker', {
        id,
        viewBox: '0 0 10 10',
        refX: '7',
        refY: '5',
        markerWidth: '6.5',
        markerHeight: '6.5',
        orient: 'auto-start-reverse',
      }, defs);
      svgEl('path', { d: 'M 1.5 1.5 L 8.5 5 L 1.5 8.5 z', class: cls }, m);
    };
    makeArrow('arrow-idle', 'wire-arrow-idle');
    makeArrow('arrow-down', 'wire-arrow-down');
    makeArrow('arrow-merge', 'wire-arrow-merge');

    // 以 offsetLeft/offsetTop 递归计算（避免受父容器 3D transform 透视误差影响）
    function getBox(nodeId) {
      const card = stage.querySelector(`[data-node="${nodeId}"]`);
      if (!card) return null;
      let left = 0;
      let top = 0;
      let cur = card;
      while (cur && cur !== stage) {
        left += cur.offsetLeft;
        top += cur.offsetTop;
        cur = cur.offsetParent;
      }
      return {
        x: left,
        y: top,
        w: card.offsetWidth,
        h: card.offsetHeight,
      };
    }

    const inactiveLayer = svgEl('g', {}, wiresSvg);
    const activeLayer = svgEl('g', {}, wiresSvg);

    // 额外校验 stageRect 非零避免隐藏态绘制异常
    if (stageRect.width < 10) return;

    connections.forEach(conn => {
      const fromBox = getBox(conn.from);
      const toBox = getBox(conn.to);
      if (!fromBox || !toBox) return;

      const x1 = fromBox.x + fromBox.w / 2;
      const y1 = fromBox.y + fromBox.h + 4;
      const x2 = toBox.x + toBox.w / 2;
      const y2 = toBox.y - 6;
      const dy = Math.max(22, (y2 - y1) * 0.56);
      const d = `M ${x1.toFixed(1)} ${y1.toFixed(1)} C ${x1.toFixed(1)} ${(y1 + dy).toFixed(1)}, ${x2.toFixed(1)} ${(y2 - dy).toFixed(1)}, ${x2.toFixed(1)} ${y2.toFixed(1)}`;

      const isActive =
        (conn.kind === 'down' && activeTools.has(conn.to)) ||
        (conn.kind === 'merge' && activeTools.has(conn.from));

      if (!isActive) {
        svgEl('path', {
          d,
          class: 'wire-path wire-idle',
          'marker-end': 'url(#arrow-idle)',
        }, inactiveLayer);
      } else {
        const cls = conn.kind === 'down' ? 'wire-active-down' : 'wire-active-merge';
        const marker = conn.kind === 'down' ? 'url(#arrow-down)' : 'url(#arrow-merge)';
        // 清晰实线主轨迹
        svgEl('path', {
          d,
          class: `wire-path ${cls}`,
          'marker-end': marker,
        }, activeLayer);
        // 极细流动高光脉冲（CSS 动画，遵守 prefers-reduced-motion）
        svgEl('path', {
          d,
          class: `wire-pulse ${conn.kind === 'down' ? 'pulse-down' : 'pulse-merge'}`,
        }, activeLayer);
      }
    });
  }

  function applyState(tools, noteText) {
    activeTools = new Set(tools);
    stage.querySelectorAll('.route-card-tool').forEach(btn => {
      const active = activeTools.has(btn.dataset.node);
      btn.classList.toggle('is-active', active);
      btn.setAttribute('aria-pressed', active ? 'true' : 'false');
    });
    if (noteEl && noteText) noteEl.textContent = noteText;
    drawWires();
  }

  function setScenario(key) {
    const sc = scenarios[key];
    if (!sc) return;
    document.querySelectorAll('.routing-btn').forEach(b => {
      b.classList.toggle('active', b.dataset.scenario === key);
    });
    applyState(sc.tools, sc.note);
  }

  // 场景按钮联动
  document.querySelectorAll('.routing-btn').forEach(btn => {
    btn.addEventListener('click', () => setScenario(btn.dataset.scenario));
  });

  // 直接点击玻璃工具节点也可独立切换该路
  stage.querySelectorAll('.route-card-tool').forEach(btn => {
    btn.addEventListener('click', () => {
      const id = btn.dataset.node;
      const next = new Set(activeTools);
      if (next.has(id) && next.size > 1) {
        next.delete(id);
      } else {
        next.add(id);
      }
      document.querySelectorAll('.routing-btn').forEach(b => b.classList.remove('active'));
      const names = toolsMeta.filter(t => next.has(t.id)).map(t => t.label).join(' + ');
      applyState([...next], `自定义组合：已启用 ${names}（点击节点可继续增减，或切上方预设场景）。`);
    });
  });

  // 桌面端极轻微 3D 景深联动（展示悬浮层级差，零眩晕）
  const canHover = window.matchMedia('(hover: hover) and (pointer: fine)').matches;
  const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
  if (canHover && !reduceMotion && viewport && stage) {
    let rafId = null;
    let pending = null;

    viewport.addEventListener('pointermove', (e) => {
      if (e.pointerType && e.pointerType !== 'mouse') return;
      const r = viewport.getBoundingClientRect();
      if (!r.width || !r.height) return;
      const nx = ((e.clientX - r.left) / r.width - 0.5) * 2;
      const ny = ((e.clientY - r.top) / r.height - 0.5) * 2;
      pending = { rx: (-ny * 2.4).toFixed(2), ry: (nx * 2.8).toFixed(2) };
      if (!rafId) {
        rafId = requestAnimationFrame(() => {
          rafId = null;
          if (!pending) return;
          stage.style.setProperty('--stage-rx', `${pending.rx}deg`);
          stage.style.setProperty('--stage-ry', `${pending.ry}deg`);
          pending = null;
        });
      }
    });

    viewport.addEventListener('pointerleave', () => {
      pending = null;
      if (rafId) {
        cancelAnimationFrame(rafId);
        rafId = null;
      }
      stage.style.setProperty('--stage-rx', '0deg');
      stage.style.setProperty('--stage-ry', '0deg');
    });
  }

  // 容器尺寸变化时重算连线
  if (window.ResizeObserver) {
    const ro = new ResizeObserver(() => drawWires());
    ro.observe(stage);
  } else {
    window.addEventListener('resize', drawWires, { passive: true });
  }

  window.addEventListener('deeprag:themechange', () => drawWires());

  setScenario('concept');
  // 等字体渲染完再校一次锚点坐标
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(drawWires).catch(() => {});
  }
});
