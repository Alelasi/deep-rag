/* charts.js - 原生 SVG 低饱和统计图（零 CDN 依赖，响应深浅主题即时切换）
 * 诚实评测设计：
 *   - 主图改用「哑铃范围图 + 95% Wilson 置信区间误差线」（借鉴 Inspect Viz / Langfuse #22212）
 *   - 明确并列展示：裸跑基线 / 最近重跑 / 历史单次最好，避免单根高柱误导
 *   - 非默认备份集（39 题 97.4%）与小样本存档（5 题 RAGAS）降权移入默认折叠区（借鉴 HF Leaderboard）
 */

document.addEventListener('DOMContentLoaded', () => {
  const SVG_NS = 'http://www.w3.org/2000/svg';

  function svgEl(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([k, v]) => node.setAttribute(k, String(v)));
    if (parent) parent.appendChild(node);
    return node;
  }

  function escHtml(v) {
    return String(v ?? '').replace(/[&<>"']/g, ch => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
  }

  function svgText(text, attrs, parent) {
    const t = svgEl('text', attrs, parent);
    t.textContent = text;
    return t;
  }

  function getPalette() {
    const isLight = document.documentElement.getAttribute('data-theme') !== 'dark';
    return isLight
      ? {
          latest: '#186a76',
          best: '#7a5c32',
          baseline: '#864549',
          alt: '#5d7184',
          rangeLine: 'rgba(18, 42, 62, 0.22)',
          ciStroke: 'rgba(24, 106, 118, 0.55)',
          vdbColors: ['#186a76', '#276951', '#6e8394'],
          scaleColors: ['#186a76', '#2e7282', '#477b8f', '#608094', '#7b90a1'],
          radarStroke: '#186a76',
          radarFill: 'rgba(24, 106, 118, 0.14)',
          pointStroke: '#ffffff'
        }
      : {
          latest: '#4ec4cf',
          best: '#c7a675',
          baseline: '#c78387',
          alt: '#8ea0b2',
          rangeLine: 'rgba(255, 255, 255, 0.22)',
          ciStroke: 'rgba(78, 196, 207, 0.62)',
          vdbColors: ['#4ec4cf', '#59b389', '#7f93a8'],
          scaleColors: ['#4ec4cf', '#49a8be', '#5c91ae', '#728aa4', '#8697aa'],
          radarStroke: '#4ec4cf',
          radarFill: 'rgba(78, 196, 207, 0.18)',
          pointStroke: '#131b24'
        };
  }

  // 全局单一悬浮 Tooltip，避免每个点位创建重复 DOM
  let tooltip = document.getElementById('chart-tooltip');
  if (!tooltip) {
    tooltip = document.createElement('div');
    tooltip.id = 'chart-tooltip';
    tooltip.className = 'chart-tooltip';
    tooltip.setAttribute('role', 'tooltip');
    tooltip.hidden = true;
    document.body.appendChild(tooltip);
  }

  function showTip(e, html) {
    tooltip.innerHTML = html;
    tooltip.hidden = false;
    positionTip(e);
  }

  function positionTip(e) {
    if (tooltip.hidden) return;
    const pad = 12;
    const clientX = e.clientX != null ? e.clientX : (e.touches && e.touches[0] ? e.touches[0].clientX : 0);
    const clientY = e.clientY != null ? e.clientY : (e.touches && e.touches[0] ? e.touches[0].clientY : 0);
    const rect = tooltip.getBoundingClientRect();
    let left = clientX + 14;
    let top = clientY - rect.height - 12;
    if (left + rect.width > window.innerWidth - pad) {
      left = Math.max(pad, clientX - rect.width - 14);
    }
    if (top < pad) {
      top = Math.min(window.innerHeight - rect.height - pad, clientY + 18);
    }
    tooltip.style.left = `${left}px`;
    tooltip.style.top = `${top}px`;
  }

  function hideTip() {
    tooltip.hidden = true;
  }

  let cachedData = null;

  function renderAll() {
    if (!cachedData) return;
    const { metrics, vectorDb } = cachedData;
    const pal = getPalette();

    renderHonestDumbbell(
      document.getElementById('svg-retrieval'),
      metrics.evaluation_results.data,
      pal
    );
    renderArchiveTable(
      document.getElementById('archive-eval-list'),
      metrics.evaluation_results.non_default_archive || []
    );
    renderLogBars(
      document.getElementById('svg-vectordb'),
      vectorDb.databases
        .filter(d => d.index_speed > 0)
        .map(d => ({
          label: d.name,
          value: d.index_speed,
          valText: `${(d.index_speed >= 1000 ? (d.index_speed / 1000).toFixed(d.index_speed >= 100000 ? 0 : 1) + 'K' : d.index_speed)} /s`,
          title: `${d.name}: ${d.index_speed.toLocaleString()} docs/s`
        })),
      pal.vdbColors
    );
    renderLogBars(
      document.getElementById('svg-scale'),
      metrics.engineering_scale.data.map(d => ({
        label: d.name.replace('（不含 __init__）', ''),
        value: d.value,
        valText: `${d.value.toLocaleString()} ${d.unit}`,
        title: `${d.name}: ${d.value.toLocaleString()} ${d.unit}`
      })),
      pal.scaleColors
    );
    renderRadar(document.getElementById('svg-ragas'), metrics.ragas_scores.data, pal);
  }

  function loadData() {
    const fallback = window.DEEPRAG_FALLBACK_DATA || null;
    if (window.location.protocol === 'file:' && fallback) {
      return Promise.resolve([fallback.metrics, fallback.vectorDb]);
    }
    return Promise.all([
      fetch('assets/data/metrics.json', { cache: 'no-cache' }).then(r => {
        if (!r.ok) throw new Error('metrics.json ' + r.status);
        return r.json();
      }),
      fetch('assets/data/vector-db.json', { cache: 'no-cache' }).then(r => {
        if (!r.ok) throw new Error('vector-db.json ' + r.status);
        return r.json();
      })
    ]).catch(err => {
      if (fallback) return [fallback.metrics, fallback.vectorDb];
      throw err;
    });
  }

  loadData().then(([metrics, vectorDb]) => {
    cachedData = { metrics, vectorDb };
    renderAll();
  }).catch(err => console.error('数据加载失败:', err));

  window.addEventListener('deeprag:themechange', renderAll);

  // 哑铃范围图 + 95% Wilson 置信区间误差线（按题集独立成行，不做跨集相减）
  function renderHonestDumbbell(container, suites, pal) {
    if (!container || !suites || !suites.length) return;
    const rowH = 66;
    const w = 680;
    const pad = { top: 24, right: 34, bottom: 32, left: 168 };
    const h = pad.top + suites.length * rowH + pad.bottom;
    const plotW = w - pad.left - pad.right;
    const xOf = pct => pad.left + (Math.max(0, Math.min(100, pct)) / 100) * plotW;

    const svg = svgEl('svg', {
      viewBox: `0 0 ${w} ${h}`,
      width: '100%',
      role: 'img',
      'aria-label': '各题集诚实评测哑铃范围图，含 95% Wilson 置信区间'
    });

    // 纵网格与百分比刻度
    [0, 25, 50, 75, 100].forEach(tick => {
      const x = xOf(tick);
      svgEl('line', {
        x1: x, x2: x, y1: pad.top - 4, y2: h - pad.bottom,
        class: 'chart-grid-line'
      }, svg);
      svgText(`${tick}%`, {
        x, y: h - pad.bottom + 18,
        'text-anchor': 'middle',
        class: 'chart-tick-text'
      }, svg);
    });

    suites.forEach((s, idx) => {
      const cy = pad.top + idx * rowH + rowH * 0.5;
      const g = svgEl('g', {}, svg);

      // 行间极轻分隔
      if (idx > 0) {
        svgEl('line', {
          x1: 8, x2: w - pad.right, y1: pad.top + idx * rowH, y2: pad.top + idx * rowH,
          class: 'chart-grid-line', 'stroke-dasharray': '2 3'
        }, g);
      }

      // 左侧题集名 + 样本量 + 口径
      svgText(s.name, {
        x: pad.left - 14, y: cy - 4,
        'text-anchor': 'end',
        class: 'chart-label-text'
      }, g);
      svgText(`n=${s.n} · ${s.eval_method_label || '离线'}`, {
        x: pad.left - 14, y: cy + 12,
        'text-anchor': 'end',
        class: 'chart-tick-text'
      }, g);

      const points = [];
      if (s.baseline) points.push({ ...s.baseline, kind: 'baseline', color: pal.baseline });
      (s.markers || []).forEach(m => points.push({ ...m, kind: 'alt', color: pal.alt }));
      if (s.latest) points.push({ ...s.latest, kind: 'latest', color: pal.latest });
      if (s.best) points.push({ ...s.best, kind: 'best', color: pal.best });

      const rates = points.map(p => p.rate);
      const minR = Math.min(...rates);
      const maxR = Math.max(...rates);

      // 底轨
      svgEl('line', {
        x1: xOf(0), x2: xOf(100), y1: cy, y2: cy,
        stroke: 'var(--chart-bar-track)', 'stroke-width': 2, 'stroke-linecap': 'round'
      }, g);

      // 区间连线（从最低实测点连到最高实测点）
      svgEl('line', {
        x1: xOf(minR), x2: xOf(maxR), y1: cy, y2: cy,
        stroke: pal.rangeLine, 'stroke-width': 4, 'stroke-linecap': 'round'
      }, g);

      // latest 的 95% Wilson 置信区间误差棒（核心视觉锚点）
      if (s.latest && Array.isArray(s.latest.ci95) && s.latest.ci95.length === 2) {
        const [lo, hi] = s.latest.ci95;
        const x1 = xOf(lo);
        const x2 = xOf(hi);
        svgEl('line', {
          x1, x2, y1: cy - 11, y2: cy - 11,
          stroke: pal.ciStroke, 'stroke-width': 1.8
        }, g);
        svgEl('line', { x1, x2: x1, y1: cy - 14.5, y2: cy - 7.5, stroke: pal.ciStroke, 'stroke-width': 1.6 }, g);
        svgEl('line', { x1: x2, x2, y1: cy - 14.5, y2: cy - 7.5, stroke: pal.ciStroke, 'stroke-width': 1.6 }, g);
        svgText(`CI95 ${lo.toFixed(0)}–${hi.toFixed(0)}%`, {
          x: (x1 + x2) / 2, y: cy - 17,
          'text-anchor': 'middle',
          class: 'chart-tick-text',
          style: 'font-size:9px;'
        }, g);
      }

      // 依次画点（辅助点底层，latest/best 顶层）
      const drawOrder = ['alt', 'baseline', 'best', 'latest'];
      drawOrder.forEach(kind => {
        points.filter(p => p.kind === kind).forEach(pt => {
          const cx = xOf(pt.rate);
          const r = kind === 'latest' ? 6.5 : kind === 'best' ? 5.5 : kind === 'baseline' ? 4.8 : 4;
          const hit = svgEl('circle', {
            cx, cy, r: r + 5,
            fill: 'transparent',
            tabindex: 0,
            style: 'cursor:pointer;',
            'aria-label': `${s.name} ${pt.label} ${pt.passed}/${s.n} ${pt.rate}%`
          }, g);

          svgEl('circle', {
            cx, cy, r,
            fill: kind === 'best' ? pal.pointStroke : pt.color,
            stroke: kind === 'best' ? pt.color : pal.pointStroke,
            'stroke-width': kind === 'best' ? 2.4 : 1.6,
            style: 'pointer-events:none;'
          }, g);

          // 关键端点文字标注（避开拥挤）
          if (kind === 'latest') {
            svgText(`${pt.rate.toFixed(0)}%`, {
              x: cx, y: cy + 20,
              'text-anchor': 'middle',
              class: 'chart-val-text',
              style: 'font-size:10.5px;fill:' + pal.latest + ';'
            }, g);
          } else if (kind === 'best' && (!s.latest || Math.abs(pt.rate - s.latest.rate) >= 12)) {
            svgText(`${pt.rate.toFixed(0)}%`, {
              x: cx, y: cy + 20,
              'text-anchor': 'middle',
              class: 'chart-tick-text',
              style: 'font-size:9.5px;fill:' + pal.best + ';'
            }, g);
          } else if (kind === 'baseline' && (!s.latest || Math.abs(pt.rate - s.latest.rate) >= 16)) {
            svgText(`${pt.rate.toFixed(0)}%`, {
              x: cx, y: cy + 20,
              'text-anchor': 'middle',
              class: 'chart-tick-text',
              style: 'font-size:9.5px;fill:' + pal.baseline + ';'
            }, g);
          }

          const tipHtml =
            `<strong>${escHtml(s.name)}</strong><br>` +
            `<span>${escHtml(pt.label)}：<b>${escHtml(pt.passed)}/${escHtml(s.n)}（${pt.rate.toFixed(1)}%）</b></span>` +
            (pt.ci95 ? `<br><span>95% Wilson CI：[${escHtml(pt.ci95[0])}%, ${escHtml(pt.ci95[1])}%]</span>` : '') +
            `<br><span class="tip-meta">${escHtml(pt.date || '')} · ${escHtml(pt.source || '')}</span>`;

          hit.addEventListener('pointerenter', ev => showTip(ev, tipHtml));
          hit.addEventListener('pointermove', positionTip);
          hit.addEventListener('pointerleave', hideTip);
          hit.addEventListener('focus', ev => {
            const box = hit.getBoundingClientRect();
            showTip({ clientX: box.left + box.width / 2, clientY: box.top }, tipHtml);
          });
          hit.addEventListener('blur', hideTip);
        });
      });

      // 右侧显示相对最好回落差值（仅同集内部比较）
      if (typeof s.delta_from_best_pp === 'number' && s.delta_from_best_pp < 0 && s.id === 'e2e_20') {
        svgText(`-${Math.abs(s.delta_from_best_pp).toFixed(0)}pp`, {
          x: w - pad.right + 28, y: cy + 4,
          'text-anchor': 'end',
          class: 'chart-tick-text',
          style: 'font-size:9.5px;fill:' + pal.baseline + ';'
        }, g);
      }
    });

    container.replaceChildren(svg);
  }

  function renderArchiveTable(container, items) {
    if (!container || !items.length) return;
    container.innerHTML = items.map(item => `
      <div class="archive-eval-item">
        <div class="archive-eval-head">
          <strong>${escHtml(item.name)}</strong>
          <span class="archive-badge">${escHtml(item.badge)}</span>
          <span class="archive-score">${escHtml(item.passed)}/${escHtml(item.n)}（${item.rate.toFixed(1)}%）<small>CI95 ${escHtml(item.ci95[0])}–${escHtml(item.ci95[1])}%</small></span>
        </div>
        <p>${escHtml(item.note)}</p>
        <div class="archive-meta">${escHtml(item.date)} · ${escHtml(item.source)}</div>
      </div>
    `).join('');
  }

  function renderLogBars(container, data, colors) {
    if (!container || !data || !data.length) return;
    const rowH = 34;
    const w = 500;
    const pad = { top: 10, right: 88, bottom: 10, left: 122 };
    const h = pad.top + data.length * rowH + pad.bottom;
    const plotW = w - pad.left - pad.right;

    const values = data.map(d => Math.log10(Math.max(d.value, 1)));
    const maxLog = Math.max(...values, 1);

    const svg = svgEl('svg', { viewBox: `0 0 ${w} ${h}`, width: '100%', role: 'img', 'aria-label': '对数横向对比图' });

    data.forEach((d, i) => {
      const cy = pad.top + i * rowH + rowH * 0.5;
      const barH = 14;
      const ratio = Math.max(0.06, Math.log10(Math.max(d.value, 1)) / maxLog);
      const bw = ratio * plotW;

      svgText(d.label, {
        x: pad.left - 10, y: cy + 4, 'text-anchor': 'end',
        class: 'chart-label-text'
      }, svg);

      svgEl('rect', {
        x: pad.left, y: cy - barH / 2, width: plotW, height: barH,
        rx: 4, fill: 'var(--chart-bar-track)'
      }, svg);

      const bar = svgEl('rect', {
        x: pad.left, y: cy - barH / 2, width: bw, height: barH,
        rx: 4, fill: colors[i % colors.length], fillOpacity: '0.9'
      }, svg);
      svgEl('title', {}, bar).textContent = d.title;

      svgText(d.valText, {
        x: pad.left + bw + 8, y: cy + 4,
        class: 'chart-val-text'
      }, svg);
    });

    container.replaceChildren(svg);
  }

  function renderRadar(container, data, pal) {
    if (!container || !data || !data.length) return;
    const w = 500;
    const h = 212;
    const cx = w / 2;
    const cy = h / 2 + 2;
    const r = 68;
    const n = data.length;

    const svg = svgEl('svg', { viewBox: `0 0 ${w} ${h}`, width: '100%', role: 'img', 'aria-label': '历史 5 题 RAGAS 样例雷达图' });

    const pointAt = (idx, ratio) => {
      const angle = (Math.PI * 2 * idx) / n - Math.PI / 2;
      return [cx + Math.cos(angle) * r * ratio, cy + Math.sin(angle) * r * ratio];
    };

    [0.25, 0.5, 0.75, 1].forEach(level => {
      const pts = data.map((_, i) => pointAt(i, level).join(',')).join(' ');
      svgEl('polygon', {
        points: pts, fill: 'none', stroke: 'var(--chart-ring)', 'stroke-width': 1
      }, svg);
    });

    data.forEach((d, i) => {
      const [ax, ay] = pointAt(i, 1);
      svgEl('line', {
        x1: cx, y1: cy, x2: ax, y2: ay, stroke: 'var(--chart-grid)', 'stroke-width': 1
      }, svg);

      const [lx, ly] = pointAt(i, 1.32);
      const anchor = Math.abs(lx - cx) < 12 ? 'middle' : (lx > cx ? 'start' : 'end');
      svgText(`${d.metric} (${d.score.toFixed(2)})`, {
        x: lx, y: ly + 4, 'text-anchor': anchor,
        class: 'chart-label-text'
      }, svg);
    });

    const polyPts = data.map((d, i) => pointAt(i, Math.max(0, Math.min(1, d.score))).join(',')).join(' ');
    svgEl('polygon', {
      points: polyPts, fill: pal.radarFill, stroke: pal.radarStroke, 'stroke-width': 2
    }, svg);

    data.forEach((d, i) => {
      const [px, py] = pointAt(i, Math.max(0, Math.min(1, d.score)));
      const dot = svgEl('circle', {
        cx: px, cy: py, r: 4, fill: pal.radarStroke, stroke: pal.pointStroke, 'stroke-width': 1.5
      }, svg);
      svgEl('title', {}, dot).textContent = `${d.metric}: ${d.score.toFixed(3)}`;
    });

    container.replaceChildren(svg);
  }
});
