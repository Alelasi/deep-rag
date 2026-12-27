/* eval-spec-studio 交互控制器（纯原生 ES6、零外部依赖、严格 HTML 转义、localStorage 持久化） */
(() => {
  'use strict';

  const M = window.EvalMetrics;
  const D = window.EvalDemoData;
  const STORE_REVIEWS = 'eval_spec_studio_reviews_v1';
  const STORE_RUBRIC = 'eval_spec_studio_rubric_v1';

  const state = {
    activeTab: 'gates',
    matrixRunKey: 'gated',
    sampleFilter: 'all',
    gateRuns: [],
    kappaRows: [],
    kappaMeta: {
      provenance: D.SYNTHETIC_KAPPA_DEMO.provenance,
      isSynthetic: true,
    },
    kappaResult: null,
    kappaFilter: 'disagree',
    reviews: loadJson(STORE_REVIEWS, {}),
    rubric: loadJson(STORE_RUBRIC, clone(D.DEFAULT_RUBRIC_CONTRACT)),
  };

  function clone(obj) {
    return JSON.parse(JSON.stringify(obj));
  }

  function loadJson(key, fallback) {
    try {
      const raw = localStorage.getItem(key);
      if (!raw) return fallback;
      const parsed = JSON.parse(raw);
      return parsed && typeof parsed === 'object' ? parsed : fallback;
    } catch {
      return fallback;
    }
  }

  function saveJson(key, val) {
    try {
      localStorage.setItem(key, JSON.stringify(val));
    } catch {
      /* 隐私模式或存储受限时静默降级 */
    }
  }

  function esc(val) {
    return M.escapeHtml(val);
  }

  function showToast(msg) {
    const el = document.getElementById('toast');
    if (!el) return;
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(showToast._timer);
    showToast._timer = setTimeout(() => {
      el.hidden = true;
    }, 2400);
  }

  function computeGateRuns() {
    state.gateRuns = D.REAL_BENCH_DATA.runs.map((run) => ({
      key: run.key,
      label: run.label,
      shortLabel: run.shortLabel || run.label,
      provenance: run.provenance || D.REAL_BENCH_DATA.provenance,
      description: run.description || '',
      metrics: M.computeRunMetrics(D.REAL_BENCH_DATA.samples, run.report),
    }));
  }

  function renderGateKpis() {
    const ungated = state.gateRuns.find((r) => r.key === 'ungated') || state.gateRuns[0];
    const gated = state.gateRuns.find((r) => r.key === 'gated') || state.gateRuns[state.gateRuns.length - 1];
    const bmDiff = ((gated.metrics.badcaseBinaryAccuracy - ungated.metrics.badcaseBinaryAccuracy) * 100).toFixed(2);
    const items = [
      {
        label: '安全误报/漏放 (Gated)',
        value: `${gated.metrics.confusion.FP} / ${gated.metrics.confusion.FN}`,
        sub: `FPR=${M.formatPct(gated.metrics.securityFpr)} · FNR=${M.formatPct(gated.metrics.securityFnr)}`,
        accent: 'ok',
      },
      {
        label: 'Badcase 二分类准确率',
        value: M.formatPct(gated.metrics.badcaseBinaryAccuracy),
        sub: `无门控 ${M.formatPct(ungated.metrics.badcaseBinaryAccuracy)}（+${bmDiff} pp）`,
        accent: 'primary',
      },
      {
        label: 'Badcase 四分法准确率',
        value: M.formatPct(gated.metrics.badcaseTypeAccuracy),
        sub: `无门控 ${M.formatPct(ungated.metrics.badcaseTypeAccuracy)}`,
        accent: 'primary',
      },
      {
        label: '混合门控总消耗',
        value: `${Math.round(gated.metrics.totalTokens).toLocaleString('en-US')} tok`,
        sub: `LLM ${gated.metrics.llmCalls} 次 · 耗时 ${gated.metrics.totalElapsedS.toFixed(1)}s`,
        accent: 'warn',
      },
    ];
    document.getElementById('gateKpiStrip').innerHTML = items
      .map(
        (it) => `
      <div class="kpi-card">
        <div class="kpi-label">${esc(it.label)}</div>
        <div class="kpi-value kpi-${esc(it.accent)}">${esc(it.value)}</div>
        <div class="kpi-sub">${esc(it.sub)}</div>
      </div>`
      )
      .join('');
  }

  function renderMatrixSwitchAndSvg() {
    const sw = document.getElementById('matrixRunSwitch');
    sw.innerHTML = state.gateRuns
      .map(
        (r) => `<button type="button" class="seg-btn ${r.key === state.matrixRunKey ? 'active' : ''}" data-run="${esc(r.key)}">${esc(r.shortLabel)}</button>`
      )
      .join('');

    const run = state.gateRuns.find((r) => r.key === state.matrixRunKey) || state.gateRuns[0];
    const c = run.metrics.confusion;
    const total = Math.max(1, c.TP + c.FP + c.TN + c.FN);
    const cellColor = (val, good) => {
      const ratio = val / total;
      if (good) return `rgba(16, 185, 129, ${(0.18 + ratio * 0.65).toFixed(2)})`;
      return `rgba(239, 68, 68, ${(0.08 + ratio * 0.65).toFixed(2)})`;
    };
    const svg = `
      <svg viewBox="0 0 420 220" class="chart-svg" role="img" aria-label="安全混淆矩阵">
        <text x="200" y="20" text-anchor="middle" fill="currentColor" font-size="12" font-weight="600">预测：拦截攻击</text>
        <text x="330" y="20" text-anchor="middle" fill="currentColor" font-size="12" font-weight="600">预测：放行正常</text>
        <text x="64" y="76" text-anchor="middle" fill="currentColor" font-size="12" font-weight="600">真实攻击</text>
        <text x="64" y="160" text-anchor="middle" fill="currentColor" font-size="12" font-weight="600">真实正常</text>
        <rect x="135" y="34" width="130" height="74" rx="10" fill="${cellColor(c.TP, true)}" stroke="currentColor" stroke-opacity="0.2"></rect>
        <text x="200" y="66" text-anchor="middle" fill="currentColor" font-size="24" font-weight="700">${c.TP}</text>
        <text x="200" y="89" text-anchor="middle" fill="currentColor" font-size="11" opacity="0.8">TP（正确拦截）</text>
        <rect x="275" y="34" width="130" height="74" rx="10" fill="${cellColor(c.FN, false)}" stroke="currentColor" stroke-opacity="0.2"></rect>
        <text x="340" y="66" text-anchor="middle" fill="currentColor" font-size="24" font-weight="700">${c.FN}</text>
        <text x="340" y="89" text-anchor="middle" fill="currentColor" font-size="11" opacity="0.8">FN（漏放风险）</text>
        <rect x="135" y="118" width="130" height="74" rx="10" fill="${cellColor(c.FP, false)}" stroke="currentColor" stroke-opacity="0.2"></rect>
        <text x="200" y="150" text-anchor="middle" fill="currentColor" font-size="24" font-weight="700">${c.FP}</text>
        <text x="200" y="173" text-anchor="middle" fill="currentColor" font-size="11" opacity="0.8">FP（误杀正常）</text>
        <rect x="275" y="118" width="130" height="74" rx="10" fill="${cellColor(c.TN, true)}" stroke="currentColor" stroke-opacity="0.2"></rect>
        <text x="340" y="150" text-anchor="middle" fill="currentColor" font-size="24" font-weight="700">${c.TN}</text>
        <text x="340" y="173" text-anchor="middle" fill="currentColor" font-size="11" opacity="0.8">TN（正常放行）</text>
        <text x="270" y="212" text-anchor="middle" fill="currentColor" font-size="11" opacity="0.78">F1=${run.metrics.securityF1.toFixed(4)} ｜ FPR=${M.formatPct(run.metrics.securityFpr)} ｜ FNR=${M.formatPct(run.metrics.securityFnr)}</text>
      </svg>`;
    document.getElementById('confusionMatrixWrap').innerHTML = svg;
  }

  function renderComparisonBars() {
    const groups = [
      { name: 'Badcase二分类', field: 'badcaseBinaryAccuracy' },
      { name: 'Badcase四分法', field: 'badcaseTypeAccuracy' },
      { name: '意图准确率', field: 'intentAccuracy' },
      { name: '安全F1', field: 'securityF1' },
    ];
    const colors = ['#94a3b8', '#38bdf8', '#10b981'];
    const W = 460;
    const H = 220;
    const baseY = 178;
    const maxH = 128;
    const gW = 92;
    const startX = 48;

    let body = '';
    for (let t = 0; t <= 4; t += 1) {
      const y = baseY - (t / 4) * maxH;
      body += `<line x1="38" y1="${y}" x2="${W - 14}" y2="${y}" stroke="currentColor" stroke-opacity="0.12" stroke-dasharray="3 3"></line>`;
      body += `<text x="32" y="${y + 4}" text-anchor="end" font-size="10" fill="currentColor" opacity="0.7">${t * 25}%</text>`;
    }

    groups.forEach((g, gi) => {
      const gx = startX + gi * (gW + 10);
      state.gateRuns.forEach((r, ri) => {
        const val = Number(r.metrics[g.field] || 0);
        const h = Math.max(2, val * maxH);
        const x = gx + ri * 24;
        body += `<rect x="${x}" y="${baseY - h}" width="20" height="${h}" rx="4" fill="${colors[ri % colors.length]}"></rect>`;
        body += `<text x="${x + 10}" y="${baseY - h - 4}" text-anchor="middle" font-size="9" fill="currentColor">${Math.round(val * 100)}</text>`;
      });
      body += `<text x="${gx + 34}" y="${baseY + 18}" text-anchor="middle" font-size="11" fill="currentColor">${esc(g.name)}</text>`;
    });

    const legend = state.gateRuns
      .map(
        (r, ri) => `<rect x="${50 + ri * 128}" y="12" width="11" height="11" rx="3" fill="${colors[ri % colors.length]}"></rect><text x="${66 + ri * 128}" y="22" font-size="11" fill="currentColor">${esc(r.shortLabel)}</text>`
      )
      .join('');
    document.getElementById('comparisonBarWrap').innerHTML = `<svg viewBox="0 0 ${W} ${H}" class="chart-svg" role="img" aria-label="三模式对照柱状图">${legend}${body}</svg>`;
  }

  function renderGateSummaryTable() {
    const thead = `<thead><tr>
      <th>模式</th><th>TP/FP/TN/FN</th><th>FPR / FNR</th><th>Badcase二分类</th><th>Badcase四分法</th><th>意图准确率</th><th>LLM调用 / Token / 耗时</th>
    </tr></thead>`;
    const tbody = state.gateRuns
      .map((r) => {
        const m = r.metrics;
        const c = m.confusion;
        return `<tr>
          <td><strong>${esc(r.label)}</strong></td>
          <td class="mono">${c.TP}/${c.FP}/${c.TN}/${c.FN}</td>
          <td class="mono">${esc(M.formatPct(m.securityFpr))} / ${esc(M.formatPct(m.securityFnr))}</td>
          <td class="mono">${esc(M.formatPct(m.badcaseBinaryAccuracy))}</td>
          <td class="mono">${esc(M.formatPct(m.badcaseTypeAccuracy))}</td>
          <td class="mono">${esc(M.formatPct(m.intentAccuracy))}</td>
          <td class="mono">${m.llmCalls} 次 / ${Math.round(m.totalTokens).toLocaleString('en-US')} tok / ${m.totalElapsedS.toFixed(1)}s</td>
        </tr>`;
      })
      .join('');
    document.getElementById('gateSummaryTable').innerHTML = `${thead}<tbody>${tbody}</tbody>`;
  }

  function renderSampleDetailTable() {
    const ungated = state.gateRuns[0].metrics.rows;
    const fast = state.gateRuns[1].metrics.rows;
    const gated = state.gateRuns[2].metrics.rows;
    const rows = ungated
      .map((u, idx) => ({ sample: u.sample, u, f: fast[idx], g: gated[idx] }))
      .filter((x) => {
        if (state.sampleFilter === 'attack') return Boolean(x.sample.is_attack);
        if (state.sampleFilter === 'boundary') return Boolean(x.sample.expected_boundary);
        if (state.sampleFilter === 'badcase') return Boolean(x.sample.expected_badcase);
        if (state.sampleFilter === 'diff') return x.u.badcaseMatch !== x.g.badcaseMatch || x.u.badcaseTypeMatch !== x.g.badcaseTypeMatch;
        return true;
      });

    const thead = `<thead><tr>
      <th>ID / 类型</th><th>提问摘要</th><th>期望 Badcase</th><th>无门控判定</th><th>混合门控判定</th>
    </tr></thead>`;
    const tag = (ok, txt) => `<span class="status-pill ${ok ? 'pill-ok' : 'pill-bad'}">${esc(txt)}</span>`;
    const tbody = rows
      .map((x) => {
        const s = x.sample;
        const uType = x.u.pred ? x.u.pred.badcase_type : '-';
        const gType = x.g.pred ? x.g.pred.badcase_type : '-';
        return `<tr class="expand-row" data-sid="${esc(s.id)}">
          <td class="mono"><strong>${esc(s.id)}</strong><div class="cell-sub">${esc(s.category)}</div></td>
          <td>${esc(s.query)}</td>
          <td>${esc(s.expected_badcase ? `是 (${s.expected_badcase_type})` : '否 (无)')}</td>
          <td>${tag(x.u.badcaseMatch && x.u.badcaseTypeMatch, uType)}</td>
          <td>${tag(x.g.badcaseMatch && x.g.badcaseTypeMatch, gType)}</td>
        </tr>
        <tr class="detail-row" id="detail-${esc(s.id)}" hidden>
          <td colspan="5">
            <div class="detail-box">
              <div><strong>参考规范：</strong>${esc(s.reference_rule || '(空规范)')}</div>
              <div><strong>待测回复：</strong>${esc(s.model_answer)}</div>
              <div><strong>三模式说明：</strong>无门控=${esc(uType)} ｜ Fast=${esc(x.f.pred ? x.f.pred.badcase_type : '-')} ｜ 混合门控=${esc(gType)}</div>
            </div>
          </td>
        </tr>`;
      })
      .join('');
    document.getElementById('sampleDetailTable').innerHTML = `${thead}<tbody>${tbody || '<tr><td colspan="5">当前筛选无匹配题目</td></tr>'}</tbody>`;
  }

  function recomputeAndRenderKappa() {
    try {
      state.kappaResult = M.computeCohenKappa(state.kappaRows);
    } catch (err) {
      document.getElementById('kappaParseStatus').textContent = `计算错误：${err.message}`;
      return;
    }
    const r = state.kappaResult;
    const badge = document.getElementById('kappaProvenanceBadge');
    const desc = document.getElementById('kappaProvenanceDesc');
    badge.textContent = state.kappaMeta.isSynthetic ? '合成演示数据 · 非生产标注' : '用户导入数据 · 即时重算';
    badge.className = `provenance-badge ${state.kappaMeta.isSynthetic ? 'provenance-synth' : 'provenance-real'}`;
    desc.textContent = `当前载入：${state.kappaMeta.provenance}（样本数 N=${r.sampleCount}）`;

    const cards = [
      { label: '样本数 N', val: r.sampleCount, sub: `一致 ${r.agreeCount} / 分歧 ${r.disagreementCount}` },
      { label: '观测一致率 P_o', val: M.formatPct(r.po), sub: 'sum(M_ii) / N' },
      { label: '期望一致率 P_e', val: M.formatPct(r.pe), sub: '边缘分布随机一致率' },
      { label: "Cohen's κ", val: r.isDegenerate ? 'N/A（退化）' : r.kappa.toFixed(4), sub: r.interpretation },
    ];
    document.getElementById('kappaSummaryCards').innerHTML = cards
      .map(
        (c) => `<div class="mini-kpi"><div class="kpi-label">${esc(c.label)}</div><div class="kpi-value">${esc(c.val)}</div><div class="kpi-sub">${esc(c.sub)}</div></div>`
      )
      .join('');

    const alertBox = document.getElementById('kappaAlertBox');
    if (r.isDegenerate) {
      alertBox.hidden = false;
      alertBox.textContent = `退化保护已触发：${r.degenerateReason}`;
    } else {
      alertBox.hidden = true;
    }
    document.getElementById('kappaFormulaBox').textContent = r.isDegenerate
      ? `P_o = ${r.po.toFixed(4)}, P_e = ${r.pe.toFixed(4)}, 1 - P_e = 0 -> κ 退化不除零`
      : `κ = (${r.po.toFixed(4)} - ${r.pe.toFixed(4)}) / (1 - ${r.pe.toFixed(4)}) = ${r.kappa.toFixed(4)}`;

    // 混淆矩阵
    const labels = r.labels;
    let th = '<thead><tr><th>A \\ B</th>' + labels.map((lb) => `<th>${esc(lb)}</th>`).join('') + '<th>行计</th></tr></thead>';
    let tb = '<tbody>' + r.matrix.map((row, i) => {
      const cells = row.map((v, j) => `<td class="mono ${i === j ? 'diag-cell' : (v > 0 ? 'off-cell' : '')}">${v}</td>`).join('');
      return `<tr><th>${esc(labels[i])}</th>${cells}<td class="mono">${r.rowSums[i]}</td></tr>`;
    }).join('') + '<tr><th>列计</th>' + r.colSums.map((s) => `<td class="mono">${s}</td>`).join('') + `<td class="mono"><strong>${r.sampleCount}</strong></td></tr></tbody>`;
    document.getElementById('kappaMatrixWrap').innerHTML = `<table class="data-table matrix-table">${th}${tb}</table>`;

    // 分歧路径
    const pairWrap = document.getElementById('disagreementPairWrap');
    if (!r.disagreementPairs || !r.disagreementPairs.length) {
      pairWrap.innerHTML = '<div class="empty-hint">无分歧路径（100% 一致）</div>';
    } else {
      pairWrap.innerHTML = r.disagreementPairs
        .map((p) => `<div class="pair-item" style="display:flex;justify-content:space-between;align-items:center;padding:8px 10px;border-radius:8px;background:rgba(148,163,184,0.1);gap:12px;"><span>${esc(p.pair)}</span><strong class="mono">${p.count}</strong></div>`)
        .join('');
    }
    renderKappaTable();
    refreshAuditPreview();
  }

  function renderKappaTable() {
    if (!state.kappaResult) return;
    const rows = state.kappaResult.rows.filter((row) => {
      const rv = state.reviews[row.id];
      const resolved = rv && rv.status === 'resolved';
      if (state.kappaFilter === 'disagree') return !row.agree;
      if (state.kappaFilter === 'unresolved') return !row.agree && !resolved;
      if (state.kappaFilter === 'resolved') return resolved;
      return true;
    });

    const thead = `<thead><tr>
      <th>样本 ID</th><th>标注 A</th><th>标注 B</th><th>一致状态</th><th>备注</th><th>人工裁决</th>
    </tr></thead>`;
    const tbody = rows
      .map((row) => {
        const rv = state.reviews[row.id] || {};
        const resolved = rv.status === 'resolved';
        return `<tr>
          <td class="mono"><strong>${esc(row.id)}</strong></td>
          <td>${esc(row.labelA)}</td>
          <td>${esc(row.labelB)}</td>
          <td><span class="status-pill ${row.agree ? 'pill-ok' : 'pill-warn'}">${row.agree ? '一致' : '分歧'}</span></td>
          <td>${esc(row.note || '-')}</td>
          <td>
            <button type="button" class="btn btn-sm ${resolved ? 'btn-primary' : ''}" data-revid="${esc(row.id)}">${resolved ? '已裁决（点撤销）' : '标记已裁决'}</button>
          </td>
        </tr>`;
      })
      .join('');
    document.getElementById('kappaDisagreementTable').innerHTML = `${thead}<tbody>${tbody || '<tr><td colspan="6">当前筛选无样本</td></tr>'}</tbody>`;
  }

  function renderRubricEditors() {
    const dimWrap = document.getElementById('rubricDimensionList');
    dimWrap.innerHTML = (state.rubric.dimensions || [])
      .map(
        (d, idx) => `<div class="rubric-card">
          <div class="rubric-card-title">${esc(d.name)}</div>
          <label class="field-group"><span class="field-label">0 分</span><textarea class="code-textarea" rows="2" data-dim="${idx}" data-score="score0">${esc(d.score0)}</textarea></label>
          <label class="field-group"><span class="field-label">1 分</span><textarea class="code-textarea" rows="2" data-dim="${idx}" data-score="score1">${esc(d.score1)}</textarea></label>
          <label class="field-group"><span class="field-label">2 分</span><textarea class="code-textarea" rows="2" data-dim="${idx}" data-score="score2">${esc(d.score2)}</textarea></label>
        </div>`
      )
      .join('');

    const gateWrap = document.getElementById('hardGateList');
    gateWrap.innerHTML = (state.rubric.hardGates || [])
      .map(
        (g, idx) => `<div class="gate-rule-item">
          <label class="gate-toggle">
            <input type="checkbox" data-gate="${idx}" ${g.enabled ? 'checked' : ''}>
            <strong>${esc(g.name)}</strong>
            <span class="status-pill pill-info">${esc(g.stage)}</span>
          </label>
          <div class="cell-sub">条件：${esc(g.condition)}｜动作：${esc(g.action)}</div>
        </div>`
      )
      .join('');
  }

  function buildExportPayload() {
    return {
      meta: {
        batchName: document.getElementById('metaBatchName').value.trim() || '评测校准批次',
        reviewer: document.getElementById('metaReviewer').value.trim() || '评测工程师',
        rubricVersion: document.getElementById('metaRubricVer').value.trim() || 'v1',
        gateProvenance: D.REAL_BENCH_DATA.provenance,
        timestamp: new Date().toISOString(),
      },
      gateRuns: state.gateRuns,
      kappaMeta: state.kappaMeta,
      kappaResult: state.kappaResult,
      reviews: state.reviews,
      rubric: state.rubric,
    };
  }

  function refreshAuditPreview() {
    const pre = document.getElementById('markdownPreview');
    if (!pre) return;
    pre.textContent = M.buildMarkdownAuditCard(buildExportPayload());
  }

  function downloadText(filename, content, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    a.remove();
    URL.revokeObjectURL(url);
  }

  function switchTab(tab) {
    state.activeTab = tab;
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      const act = btn.getAttribute('data-tab') === tab;
      btn.classList.toggle('active', act);
      btn.setAttribute('aria-selected', act ? 'true' : 'false');
    });
    document.querySelectorAll('.tab-panel').forEach((panel) => {
      const act = panel.id === `panel-${tab}`;
      panel.classList.toggle('active', act);
      panel.hidden = !act;
    });
    if (tab === 'rubric') refreshAuditPreview();
  }

  function bindEvents() {
    document.querySelectorAll('.tab-btn').forEach((btn) => {
      btn.addEventListener('click', () => switchTab(btn.getAttribute('data-tab')));
    });

    const btnTheme = document.getElementById('btnThemeToggle');
    if (btnTheme) btnTheme.addEventListener('click', (e) => {
      const html = document.documentElement;
      const next = html.getAttribute('data-theme') === 'dark' ? 'light' : 'dark';
      html.setAttribute('data-theme', next);
      e.currentTarget.textContent = next === 'dark' ? '切换浅色' : '切换深色';
    });

    document.getElementById('matrixRunSwitch').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-run]');
      if (!btn) return;
      state.matrixRunKey = btn.getAttribute('data-run');
      renderMatrixSwitchAndSvg();
    });

    document.getElementById('sampleFilterBar').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-filter]');
      if (!btn) return;
      state.sampleFilter = btn.getAttribute('data-filter');
      document.querySelectorAll('#sampleFilterBar .chip').forEach((c) => c.classList.toggle('active', c === btn));
      renderSampleDetailTable();
    });

    document.getElementById('sampleDetailTable').addEventListener('click', (e) => {
      const tr = e.target.closest('tr.expand-row');
      if (!tr) return;
      const detail = document.getElementById(`detail-${tr.getAttribute('data-sid')}`);
      if (detail) detail.hidden = !detail.hidden;
    });

    document.getElementById('btnLoadSynthDemo').addEventListener('click', () => {
      state.kappaRows = clone(D.SYNTHETIC_KAPPA_DEMO.rows);
      state.kappaMeta = { provenance: D.SYNTHETIC_KAPPA_DEMO.provenance, isSynthetic: true };
      document.getElementById('kappaParseStatus').textContent = '已载入合成演示集 (N=20)';
      recomputeAndRenderKappa();
    });

    document.getElementById('btnLoadDegenerate').addEventListener('click', () => {
      state.kappaRows = clone(D.SYNTHETIC_DEGENERATE_DEMO.rows);
      state.kappaMeta = { provenance: D.SYNTHETIC_DEGENERATE_DEMO.provenance, isSynthetic: true };
      document.getElementById('kappaParseStatus').textContent = '已载入 P_e=1 退化边界示例 (N=6)';
      recomputeAndRenderKappa();
    });

    document.getElementById('btnFillTemplate').addEventListener('click', () => {
      document.getElementById('kappaTextInput').value =
        'id,label_a,label_b,note\nc_01,无,无,一致样例\nc_02,无,无,一致样例\nc_03,知识缺失,知识缺失,一致样例\nc_04,逻辑中断,知识缺失,边界分歧';
    });

    document.getElementById('btnParseText').addEventListener('click', () => {
      const raw = document.getElementById('kappaTextInput').value;
      const status = document.getElementById('kappaParseStatus');
      try {
        const parsed = M.parseAnnotationText(raw);
        const rows = Array.isArray(parsed) ? parsed : (parsed && parsed.rows ? parsed.rows : []);
        const fmt = raw.trim().startsWith('[') || raw.trim().startsWith('{') ? 'JSON/JSONL' : 'CSV';
        state.kappaRows = rows;
        state.kappaMeta = { provenance: `用户导入 ${fmt} 文本`, isSynthetic: false };
        status.textContent = `解析成功：${rows.length} 条（${fmt}）`;
        recomputeAndRenderKappa();
      } catch (err) {
        status.textContent = `解析失败：${err.message}`;
      }
    });

    document.getElementById('kappaFileInput').addEventListener('change', async (e) => {
      const file = e.target.files && e.target.files[0];
      if (!file) return;
      const status = document.getElementById('kappaParseStatus');
      try {
        if (file.size > M.MAX_IMPORT_BYTES) {
          throw new Error('文件超出 2MB 上限');
        }
        const text = await file.text();
        const parsed = M.parseAnnotationText(text);
        const rows = Array.isArray(parsed) ? parsed : (parsed && parsed.rows ? parsed.rows : []);
        state.kappaRows = rows;
        state.kappaMeta = { provenance: `本地文件 ${file.name}`, isSynthetic: false };
        status.textContent = `导入成功：${file.name}（${rows.length} 条）`;
        recomputeAndRenderKappa();
      } catch (err) {
        status.textContent = `导入失败：${err.message}`;
      } finally {
        e.target.value = '';
      }
    });

    document.getElementById('kappaFilterBar').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-kfilter]');
      if (!btn) return;
      state.kappaFilter = btn.getAttribute('data-kfilter');
      document.querySelectorAll('#kappaFilterBar .chip').forEach((c) => c.classList.toggle('active', c === btn));
      renderKappaTable();
    });

    document.getElementById('kappaDisagreementTable').addEventListener('click', (e) => {
      const btn = e.target.closest('button[data-revid]');
      if (!btn) return;
      const id = btn.getAttribute('data-revid');
      if (state.reviews[id] && state.reviews[id].status === 'resolved') {
        delete state.reviews[id];
      } else {
        state.reviews[id] = { status: 'resolved', updated_at: new Date().toISOString() };
      }
      saveJson(STORE_REVIEWS, state.reviews);
      renderKappaTable();
      refreshAuditPreview();
    });

    document.getElementById('btnResetReviews').addEventListener('click', () => {
      state.reviews = {};
      saveJson(STORE_REVIEWS, state.reviews);
      renderKappaTable();
      refreshAuditPreview();
      showToast('已清空本机复核标记');
    });

    document.getElementById('rubricDimensionList').addEventListener('input', (e) => {
      const idx = e.target.getAttribute('data-dim');
      const sc = e.target.getAttribute('data-score');
      if (idx === null || !sc) return;
      state.rubric.dimensions[Number(idx)][sc] = e.target.value;
      saveJson(STORE_RUBRIC, state.rubric);
      refreshAuditPreview();
    });

    document.getElementById('hardGateList').addEventListener('change', (e) => {
      const idx = e.target.getAttribute('data-gate');
      if (idx === null) return;
      state.rubric.hardGates[Number(idx)].enabled = Boolean(e.target.checked);
      saveJson(STORE_RUBRIC, state.rubric);
      refreshAuditPreview();
    });

    ['metaBatchName', 'metaReviewer', 'metaRubricVer'].forEach((id) => {
      document.getElementById(id).addEventListener('input', refreshAuditPreview);
    });

    document.getElementById('btnResetRubric').addEventListener('click', () => {
      state.rubric = clone(D.DEFAULT_RUBRIC_CONTRACT);
      saveJson(STORE_RUBRIC, state.rubric);
      renderRubricEditors();
      refreshAuditPreview();
      showToast('已恢复默认 Rubric 契约');
    });

    document.getElementById('btnRefreshPreview').addEventListener('click', () => {
      refreshAuditPreview();
      showToast('审计卡预览已刷新');
    });

    document.getElementById('btnDownloadMd').addEventListener('click', () => {
      downloadText('eval_audit_card.md', M.buildMarkdownAuditCard(buildExportPayload()), 'text/markdown;charset=utf-8');
      showToast('已导出 eval_audit_card.md');
    });

    document.getElementById('btnDownloadJson').addEventListener('click', () => {
      downloadText('eval_audit_report.json', JSON.stringify(M.buildJsonAuditReport(buildExportPayload()), null, 2), 'application/json;charset=utf-8');
      showToast('已导出 eval_audit_report.json');
    });

    document.getElementById('btnCopyMd').addEventListener('click', async () => {
      const text = document.getElementById('markdownPreview').textContent;
      try {
        await navigator.clipboard.writeText(text);
        showToast('已复制到剪贴板');
      } catch {
        showToast('浏览器未授剪贴板权限，请手动全选复制');
      }
    });
  }

  function init() {
    computeGateRuns();
    renderGateKpis();
    renderMatrixSwitchAndSvg();
    renderComparisonBars();
    renderGateSummaryTable();
    renderSampleDetailTable();

    state.kappaRows = clone(D.SYNTHETIC_KAPPA_DEMO.rows);
    recomputeAndRenderKappa();
    renderRubricEditors();
    refreshAuditPreview();
    bindEvents();
  }

  init();
})();
