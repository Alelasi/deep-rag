/* charts.js - Chart.js 低饱和哑光统计图 */

document.addEventListener('DOMContentLoaded', () => {
  if (!window.Chart) return;

  Chart.defaults.color = '#4a5460';
  Chart.defaults.borderColor = '#e2e5e9';
  Chart.defaults.font.family = 'Inter, Noto Sans SC, -apple-system, sans-serif';
  Chart.defaults.font.size = 12;

  const tooltipCfg = {
    backgroundColor: '#161b21',
    borderColor: '#313944',
    borderWidth: 1,
    titleColor: '#ffffff',
    bodyColor: '#d9dfe6',
    padding: 10,
    cornerRadius: 6,
  };

  Promise.all([
    fetch('assets/data/metrics.json', { cache: 'no-cache' }).then(r => r.json()),
    fetch('assets/data/vector-db.json', { cache: 'no-cache' }).then(r => r.json())
  ]).then(([metrics, vectorDb]) => {
    [
      ['评测通过率', () => renderEvalChart(metrics)],
      ['向量数据库', () => renderVectorDbChart(vectorDb)],
      ['工程规模', () => renderScaleChart(metrics)],
      ['RAGAS 样例', () => renderRagasChart(metrics)]
    ].forEach(([name, fn]) => {
      try { fn(); } catch (e) { console.error(`[charts] 「${name}」渲染失败:`, e); }
    });
  }).catch(err => console.error('数据加载失败:', err));

  function renderEvalChart(metrics) {
    const ctx = document.getElementById('chart-retrieval');
    if (!ctx) return;
    const data = metrics.evaluation_results.data;
    const slate = ['#1d4e5f', '#4f6d7a', '#8c96a2'];

    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: data.map(d => d.name),
        datasets: [{
          label: '通过率 (%)',
          data: data.map(d => d.accuracy),
          backgroundColor: data.map((_, i) => slate[i % slate.length]),
          borderWidth: 0,
          borderRadius: 4,
          barThickness: 38
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipCfg,
            callbacks: {
              label: c => [`通过率: ${c.parsed.y}%`, data[c.dataIndex].detail]
            }
          }
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            grid: { color: '#eaedf0' },
            ticks: { callback: v => v + '%' }
          },
          x: { grid: { display: false } }
        }
      }
    });
  }

  function renderVectorDbChart(vectorDb) {
    const ctx = document.getElementById('chart-vectordb');
    if (!ctx) return;
    const dbs = vectorDb.databases.filter(d => d.index_speed > 0);
    const tones = ['#1d4e5f', '#4f6d7a', '#8c96a2', '#235c45', '#805518'];

    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: dbs.map(d => d.name),
        datasets: [{
          label: '索引速度 (docs/s)',
          data: dbs.map(d => d.index_speed),
          backgroundColor: dbs.map((_, i) => tones[i % tones.length]),
          borderWidth: 0,
          borderRadius: 4,
          barThickness: 28
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipCfg,
            callbacks: {
              label: c => {
                const db = dbs[c.dataIndex];
                return [
                  `索引: ${db.index_speed.toLocaleString()} docs/s`,
                  db.search_speed ? `检索: ${db.search_speed} ms` : '检索: 未测试',
                  db.memory ? `内存: ${db.memory} MB` : '内存: 未测试'
                ];
              }
            }
          }
        },
        scales: {
          x: {
            type: 'logarithmic',
            grid: { color: '#eaedf0' },
            ticks: { callback: v => v >= 1000 ? (v / 1000) + 'K' : v }
          },
          y: { grid: { display: false } }
        }
      }
    });
  }

  function renderScaleChart(metrics) {
    const ctx = document.getElementById('chart-version');
    if (!ctx) return;
    const data = metrics.engineering_scale.data;
    const tones = ['#1d4e5f', '#36606e', '#58727d', '#7b8b93', '#a0abb2'];

    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: data.map(d => d.name),
        datasets: [{
          label: '数量',
          data: data.map(d => d.value),
          backgroundColor: data.map((_, i) => tones[i % tones.length]),
          borderWidth: 0,
          borderRadius: 4,
          barThickness: 24
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipCfg,
            callbacks: {
              label: c => `${c.parsed.x.toLocaleString()} ${data[c.dataIndex].unit}`
            }
          }
        },
        scales: {
          x: {
            type: 'logarithmic',
            grid: { color: '#eaedf0' },
            ticks: { callback: v => v >= 1000 ? (v / 1000) + 'K' : v }
          },
          y: { grid: { display: false } }
        }
      }
    });
  }

  function renderRagasChart(metrics) {
    const ctx = document.getElementById('chart-ragas');
    if (!ctx) return;
    const data = metrics.ragas_scores.data;

    new Chart(ctx, {
      type: 'radar',
      data: {
        labels: data.map(d => d.metric),
        datasets: [{
          label: 'RAGAS 得分',
          data: data.map(d => d.score * 100),
          backgroundColor: 'rgba(29, 78, 95, 0.12)',
          borderColor: '#1d4e5f',
          borderWidth: 1.8,
          pointBackgroundColor: '#1d4e5f',
          pointBorderColor: '#ffffff',
          pointBorderWidth: 1.5,
          pointRadius: 4
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            ...tooltipCfg,
            callbacks: {
              label: c => `${c.label}: ${(c.parsed.r / 100).toFixed(3)}`
            }
          }
        },
        scales: {
          r: {
            beginAtZero: true,
            max: 100,
            grid: { color: '#e2e5e9' },
            angleLines: { color: '#e2e5e9' },
            pointLabels: { color: '#4a5460', font: { size: 11 } },
            ticks: {
              color: '#6c7682',
              backdropColor: 'transparent',
              callback: v => (v / 100).toFixed(1)
            }
          }
        }
      }
    });
  }
});
