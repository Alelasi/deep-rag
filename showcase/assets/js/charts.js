/* charts.js - Chart.js 性能数据图表 */

document.addEventListener('DOMContentLoaded', () => {
  if (!window.Chart) return;

  // 全局 Chart.js 暗色主题
  Chart.defaults.color = '#a0a0b8';
  Chart.defaults.borderColor = '#2a2a3a';
  Chart.defaults.font.family = 'Inter, sans-serif';

  // 加载数据并渲染图表（cache: 'no-cache' 防止 CDN 缓存 404）
  Promise.all([
    fetch('assets/data/metrics.json', {cache: 'no-cache'}).then(r => r.json()),
    fetch('assets/data/vector-db.json', {cache: 'no-cache'}).then(r => r.json())
  ]).then(([metrics, vectorDb]) => {
    // 逐个渲染并各自兜底：任一图表缺字段只跳过该图，不影响其余图表
    // （教训：改 metrics.json 键名必须同步改本文件，否则会静默少一张图）
    [
      ['评测通过率', () => renderEvalChart(metrics)],
      ['向量数据库', () => renderVectorDbChart(vectorDb)],
      ['工程规模', () => renderScaleChart(metrics)],
      ['RAGAS 样例', () => renderRagasChart(metrics)]
    ].forEach(([name, fn]) => {
      try { fn(); } catch (e) { console.error(`[charts] 「${name}」渲染失败（多为数据缺字段）:`, e); }
    });
  }).catch(err => console.error('数据加载失败:', err));

  // === 图1: 评测通过率（离线启发式口径，按题集分列）===
  function renderEvalChart(metrics) {
    const ctx = document.getElementById('chart-retrieval');
    if (!ctx) return;
    const data = metrics.evaluation_results.data;

    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: data.map(d => d.name),
        datasets: [{
          label: '通过率 (%)',
          data: data.map(d => d.accuracy),
          backgroundColor: data.map(d => d.color + '80'),
          borderColor: data.map(d => d.color),
          borderWidth: 2,
          borderRadius: 8,
          barThickness: 50
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#1a1a24',
            borderColor: '#3a3a4e',
            borderWidth: 1,
            titleColor: '#e4e4ef',
            bodyColor: '#a0a0b8',
            callbacks: {
              // 口径随数字一起展示：先看题集规模，再看比率
              label: ctx => [`通过率: ${ctx.parsed.y}%`, data[ctx.dataIndex].detail]
            }
          }
        },
        scales: {
          y: {
            beginAtZero: true,
            max: 100,
            grid: { color: '#2a2a3a' },
            ticks: { callback: v => v + '%' }
          },
          x: {
            grid: { display: false }
          }
        }
      }
    });
  }

  // === 图2: 向量数据库写入速度对比 ===
  function renderVectorDbChart(vectorDb) {
    const ctx = document.getElementById('chart-vectordb');
    if (!ctx) return;
    const dbs = vectorDb.databases.filter(d => d.index_speed > 0);

    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: dbs.map(d => d.name),
        datasets: [{
          label: '索引速度 (docs/s)',
          data: dbs.map(d => d.index_speed),
          backgroundColor: ['#06b6d480', '#10b98180', '#f59e0b80', '#8b5cf680', '#ec489980'],
          borderColor: ['#06b6d4', '#10b981', '#f59e0b', '#8b5cf6', '#ec4899'],
          borderWidth: 2,
          borderRadius: 8
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#1a1a24',
            borderColor: '#3a3a4e',
            borderWidth: 1,
            callbacks: {
              label: ctx => {
                const db = dbs[ctx.dataIndex];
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
            grid: { color: '#2a2a3a' },
            ticks: { callback: v => v >= 1000 ? (v / 1000) + 'K' : v }
          },
          y: {
            grid: { display: false }
          }
        }
      }
    });
  }

  // === 图3: 工程规模（2026-09-02 实测值）===
  // 说明：原「版本演进准确率曲线」已移除——早期版本的准确率数字口径不一、已被废弃，
  //       继续画曲线等于对外宣称不可追溯的数字。改用可实测的工程规模。
  function renderScaleChart(metrics) {
    const ctx = document.getElementById('chart-version');
    if (!ctx) return;
    const data = metrics.engineering_scale.data;

    new Chart(ctx, {
      type: 'bar',
      data: {
        labels: data.map(d => d.name),
        datasets: [{
          label: '数量',
          data: data.map(d => d.value),
          backgroundColor: ['#6366f180', '#8b5cf680', '#06b6d480', '#10b98180'],
          borderColor: ['#6366f1', '#8b5cf6', '#06b6d4', '#10b981'],
          borderWidth: 2,
          borderRadius: 8
        }]
      },
      options: {
        indexAxis: 'y',
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#1a1a24',
            borderColor: '#3a3a4e',
            borderWidth: 1,
            titleColor: '#e4e4ef',
            bodyColor: '#a0a0b8',
            callbacks: {
              label: ctx => `${ctx.parsed.x.toLocaleString()} ${data[ctx.dataIndex].unit}`
            }
          }
        },
        scales: {
          x: {
            type: 'logarithmic',
            grid: { color: '#2a2a3a' },
            ticks: { callback: v => v >= 1000 ? (v / 1000) + 'K' : v }
          },
          y: {
            grid: { display: false }
          }
        }
      }
    });
  }

  // === 图4: RAGAS 评测雷达图 ===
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
          backgroundColor: 'rgba(139, 92, 246, 0.15)',
          borderColor: '#8b5cf6',
          borderWidth: 2,
          pointBackgroundColor: '#ec4899',
          pointBorderColor: '#e4e4ef',
          pointBorderWidth: 2,
          pointRadius: 5
        }]
      },
      options: {
        responsive: true,
        maintainAspectRatio: false,
        plugins: {
          legend: { display: false },
          tooltip: {
            backgroundColor: '#1a1a24',
            borderColor: '#3a3a4e',
            borderWidth: 1,
            callbacks: {
              label: ctx => `${ctx.label}: ${(ctx.parsed.r / 100).toFixed(3)}`
            }
          }
        },
        scales: {
          r: {
            beginAtZero: true,
            max: 100,
            grid: { color: '#2a2a3a' },
            angleLines: { color: '#2a2a3a' },
            pointLabels: { color: '#a0a0b8', font: { size: 11 } },
            ticks: {
              color: '#666680',
              backdropColor: 'transparent',
              callback: v => (v / 100).toFixed(1)
            }
          }
        }
      }
    });
  }
});
