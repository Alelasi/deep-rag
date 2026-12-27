# DeepRAG Showcase

项目架构与交互实验展示站，零构建纯静态直出 GitHub Pages，同时支持本地双击 `file://` 离线打开。

## 目录结构

```text
showcase/
├── index.html                  # 总览主页（Hero + 左侧吸顶 TOC + 7 层 Pipeline + 动态路由 + 哑铃评测图 + 诚实边界）
├── 404.html                    # 对齐全站低饱和青黛配色的 404 页面
├── assets/
│   ├── css/
│   │   ├── tokens.css          # 全站唯一 Design Token（Slate + Teal，零 CDN）
│   │   ├── shell.css           # 统一顶栏切换 + 左侧吸顶 TOC + 移动抽屉
│   │   └── style.css           # 总览主页样式
│   ├── js/
│   │   ├── shell.js            # 统一导航、深浅主题同步、ScrollSpy 与阅读进度条
│   │   ├── showcase-data.js    # 离线/file:// 兜底数据
│   │   ├── main.js             # 滚动动画与锚点行为
│   │   ├── hero-demo.js        # 首屏 POST /query 管线回放
│   │   ├── pipeline.js         # 7 层 Pipeline 原生 SVG 交互流程图
│   │   ├── routing.js          # 动态工具路由（HTML 磨砂节点 + SVG 锚点连线）
│   │   └── charts.js           # 原生 SVG 哑铃评测图（含 95% Wilson CI）、对数柱图与历史归档雷达
│   ├── vendor/driver/          # MIT 许可 Driver.js 本地单文件（供 PRD 工作台 3 步导览）
│   └── data/
│       ├── metrics.json        # 评测范围与工程规模（绑定仓库源文件）
│       └── vector-db.json      # 向量数据库合成对比基准
├── pm/
│   ├── index.html                      # 可靠性三道关实验台总入口（支持 ?focus=dev|qa|pm 静默聚焦）
│   ├── agent-guard-bench.html          # Agent 轨迹防假绿巡检台（合成轨迹）
│   ├── dirty-table-hitl.html           # 非标脏表规则初筛与 HITL 审核台（全合成 60 行）
│   ├── llm-gateway-lab.html            # 模型网关故障注入与延迟压测看板（本地 Mock）
│   ├── eval-spec-studio/               # 评测契约与 Cohen's κ 校准三栏台
│   ├── prd-studio/                     # 渐进披露版 PRD 工作台（样例阅读态 + 3 步导览 + 折叠检查栏）
│   ├── cost-dashboard.html             # 成本与缓存仪表盘原型
│   ├── deeprag-versions-prototype.html # 版本演进交互原型（归档）
│   └── judge-calibration.html          # 早期单页 κ 校准原型（归档）
└── README.md
```

## 关键设计约束

- **零构建与零外网 CDN**：不引入 Node/SSG 构建链与外部字体/图表 CDN，国内直连与双击 `file://` 均完整可用。
- **诚实评测口径**：主图采用按题集分列的哑铃范围图 + 95% Wilson 置信区间，明确对比「最近重跑 / 历史最好 / 裸跑基线」；非默认 39 题备份集与 5 题 RAGAS 历史样例均降权放入默认折叠区。
- **统一主题系统**：全部子页接入 `assets/css/tokens.css` 与 `assets/js/shell.js`，共享 `localStorage` 深浅主题状态。

## 本地预览

```bash
cd showcase
python -m http.server 8080
# 访问 http://localhost:8080
```

## 部署

GitHub Actions 自动部署（`.github/workflows/pages.yml`），push 到 `main` 且路径匹配 `showcase/**` 时触发。

访问: https://alelasi.github.io/deep-rag/
