/* PM 工作台 — 零依赖。数据只落在本机 localStorage，不联网。
   框架出处：本地技能 pm-decision-chain（决策链八步/铁律八条/质量门七条/§1.5 多方模拟）
            与 product-audit（四阶段审计/反模式库）。
            G 块「AI 专项」另出自 100 集 AI 产品经理教程（P72/P74 的 AI PRD 八/九模块、
            P79–P83 产品全生命周期）与行业案例段的验收实践。详见 README。 */
'use strict';

const SCHEMA_V = 4;
const STORE_KEY = 'pm-studio:v4';
// 旧键按新到旧依次尝试：v3/v2 = 前两版「PM 工作台」，v1 = 最早的「PRD Studio」。
// 只读后写，旧键不删——迁移出错还能退回去。
const LEGACY_KEYS = ['pm-studio:v3', 'pm-studio:v2', 'prd-studio:v1'];
const DEBOUNCE_MS = 600;
const VIEW_KEY = 'pm-studio:view';

/* ── 档位与过滤 ────────────────────────────────────────────
   28 栏对**个人自用项目**太重了。栏位分三档，**每栏挂标识**，一眼看得出
   哪种是不填不行的、哪种是可以不填的：

     core     必填——不填就等于没立项
     optional 按需——有那个条件才填
     heavy    可选——个人项目基本用不上，填了也是空的

   过滤是三档不是二选一：只看必填 / 必填+按需（默认）/ 全部。
   过滤只影响渲染，**不动数据**——切来切去已填内容一条不丢。
   而且收起的栏目**不会**在自检/审视/必问里报"空着"（那些面板读数据不读画面，
   不拦住就会对着看不见的栏目报警，纯噪声）。
*/
const TIER_RANK = { core: 0, optional: 1, heavy: 2 };
const TIER_LABEL = { core: '必填', optional: '按需', heavy: '可选' };

/* AI 代填三档（判定规则：看这栏的答案在哪里——公开知识 / 你脑子里 / 还没发生的现实）
   full    AI全写：答案在公开知识里，给原料后 AI 成文。写完你要能复述（DeepRAG 教训）
   partial 半代：AI 出形状，事实和拍板必须你来（来源、阈值、数字、裁决）
   human   不能写：输入是发生过的事（证据/现状/结论），AI 填了就是编 */
const AI_LABEL = { full: 'AI全写', partial: 'AI半代', human: 'AI不能写' };
const AI_TIP = {
  full: 'AI 可全写（给足原料后）。写完合上屏幕复述一遍——复述不出来就重填',
  partial: 'AI 只能写一半：它出形状，事实和拍板必须你自己来（来源 / 阈值 / 数字 / 裁决）',
  human: 'AI 不能写：这栏的输入是发生过的事，AI 填满的文档比诚实的空栏更糟',
};
const TIER_MODE_RANK = { core: 0, standard: 1, full: 2 };
let viewMode = 'standard';
let displayMode = 'reader';   // 默认阅读展示态；可切 'editor' 逐栏编辑
const DISPLAY_KEY = 'pm-studio:display';

function tierVisible(t) {
  return (TIER_RANK[t] ?? 1) <= (TIER_MODE_RANK[viewMode] ?? 1);
}
function loadView() {
  try {
    const v = localStorage.getItem(VIEW_KEY);
    if (v in TIER_MODE_RANK) viewMode = v;
    else if (v === 'lean') viewMode = 'standard';   // 旧版二选一的存档，迁过来
    const dm = localStorage.getItem(DISPLAY_KEY);
    if (dm === 'reader' || dm === 'editor') displayMode = dm;
  } catch (_e) {}
}
function saveView() {
  try { localStorage.setItem(VIEW_KEY, viewMode); localStorage.setItem(DISPLAY_KEY, displayMode); } catch (_e) {}
}

/* ══ 决策链上游：定位 → 竞品 → 需求 → KANO → 排序 ══════════════ */
const BLOCK_A = [
  {
    id: 'positioning', no: 'A1', tier: 'core', aiTier: 'partial', title: '定位三问',
    hint: '为谁、在什么场景、解决什么高价值问题。写不出来的话，后面全都不用做。定位陈述照这个句式填：为【谁】解决【什么问题】的【什么产品】，与【谁】的区别是【什么】。',
    type: 'area', rows: 5,
    ph: '为需要查 LangChain 文档的开发者，解决"一个问题要翻四个站点比对版本"的问题，做一个本地问答工具；与官方文档站的区别是它给答案并指出处，而不是给一堆链接。'
  },
  {
    id: 'whynow', no: 'A2', tier: 'core', aiTier: 'partial', title: '为什么是我们 / 为什么是现在',
    hint: '决策链①要求追问这两句。答不上来的项目通常不是"时机未到"，是"其实没人需要"。',
    type: 'area', rows: 3,
    ph: '为什么是我：我自己就是第一个用户，一天要用十几次。\n为什么是现在：模型本地跑得动了，以前这么做成本压不下来。'
  },
  {
    id: 'competitors', no: 'A3', tier: 'optional', aiTier: 'partial', title: '竞品',
    hint: '至少列 2 个，直接竞品和间接竞品都算。每一行都要写清它哪里不行——写不出"不行"，说明你对它的了解还不足以超过它。同时想清楚：为了让谁不跟我们一样，我们「不做什么」。',
    type: 'rows',
    columns: [
      { key: 'name', label: '竞品', ph: '官方文档站 / 通用搜索 / 某个同类工具' },
      { key: 'what', label: '它是什么', ph: '一句话' },
      { key: 'gap', label: '它哪里不行', ph: '写得越具体越有用' }
    ],
    warnEmpty: 'gap'
  },
  {
    id: 'jtbd', no: 'A4', tier: 'heavy', aiTier: 'full', title: '需求分析（JTBD）',
    hint: '别写"用户想要一个 XX 功能"。写他雇这个产品去完成什么任务：什么情境下、动机是什么、期望达成什么。功能是方案，任务才是需求——方案可以换，任务不会。',
    type: 'area', rows: 5,
    ph: '情境：半夜写代码卡在一个 API 用法上\n动机：不想翻四个标签页比对版本差异\n期望进展：三分钟内拿到能用的写法，并且知道出处\n\n（附带：情感任务——不想显得自己连文档都不会查）'
  },
  {
    id: 'kano', no: 'A5', tier: 'heavy', aiTier: 'full', title: 'KANO 分层',
    hint: '逐项贴标签，别把"基本"当"亮点"。基础型没有会骂、有了不夸；期望型越多越满意；兴奋型是惊喜但会衰减；无差异做了白做；反向型做了还挨骂。',
    type: 'rows',
    columns: [
      { key: 'feat', label: '功能/特性', ph: '例：答案能指到出处' },
      {
        key: 'tag', label: 'KANO 类型', type: 'select',
        options: ['', '基础型', '期望型', '兴奋型', '无差异', '反向型']
      },
      { key: 'why', label: '依据', ph: '凭什么这么归类？' }
    ],
    warnEmpty: 'tag'
  },
  {
    id: 'rice', no: 'A6', tier: 'heavy', aiTier: 'partial', title: '性价比排序（RICE）',
    hint: 'RICE =（触达 × 影响 × 信心）÷ 费力。影响那一项用 0.25/0.5/1/2/3，信心用 0.5/0.8/1.0，费力按人周算。分数不用精确，它只是逼你把"我凭感觉觉得该先做这个"摊开来说。',
    type: 'rows',
    columns: [
      { key: 'item', label: '要做的事', ph: '' },
      { key: 'reach', label: '触达', ph: '几个人' },
      { key: 'impact', label: '影响', ph: '0.25/0.5/1/2/3' },
      { key: 'conf', label: '信心', ph: '0.5/0.8/1.0' },
      { key: 'effort', label: '费力', ph: '人周' },
      { key: 'score', label: 'RICE', ph: '算出来' }
    ],
    warnEmpty: 'score'
  }
];

/* ══ PRD 十二栏（九段出自 opulo-inc/prd-template，另三段自加）══ */
const BLOCK_B = [
  {
    id: 'overview', no: 'B1', tier: 'core', aiTier: 'full', title: '一句话是什么',
    hint: '两三句说清这东西是什么。铁律 2：一段话讲不清用户为什么在乎，就不具备写需求的资格。别铺垫行业背景，别写"随着……的发展"。',
    type: 'area', rows: 3,
    ph: '例：一个按问题类型自动选检索策略的技术文档问答系统。检索不到时说"不知道"，不编。'
  },
  {
    id: 'goals', no: 'B2', tier: 'core', aiTier: 'full', title: '目标',
    hint: '要达成什么。质量门要求"成果必须可衡量"——"改善体验"不行，得写成"首价值实现时间从 14 天压到 3 天"这种。这栏不用给评测数字（在第 B10 栏），但得有能验收的量。',
    type: 'area', rows: 5,
    ph: '一行一条。写具体到能拿去跟人吵：\n- 查一个问题，从平均 10–30 分钟压到 1 分钟内\n- 答案必须能指到出处'
  },
  {
    id: 'nongoals', no: 'B3', tier: 'core', aiTier: 'partial', title: '非目标',
    hint: '明确不做什么。铁律 6：每条都要带「原因」和「重启条件」——什么时候会重新考虑。不写重启条件的非目标，三个月后会被原样捡回来。这栏比目标还值钱。',
    type: 'area', rows: 5,
    ph: '例：\n- 不做多租户。因为只有我一个人用，做权限体系纯属浪费。如果半年后有三个人要用，再重开。\n- 不做移动端。因为用它的场景都在电脑前。除非有人真的在手机上问过我两次以上。'
  },
  {
    id: 'audience', no: 'B4', tier: 'optional', aiTier: 'partial', title: '给谁用',
    hint: '质量门要求"角色必须具体"——"用户"这两个字不合格。要具体到能叫出名字或者能描述出他的岗位、处境、手头有什么。给自己用也照实写，比编一套画像可信。',
    type: 'area', rows: 4,
    ph: '例：管理 3 条产品线、没有数据分析支持的中端运营经理。\n（或者：就我自己。白天写后端，晚上补文档，懒得翻站。）'
  },
  {
    id: 'existing', no: 'B5', tier: 'heavy', aiTier: 'partial', title: '现有方案与不足',
    hint: '现在这事别人怎么做、哪里难用。你打算替代什么，或者绕开什么。想不出任何替代方案的项目，一般不用做——说明没人在乎这件事。',
    type: 'area', rows: 5,
    ph: '例：\n官方文档站——分散在 4 个站点，版本迭代快，同一个概念要在几页之间人工整合\n通用搜索——能搜到，但答案不一定有依据'
  },
  {
    id: 'assumptions', no: 'B6', tier: 'optional', aiTier: 'partial', title: '前提假设',
    hint: '你假定为真、但还没验证的事。铁律 4：猜测要标出来，绝不把推断当事实。每条挂来源；挂不上的就照实写"猜的"，但别把猜的当实测的使。这栏是整份文档最容易自欺的地方。',
    type: 'rows',
    columns: [
      { key: 'claim', label: '假设', ph: '例：用户更在意答案有没有出处，而不是快不快' },
      { key: 'source', label: '证据来源', ph: '访谈 / 日志 / 实测命令 / 或直接写"猜的"' }
    ],
    warnEmpty: 'source',
    warnText: '这条假设没挂来源'
  },
  {
    id: 'constraints', no: 'B7', tier: 'optional', aiTier: 'partial', title: '约束',
    hint: '技术、资源、红线上的硬约束。"只能本机跑""不花钱""数据不出内网"——都写这儿。约束不是坏事，它一次帮你砍掉一半选项。',
    type: 'area', rows: 5,
    ph: '例：\n- 显存 8GB，7B 模型下重排器必须关\n- 不改动已有向量库，只走服务器模式\n- 单人开发，只有周末'
  },
  {
    id: 'usecases', no: 'B8', tier: 'optional', aiTier: 'full', title: '关键用例',
    hint: '用户会拿它干什么。每条下面展开：怎么触发、走什么流程、什么算成功。研发和测试要能照着写用例——质量门要求每项核心改动说清：适用对象与前置、触发与输入、系统行为、用户可见结果、异常与恢复、验收。',
    type: 'area', rows: 8,
    ph: '例：\n1. 问一个概念——直接语义检索，超时内给答案\n2. 问版本差异——检索 + 过滤版本号\n3. 问"最新有什么坑"——本地库答不了，转实时检索\n   成功标准：答出来的每句都能点回原文'
  },
  {
    id: 'research', no: 'B9', tier: 'heavy', aiTier: 'partial', title: '研究',
    hint: '写这份文档之前做过什么调查。用户研究和技术研究分开放。这栏排在第 9，但动手之前就该做完——放后面只是因为它属于底料。',
    type: 'area', rows: 8,
    ph: '【用户研究】\n问：查文档到底卡在哪一步？→ 记了十几次自己卡住的时刻，八成卡在版本对不上\n\n【技术研究】\n问：分块大小取多少？→ 试了 200/500/800/1200/1500，800 最好'
  },
  {
    id: 'metrics', no: 'B10', tier: 'optional', aiTier: 'partial', title: '评测口径',
    hint: '质量门第 7 条：不臆造数字。每个数字配一条能跑的复现命令；配不出来的，要么标 [待确认：xxx]，要么别写。凡是公布的数，都要能连题集规模一起说。',
    type: 'rows',
    columns: [
      { key: 'name', label: '口径', ph: '例：端到端主路径回归' },
      { key: 'value', label: '值', ph: '例：20 题 · 0.95' },
      { key: 'cmd', label: '复现命令', ph: '例：python evaluation/run_e2e_20.py' }
    ],
    warnEmpty: 'cmd',
    warnText: '这个数字没有复现命令'
  },
  {
    id: 'failure', no: 'B11', tier: 'core', aiTier: 'partial', title: '失败判据',
    hint: '什么情况算没做成。提前写下来，比事后找补强太多。可以是"三个月内没有第二个用户"，也可以是"慢题超过 120 秒"。写完要认。',
    type: 'area', rows: 4,
    ph: '例：\n- 六周后我自己还是只用它查过一次 → 这项目不值得继续投时间\n- 答案里出现库里没有的信息且没标出来 → 直接算失败，不看平均值'
  },
  {
    id: 'notdoing', no: 'B12', tier: 'core', aiTier: 'partial', title: '不做什么',
    hint: '主动说边界。哪些是已知短板、哪些是明确不碰的。写清楚比写漂亮重要——藏着的问题迟早被人问出来，自己先说反而主动。',
    type: 'area', rows: 5,
    ph: '例：\n- 没有真实用户，没上生产\n- 慢的时候单条要 60 秒以上，不假装它快\n- 语义缓存尚未实现，目前只有内存级单测'
  }
];

/* ══ 验证与复盘：决策链 ⑦⑧ ══════════════════════════════════ */
const BLOCK_E = [
  {
    id: 'validation', no: 'E1', tier: 'optional', aiTier: 'partial', title: '验证方案',
    hint: '决策链⑦的退出标准：每个关键假设都要有验证方案。基线不知道就先把口径定下来，别承诺提升幅度。判定阈值要写成"到什么时候、看到什么数、算过"——写"看情况"等于没写。',
    type: 'rows',
    columns: [
      { key: 'claim', label: '要验证什么', ph: '抄 B6 的假设，或写更具体的' },
      { key: 'how', label: '怎么验', ph: '点数 / 日志 / A-B / 灰度 / 访谈' },
      { key: 'metric', label: '口径', ph: '看哪个数、怎么算出来' },
      { key: 'threshold', label: '判定阈值', ph: '例：两周内 ≥5 个人用过第二次' },
      { key: 'status', label: '结论', type: 'select', options: ['', '未开始', '进行中', '已证实', '已否证'] }
    ],
    warnEmpty: 'threshold'
  },
  {
    id: 'roadmap', no: 'E2', tier: 'optional', aiTier: 'partial', title: '路线图',
    hint: '决策链⑤的退出标准：每条要有负责人、成功指标、时间窗——缺一样就不算路线图，只是愿望清单。"谁做"要写名字，写"团队"等于没人负责。这东西如果打算给别人用，"成功指标"那一栏顺便想一下别人怎么知道它存在。',
    type: 'rows',
    columns: [
      { key: 'when', label: '时段', type: 'select', options: ['', 'Now', 'Next', 'Later'] },
      { key: 'item', label: '做什么', ph: '' },
      { key: 'owner', label: '谁做', ph: '名字，不是"团队"' },
      { key: 'metric', label: '成功指标', ph: '怎么知道成了' },
      { key: 'window', label: '时间窗', ph: '例：10 月前两周' }
    ],
    warnEmpty: 'window'
  },
  {
    id: 'retro', no: 'E3', tier: 'heavy', aiTier: 'human', title: '复盘',
    hint: '决策链⑧。没上线、没数据的时候也能写——写清"还没到复盘的时候"并说明什么时候回来看，比留空诚实。反模式那栏照着 product-audit 那份清单对：指标表演、功能工厂、方案走私、确认偏见、过早扩展、水平拆分。',
    type: 'triple',
    parts: [
      { key: 'result', label: '对照成功指标的结论', ph: '有数就给数。没有就写"尚无数据，等 E1 的结果"' },
      { key: 'reuse', label: '可复用经验 / 踩到的反模式', ph: '例：指标表演——先做了看板才想指标' },
      { key: 'nextRound', label: '下轮机会', ph: '下一轮最值得做的一件事' }
    ]
  }
];

/* ══ 值不值得做：product-audit 四阶段的输入栏 ══════════════════
   放在最后不是因为它排在后面——它审的正是前面填的东西。
   但它问的问题（有人掏过钱吗、有人在用丑陋替代方案吗）是**动手前**就该想清楚的，
   只是这里统一收口到一处，省得散在各个栏里。
*/
const BLOCK_F = [
  {
    id: 'evidence', no: 'F1', tier: 'core', aiTier: 'human', title: '需求证据',
    hint: 'product-audit 的原则：真需求的证据是「行为」，不是言语。所以别写"用户说想要"——那不算证据。算的是：有人为类似方案掏过钱吗？有人宁可拿 Excel 和纸笔凑合，也不装你的东西吗？有人在群里反复骂这件事吗？一条都列不出来，D3 会判"自嗨"。',
    type: 'rows',
    columns: [
      {
        key: 'kind', label: '证据类型', type: 'select',
        options: ['', '有人为此付过钱', '有人在用丑陋的替代方案', '有人在社群里反复抱怨', '用户主动找上门', '其他']
      },
      { key: 'what', label: '具体是什么', ph: '越具体越好，能指名道姓就别含糊' },
      { key: 'src', label: '出处', ph: '在哪看到的 / 谁说的 / 什么时候' }
    ],
    warnEmpty: 'src'
  },
  {
    id: 'imbalance', no: 'F2', tier: 'heavy', aiTier: 'partial', title: '投入产出失衡',
    hint: 'product-audit 阶段三在问同一件事：你花的力气和换回来的价值对不对得上。这栏允许写得很不舒服——"花了三天做了 90 种方法，0 个外部验证"这种，写下来才有用。反过来也该问一句：现在停下来，你到底损失什么？答"白做了"是沉没成本谬误，不算答案。',
    type: 'area', rows: 6,
    ph: '· 哪些功能占了大量时间但极少有人用：\n· 有没有为了技术成就感做的东西（用户不关心你用了什么技术）：\n· 基础功能还没做，却先做了高级功能的地方：\n· 如果现在停掉，实际损失是什么（别写"白做了"）：'
  },
  {
    id: 'journey', no: 'F3', tier: 'heavy', aiTier: 'human', title: '用户旅程',
    hint: '六个阶段是固定的，你只填"现在是什么样"和"卡在哪"。没有真实用户的项目，这栏大概率整片空着——那本身就是结论：还没到能谈增长的阶段，别急着优化。啊哈时刻那一格想清楚：用户第一次感到"这东西有用"是第几步？5 分钟内还是 30 分钟后？',
    type: 'rows',
    seed: [
      { stage: '第一次听说' },
      { stage: '第一次打开' },
      { stage: '完成首次任务' },
      { stage: '二次使用' },
      { stage: '持续使用' },
      { stage: '推荐给别人' }
    ],
    columns: [
      { key: 'stage', label: '阶段' },
      { key: 'now', label: '现在是什么样', ph: '没人来过 / 我自己用过两次 / 没有下一环' },
      { key: 'stuck', label: '卡在哪', ph: '哪一步掉的、为什么掉' }
    ],
    warnEmpty: 'stuck'
  },
  {
    id: 'loop', no: 'F4', tier: 'heavy', aiTier: 'human', title: '反馈闭环',
    hint: '闭环不成立的产品等于自嗨：做之前不知道用户要什么，做之后不知道用户满不满意。渠道可以就是"我自己记的笔记"，但得把它写出来、写清楚记在哪。',
    type: 'triple',
    parts: [
      { key: 'channel', label: '反馈从哪来', ph: '没有就写"没有"。没有也是一个结论' },
      { key: 'adopt', label: '反馈怎么被处理', ph: '谁看、多久看一次、采纳了记在哪' },
      { key: 'basis', label: '迭代依据', ph: '基于数据还是基于我自己的想法？照实写' }
    ]
  }
];

/* ══ AI 专项十栏（来源：100 集 P72/P74 的 AI PRD 八/九模块 + 行业案例段）══
   AI 产品比传统产品多出来的十件事：
     模型能力要先验证 · 人和 AI 要分工 · 失败要有兜底 · 数据决定上限 ·
     评测集要建 · 效果要与谁比 · 成本是边际的 · 合规要清查 ·
     上线要灰度 · 规则要人梳理。
   档位按"个人项目是否也需要"分：G1–G3 是个人项目也绕不开的（core），
   G4–G9 是有条件才填的（optional），G10 是企业级才用得上的（heavy）。
*/
const BLOCK_G = [
  {
    id: 'modelcap', no: 'G1', tier: 'core', aiTier: 'human', title: '模型能力验证',
    hint: '别等开发中期才发现模型干不了。原型阶段就得亲手跑一遍：用的什么模型、什么提示词、实测结果如何。这一栏的输入是"我真跑过"，不是"听说它能"。',
    type: 'area', rows: 5,
    ph: '例：\n模型：本地 7B + bge 检索\n任务：把 60 题问句映射到 5 类意图\n实测：L1 约 72%，混淆集中在"闲聊 vs 无效越界"两类的边界\n结论：分类够用；"该拒答"的边界靠规则补，不指望模型自己拿捏'
  },
  {
    id: 'humanloop', no: 'G2', tier: 'core', aiTier: 'partial', title: '人机分工',
    hint: 'AI 做哪一步、人在哪一步介入、AI 什么时候必须退让。涉及费用、不可逆操作、对外发送的，一律要人确认——这不是保守，是底线。',
    type: 'area', rows: 5,
    ph: '例：\nAI 干：解析意图、检索、草拟回复\n人干：确认金额类回复、确认对外发送\n退让条件：置信度低于阈值 / 命中"退款·投诉"类词 / 用户明确要求人工'
  },
  {
    id: 'fallback', no: 'G3', tier: 'core', aiTier: 'partial', title: '失败与兜底',
    hint: 'AI 不行的时候怎么办。三种都要写：答不出（说不说"不知道"）、答错（怎么发现）、系统挂（降级到哪一层）。核心原则一句话：不要让 AI 用幻觉硬答。',
    type: 'area', rows: 5,
    ph: '例：\n答不出：明确说"知识库未覆盖"，同时给转人工入口，不编\n答错：答复带出处，用户可点开核对；每周抽查 20 条\n系统挂：向量检索不可用时降级到关键词检索，并明示可能不准'
  },
  {
    id: 'datasource', no: 'G4', tier: 'optional', aiTier: 'partial', title: '数据来源与标注',
    hint: '数据从哪来、质量够不够——这是 AI 的命脉。有标注就写清标了多少、谁标、怎么保证一致。记住一条：标注准确率就是模型效果的上限，上限 95% 的标注做不出 96% 的模型。',
    type: 'area', rows: 5,
    ph: '例：\n来源：内部 FAQ 40 条 + 公开判决文书 + 门店会话 300 条\n标注：2 人交叉标注 2000 条，取交集，不一致处复核\n已知缺陷：长尾问题样本占比不足 5%'
  },
  {
    id: 'evalset', no: 'G5', tier: 'optional', aiTier: 'partial', title: '评测集建造',
    hint: '评测集怎么来、多大、怎么抽。经验值：至少 1000 条（大型业务 1 万条起）；对话类抽取避开大促与节假日；抽样推荐随机不去重；每条意图配"意图介绍 + 代表问 + 相似问"三件。',
    type: 'area', rows: 6,
    ph: '例：\n来源：真实日志 70% + 人工构造 30%\n规模：1200 条，覆盖 5 类意图\n抽样：随机不去重，剔除大促与节假日当周\n口径：启发式关键词命中，非人工标注、非生产数字'
  },
  {
    id: 'consistency', no: 'G6', tier: 'optional', aiTier: 'human', title: '一致性验证',
    hint: '效果好不好，跟谁比？跟真人比、跟旧版本比、跟基线比。至少测三类一致率：判断 / 打分 / 决策，目标 ≥90%，兜底 80%。写不出"跟谁比"，就等于没有验证。',
    type: 'area', rows: 5,
    ph: '例：\n对象：AI 筛选 vs 3 位真人的实际筛选结果\n规模：3 个场景 × 25 次真实样本\n结果：问题一致率 82%、打分一致率 76%\n结论：未达 90%，先补"能力模型/规则表"再重测'
  },
  {
    id: 'cost', no: 'G7', tier: 'optional', aiTier: 'partial', title: '成本口径',
    hint: 'AI 产品的成本是边际成本——用得越多花得越多。按"输入 + 输出 + 缓存命中"分开算一次调用的成本，再乘调用频次得单用户月成本。判据是相对的：省不省，看它换回多少商业价值。',
    type: 'area', rows: 5,
    ph: '例：\n单次：输入 3.2k tokens + 输出 0.4k，缓存命中约 60%\n单价：输入 X 元/百万、输出 Y 元/百万\n单用户月成本：约 Z 元（按日 20 次估）\n优化：高频问题走缓存；结构化任务换小模型'
  },
  {
    id: 'compliance', no: 'G8', tier: 'optional', aiTier: 'partial', title: '合规清查',
    hint: '验收四项里最容易被漏的一项。三件事必查：数据出境（说是私有化就不能调境外 API）、个人信息（有无合法性基础、是否最小必要）、AI 身份告知（对话类要告诉用户对面是 AI）。内容安全也要有风控。',
    type: 'area', rows: 5,
    ph: '例：\n数据出境：全部本地部署，无外呼\n个人信息：会话脱敏后入库，用户可申请删除\nAI 告知：对话首句标注"我是 AI 助手"\n内容安全：输出过敏感词库，命中转人工'
  },
  {
    id: 'rollout', no: 'G9', tier: 'optional', aiTier: 'partial', title: '上线与灰度',
    hint: '上线不是终点。顺序是：准备会（含客服/运营侧知识同步）→ 灰度 → 头 24–72 小时盯盘 → 持续优化。灰度要写回滚条件，监控要有具体指标，bad case 要有归口人。',
    type: 'area', rows: 5,
    ph: '例：\n灰度：先开 10% 流量，观察 3 天\n监控：首日盯准确率 / 转人工率 / P95 延迟\n回滚条件：准确率低于基线 5pp，或转人工率翻倍\n准备会：同步话术 + 知识库 + 值班表'
  },
  {
    id: 'rulecraft', no: 'G10', tier: 'heavy', aiTier: 'human', title: '规则梳理（主线框架）',
    hint: '这个场景要梳理的核心对象是什么？医疗是"主诉 → 槽位"，招聘评估是"岗位能力模型"，法务是"审查点清单"，客服是"业务流 + 对话状态"。模型负责泛化，规则负责兜底——梳理出来的规则往往才是真正的竞争力。',
    type: 'area', rows: 6,
    ph: '例：\n主线：主诉 → 槽位表\n已梳理：300 种主诉 × 每种 6–12 个槽位\n层级：一级槽位必问，二级槽位按回答触发\n冲突处理：金额类槽位被新回答推翻时，旧值作废并重问'
  }
];

/* ══ PM 必问（出自 product-audit；末 3 问为 AI 专项，来源见文件头）══
   不复制字段，只做映射：每一问指向"这份文档里哪一栏回答了它"。
   重复一遍字段会变成两处维护，迟早对不上。
*/
function _txt(doc, id, key) {
  const v = doc.sections[id];
  if (key) return v && typeof v === 'object' ? String(v[key] || '').trim() : '';
  return typeof v === 'string' ? v.trim() : '';
}
function _roleAnswered(doc, roleId) {
  const row = (doc.sections.stakeholders || []).find(r => r.role === roleId);
  return !!(row && String(row.response || '').trim());
}

const PM_QUESTIONS = [
  { tier: 'core', q: '这是什么？给谁用？解决什么问题？', where: 'A1 定位三问 · B1 一句话是什么 · B4 给谁用',
    probe: d => _txt(d, 'positioning').length > 0 && _txt(d, 'overview').length > 0 },
  { tier: 'optional', q: '用户现在怎么解决这个问题？', where: 'B5 现有方案与不足 · A3 竞品',
    probe: d => _txt(d, 'existing').length > 0 || liveRows(d, 'competitors').length > 0 },
  { tier: 'optional', q: '为什么用你的，而不是替代方案？', where: 'A3 竞品表的「它哪里不行」那一列',
    probe: d => liveRows(d, 'competitors').filter(r => String(r.gap || '').trim()).length > 0 },
  { tier: 'optional', q: '用户会为这个付钱吗？付多少？', where: 'B7 约束（写明商业前提）· E2 路线图',
    probe: d => _txt(d, 'constraints').length > 0 },
  { tier: 'optional', q: '用户第一次感受到价值是什么时候？', where: 'B8 关键用例（写清"什么算成功"）',
    probe: d => _txt(d, 'usecases').length > 0 },
  { tier: 'core', q: '用户会回来吗？为什么？', where: 'B11 失败判据 · E1 验证方案',
    probe: d => _txt(d, 'failure').length > 0 || liveRows(d, 'validation').length > 0 },
  { tier: 'heavy', q: '用户会推荐给朋友吗？为什么？', where: 'C1 里「运营 / 市场」那张卡',
    probe: d => _roleAnswered(d, 'ops') },
  { tier: 'heavy', q: '如果只能保留一个功能，是哪个？', where: 'A5 KANO 分层（基础型优先保）· A6 RICE',
    probe: d => liveRows(d, 'kano').length > 0 || liveRows(d, 'rice').length > 0 },
  { tier: 'optional', q: '你花了多少时间、资源？换来了什么？', where: 'B7 约束 · E3 复盘的结论那栏',
    probe: d => _txt(d, 'constraints').length > 0 || _txt(d, 'retro', 'result').length > 0 },
  { tier: 'optional', q: '下一步最重要的决定是什么？', where: 'C3 裁决三件套的「下一步」· E2 路线图',
    probe: d => _txt(d, 'decisions', 'next').length > 0 || liveRows(d, 'roadmap').length > 0 },
  { tier: 'core', q: '模型到底干不干得了这件事？你亲手验过吗？', where: 'G1 模型能力验证',
    probe: d => /实测|试过|跑了|测试过|验证过/.test(_txt(d, 'modelcap')) },
  { tier: 'core', q: 'AI 出错时谁兜底？人从哪一步介入？', where: 'G2 人机分工 · G3 失败与兜底',
    probe: d => _txt(d, 'humanloop').length > 0 && _txt(d, 'fallback').length > 0 },
  { tier: 'optional', q: '效果跟谁比？合规三项查了吗？', where: 'G6 一致性验证 · G8 合规清查',
    probe: d => _txt(d, 'consistency').length > 0 || _txt(d, 'compliance').length > 0 }
];

/* ══ 六段审视（product-audit 四阶段 + 反馈闭环 + AI 专项）══════════════════════════════
   它不是打分器，只做两件事：把已有的证据摆出来，把缺的证据点名。
   判据一律写成"有 / 没有 / 只看到 X"，不写"合格 / 不合格"——
   工具看不见语境，给结论就越界了。
*/
function _evidenceKinds(doc) {
  return liveRows(doc, 'evidence')
    .map(r => String(r.kind || '').trim())
    .filter(Boolean);
}

const AUDIT_STAGES = [
  {
    id: 'positioning', tier: 'core', name: '一、定位检验',
    run: d => {
      const decl = _txt(d, 'positioning');
      const audience = _txt(d, 'audience');
      const gaps = liveRows(d, 'competitors').filter(r => String(r.gap || '').trim());
      const miss = [];
      if (!decl) miss.push('A1 定位三问没写');
      if (!audience) miss.push('B4 给谁用没写');
      if (!gaps.length) miss.push('A3 没写清竞品哪里不行（说不出差异，就等于没差异）');
      if (miss.length) return { level: miss.length >= 3 ? 'bad' : 'warn', verdict: '定位还不完整', missing: miss };

      // product-audit 点名的模糊定位红旗
      const blob = decl + ' ' + audience;
      const flags = [];
      if (/给所有人|面向所有|人人都|大众用户/.test(blob)) flags.push('「给所有人用」——等于没说给谁');
      if (/功能更全|功能最多/.test(blob)) flags.push('拿功能数量当差异化——用户不这么比');
      if (audience.length < 20) flags.push('目标用户只有 ' + audience.length + ' 字，通常抽象到没法验证');
      if (flags.length) return { level: 'warn', verdict: '有定位声明，但有红旗', missing: flags };
      return { level: 'ok', verdict: '定位、用户、差异化三样都在', missing: [] };
    }
  },
  {
    id: 'need', tier: 'core', name: '二、需求真伪',
    run: d => {
      const kinds = _evidenceKinds(d);
      if (!kinds.length)
        return {
          level: 'bad', verdict: '列不出任何行为证据——按 product-audit 的判据，这是「自嗨」',
          missing: ['F1 需求证据一条都没写。言语不算证据：「用户说想要」不写进这里']
        };
      const strong = kinds.filter(k => k === '有人为此付过钱' || k === '有人在用丑陋的替代方案');
      const medium = kinds.filter(k => k === '有人在社群里反复抱怨' || k === '用户主动找上门');
      if (strong.length) return { level: 'ok', verdict: `有 ${strong.length} 条强证据（付费 / 丑陋替代方案）`, missing: [] };
      if (medium.length) return {
        level: 'warn', verdict: `只有 ${medium.length} 条中等证据（抱怨 / 主动找上门），没有一条是"有人掏过钱"`,
        missing: ['product-audit：付费意愿那栏若全是"好用但太贵"，基本就是伪需求']
      };
      return { level: 'warn', verdict: '证据都归在「其他」类里，看不出是真需求', missing: [] };
    }
  },
  {
    id: 'priority', tier: 'heavy', name: '三、优先级与投入产出',
    run: d => {
      const imb = _txt(d, 'imbalance');
      const rice = liveRows(d, 'rice').filter(r => String(r.score || '').trim());
      const nongoal = _txt(d, 'nongoals');
      const miss = [];
      if (!imb) miss.push('F2 投入产出失衡没写');
      if (!rice.length) miss.push('A6 没算 RICE——没分数就没排序，只剩"我觉得"');
      if (!nongoal) miss.push('B3 非目标没写——不写就会一路加功能');
      if (miss.length) return { level: miss.length >= 3 ? 'bad' : 'warn', verdict: '投入产出的账没算', missing: miss };
      return { level: 'ok', verdict: `排了 ${rice.length} 项，非目标也写了`, missing: [] };
    }
  },
  {
    id: 'journey', tier: 'heavy', name: '四、用户旅程与增长',
    run: d => {
      const rows = liveRows(d, 'journey').filter(r => String(r.now || '').trim());
      if (!rows.length)
        return {
          level: 'bad', verdict: '六个阶段一个都没填——说明还没有真实用户走过这条路',
          missing: ['这不是"待补"，是当前的实际状态。product-audit 的判断：还没到能谈增长的阶段，别急着优化']
        };
      const reached = rows.map(r => r.stage);
      const missing = [];
      if (!reached.includes('持续使用')) missing.push('「持续使用」没填——留存这一环是空的');
      if (!reached.includes('推荐给别人')) missing.push('「推荐给别人」没填——没有自然传播');
      if (missing.length) return { level: 'warn', verdict: `走到「${reached[reached.length - 1]}」就断了`, missing };
      return { level: 'ok', verdict: '六段都有内容', missing: [] };
    }
  },
  {
    id: 'loop', tier: 'heavy', name: '五、反馈闭环',
    run: d => {
      const l = d.sections.loop || {};
      const channel = String(l.channel || '').trim();
      const adopt = String(l.adopt || '').trim();
      if (!channel) return { level: 'bad', verdict: '没有反馈渠道——做之前不知道用户要什么，做之后不知道用户满不满意', missing: ['F4 的「反馈从哪来」是空的'] };
      const miss = [];
      if (!adopt) miss.push('「反馈怎么被处理」没写——收上来没人看，等于没收');
      if (/没有|暂无|无$/.test(channel)) return { level: 'warn', verdict: '明说没有反馈渠道——这是诚实的，但闭环确实不成立', missing: miss };
      return { level: miss.length ? 'warn' : 'ok', verdict: '有反馈渠道', missing: miss };
    }
  },
  {
    id: 'ai', tier: 'core', name: '六、AI 专项',
    run: d => {
      // 判断"这是不是 AI 项目"：看 G 块有没有内容。
      // G 块全空 → 当成非 AI 项目，不报警（v4 的原则：不检查你没选择填的东西）。
      const gKeys = ['modelcap', 'humanloop', 'fallback', 'datasource', 'evalset', 'consistency', 'cost', 'compliance', 'rollout', 'rulecraft'];
      const filled = gKeys.filter(k => {
        const v = d.sections[k];
        return typeof v === 'string' && v.trim();
      });
      const constConflicts = checkConstitution(d);
      if (constConflicts.length) {
        return { level: 'bad', verdict: '[CRITICAL 宪章冲突] 约束与方案互相打架', missing: constConflicts };
      }
      if (!filled.length) return { level: 'ok', verdict: '没填 AI 专项——非 AI 项目可忽略这一段', missing: [] };

      // AI 项目：查三件最容易返工的核心
      const missing = [];
      if (!String(d.sections.modelcap || '').trim()) missing.push('G1 模型能力验证没写——模型到底干不干得了，你亲手验过吗');
      if (!String(d.sections.humanloop || '').trim()) missing.push('G2 人机分工没写——AI 出错谁兜底、人从哪步介入');
      if (!String(d.sections.fallback || '').trim()) missing.push('G3 失败与兜底没写——答不出 / 答错 / 系统挂分别怎么办');

      if (missing.length >= 2) return { level: 'bad', verdict: `AI 三件核心（能力验证 / 人机分工 / 失败兜底）缺 ${missing.length} 件`, missing };
      if (missing.length) return { level: 'warn', verdict: 'AI 三件核心缺一件', missing };
      return { level: 'ok', verdict: 'AI 三件核心都写了（另有 ' + (filled.length) + ' 栏 AI 专项已填）', missing: [] };
    }
  }
];

/** 跑全部审视段，返回结果数组 + 汇总。
 *
 *  空白文档直接短路：还没写就判"各段全塌""这是自嗨"，跟前面修掉的三处
 *  是同一个毛病——**空状态被当成有内容来处理**。这里改成如实说"还没开始"。
 */
function runAudit(doc) {
  if (fillStats(doc).blank) return { blank: true, results: [], bad: 0, warn: 0, ok: 0 };
  const results = AUDIT_STAGES.filter(s => tierVisible(s.tier)).map(s => {
    let r;
    try { r = s.run(doc); } catch (e) { r = { level: 'warn', verdict: '审视出错：' + e.message, missing: [] }; }
    // tier 要带出来：调用方（测试、报告）得知道这一段属哪档，
    // 否则分不清"这段没跑"和"这段跑出来是空的"
    return { id: s.id, tier: s.tier, name: s.name, level: r.level, verdict: r.verdict, missing: r.missing || [] };
  });
  const bad = results.filter(r => r.level === 'bad').length;
  const warn = results.filter(r => r.level === 'warn').length;
  const ok = results.filter(r => r.level === 'ok').length;
  // blank 两条路径都要给：只在短路那条给的话，调用方读到的会是 undefined，
  // 而 `undefined === false` 是假——renderOverview 就会走错分支。
  return { blank: false, results, bad, warn, ok };
}

/* ══ 多方要求模拟：8 张角色卡（每张都先告诉你会被问什么）══════ */
const ROLES = [
  {
    id: 'user', who: '用户 / 客户', care: '我的任务到底被解决了没有',
    ask: '你替我把这件事办成了吗？',
    doubt: '这解决我什么问题？为什么比我现在用的强 10 倍，而不是强 10%？'
  },
  {
    id: 'boss', who: '老板 / 业务方', care: '商业回报、北极星指标、投入产出',
    ask: '给我一个值得投的理由和时间表。',
    doubt: '为什么是现在做？不做会怎样？竞对做了吗？'
  },
  {
    id: 'eng', who: '工程', care: '可行性、技术债、边界情况',
    ask: '把异常路径和数据来源说清楚。',
    doubt: '失败态是什么？空态呢？这数据从哪来、谁维护？'
  },
  {
    id: 'design', who: '设计', care: '一致性、用户心智模型',
    ask: '把状态和流程画出来。',
    doubt: '用户第几步会迷惑？空态和错误态长什么样？'
  },
  {
    id: 'algo', who: '算法 / 数据', care: '指标口径、评测集、归因',
    ask: '给出可复现的评测方案。',
    doubt: '这个提升是来自你的方案，还是随机波动？口径是什么？'
  },
  {
    id: 'ops', who: '运营 / 市场', care: 'GTM、卖点、留存转化',
    ask: '告诉我上线后谁用、怎么推。',
    doubt: '用户凭什么换用我们？上线第一天有多少人？'
  },
  {
    id: 'legal', who: '法务 / 合规（按需）', care: '数据来源、授权、责任边界',
    ask: '数据从哪来、有没有授权、出事谁担？',
    doubt: '这份数据你有权用吗？用户数据存哪儿、存多久？'
  },
  {
    id: 'sales', who: '销售 / 客服（按需）', care: '能不能卖、好不好解释、售后成本',
    ask: '一句话讲给客户听，怎么讲？',
    doubt: '客户问"为什么不准"的时候我怎么答？'
  }
];

/* ══ 自检：14 项。都是提醒，不是判决 ═══════════════════════════
   判定一律用「没看到 X」的措辞——工具只能看见文字，看不见你的脑子。
*/
const CHECKS = [
  {
    id: 'one-shot', tier: 'core', name: '一段话讲得清吗（铁律2）',
    run: d => {
      const t = (d.sections.overview || '').trim();
      if (!t) return ['empty', 'B1 还空着'];
      if (t.length > 140) return ['warn', `B1 有 ${t.length} 字。超过 140 字，多半是没想清楚，而不是说不完`];
      return ['ok', `${t.length} 字`];
    }
  },
  {
    id: 'measurable', tier: 'core', name: '目标可衡量（质量门2）',
    run: d => {
      const t = (d.sections.goals || '').trim();
      if (!t) return ['empty', 'B2 还空着'];
      if (!/\d/.test(t)) return ['warn', 'B2 里一个数字都没有。"改善体验"这种没法验收'];
      return ['ok', '看到了数字'];
    }
  },
  {
    id: 'nongoal-restart', tier: 'core', name: '非目标带原因 + 重启条件（铁律6）',
    run: d => {
      const t = (d.sections.nongoals || '').trim();
      if (!t) return ['empty', 'B3 还空着——这栏是最该填的'];
      const lines = t.split('\n').filter(l => l.trim());
      const noReason = lines.filter(l => !/因为|由于|为了|省|避免/.test(l)).length;
      const noRestart = lines.filter(l => !/如果|若|当|除非|再重开|才重开/.test(l)).length;
      if (noReason && noRestart) return ['warn', `${lines.length} 条非目标里，${noReason} 条没写原因、${noRestart} 条没写重启条件`];
      if (noRestart) return ['warn', `${noRestart} 条没写重启条件（什么时候会重新考虑）`];
      if (noReason) return ['warn', `${noReason} 条没写原因`];
      return ['ok', `${lines.length} 条都带了原因和重启条件`];
    }
  },
  {
    id: 'audience-specific', tier: 'optional', name: '角色够具体（质量门3）',
    run: d => {
      const t = (d.sections.audience || '').trim();
      if (!t) return ['empty', 'B4 还空着'];
      if (/^用户$|目标用户|所有人|大众|大家/.test(t) && t.length < 30)
        return ['warn', 'B4 里只有泛称。要具体到能叫出名字，或能说清岗位和处境'];
      if (t.length < 20) return ['warn', `B4 只有 ${t.length} 字，通常不够具体`];
      return ['ok', ''];
    }
  },
  {
    id: 'assumption-src', tier: 'optional', name: '假设都挂了来源（铁律4）',
    run: d => {
      const rows = (d.sections.assumptions || []).filter(r => (r.claim || '').trim());
      if (!rows.length) return ['empty', 'B6 还没写假设'];
      const bad = rows.filter(r => !(r.source || '').trim());
      if (bad.length) return ['warn', `${bad.length}/${rows.length} 条假设没挂来源。挂不上的就写"猜的"，但别当实测用`];
      return ['ok', `${rows.length} 条都有来源`];
    }
  },
  {
    id: 'metric-cmd', tier: 'optional', name: '数字都有复现命令（质量门7）',
    run: d => {
      const rows = (d.sections.metrics || []).filter(r => (r.value || '').trim());
      if (!rows.length) return ['empty', 'B10 还没写口径'];
      const bad = rows.filter(r => !(r.cmd || '').trim());
      if (bad.length) return ['warn', `${bad.length}/${rows.length} 个数字没配复现命令。配不出来的就别写进来`];
      return ['ok', `${rows.length} 个数字都配了命令`];
    }
  },
  {
    id: 'competitors-2', tier: 'optional', name: '竞品至少 2 个（决策链②）',
    run: d => {
      const rows = (d.sections.competitors || []).filter(r => (r.name || '').trim());
      if (!rows.length) return ['empty', 'A3 还没写竞品'];
      if (rows.length < 2) return ['warn', `只写了 ${rows.length} 个。决策链②的退出标准是至少 2 个`];
      const gapMissing = rows.filter(r => !(r.gap || '').trim()).length;
      if (gapMissing) return ['warn', `${rows.length} 个竞品，${gapMissing} 个没写"哪里不行"`];
      return ['ok', `${rows.length} 个竞品，都写了不足`];
    }
  },
  {
    id: 'kano-tag', tier: 'heavy', name: 'KANO 每项有标签（决策链④）',
    run: d => {
      const rows = (d.sections.kano || []).filter(r => (r.feat || '').trim());
      if (!rows.length) return ['empty', 'A5 还没分层'];
      const bad = rows.filter(r => !(r.tag || '').trim());
      if (bad.length) return ['warn', `${bad.length}/${rows.length} 项没贴 KANO 标签`];
      const basic = rows.filter(r => r.tag === '基础型').length;
      if (!basic) return ['warn', '一项基础型都没有——通常是没分层，全按"亮点"算的'];
      return ['ok', `${rows.length} 项已分层（基础型 ${basic}）`];
    }
  },
  {
    id: 'rice-score', tier: 'heavy', name: '排序有分数（决策链⑤）',
    run: d => {
      const rows = (d.sections.rice || []).filter(r => (r.item || '').trim());
      if (!rows.length) return ['empty', 'A6 还没排序'];
      const bad = rows.filter(r => !(r.score || '').trim());
      if (bad.length) return ['warn', `${bad.length}/${rows.length} 项没算 RICE。不算分数，排序就只是"我觉得"`];
      return ['ok', `${rows.length} 项已排序`];
    }
  },
  {
    id: 'stakeholder-all', tier: 'heavy', name: '每方都被回应过（§1.5）',
    run: d => {
      const rows = d.sections.stakeholders || [];
      const core = ROLES.filter(r => r.id !== 'legal' && r.id !== 'sales');
      const answered = core.filter(r => {
        const row = rows.find(x => x.role === r.id);
        return row && (row.response || '').trim();
      });
      if (!answered.length) return ['empty', 'C1 一个角色都还没回应'];
      if (answered.length < core.length)
        return ['warn', `${answered.length}/${core.length} 个核心角色回应了。没被挑战过的方案，等于没模拟`];
      return ['ok', `${core.length} 个核心角色都回应了`];
    }
  },
  {
    id: 'stakeholder-verdict', tier: 'heavy', name: '裁决有明确结论（禁止和稀泥）',
    run: d => {
      const rows = (d.sections.stakeholders || []).filter(r => (r.response || '').trim());
      if (!rows.length) return ['empty', 'C1 还没有可裁决的内容'];
      const bad = rows.filter(r => !(r.verdict || '').trim());
      if (bad.length) return ['warn', `${bad.length} 条回应没给裁决。挂了要求却不裁，等于没处理`];
      return ['ok', `${rows.length} 条都裁了`];
    }
  },
  {
    id: 'conflict', tier: 'heavy', name: '冲突摆上桌了（§1.5 第 3 步）',
    run: d => {
      const rows = (d.sections.conflicts || []).filter(r => (r.conflict || '').trim());
      if (!rows.length) {
        // 整份文档还没起步时不能喊"和稀泥"——还没开始模拟，谈不上和稀泥。
        // 这条以前是空白文档上唯一报 warn 的（其余都老实报"未填"）。
        if (fillStats(d).blank) return ['empty', 'C2 还没写——等前面填得差不多了再回来'];
        return ['warn', 'C2 是空的。各方要求之间一定有矛盾（比如运营要实时数字、工程要离线异步）——一条都列不出来，说明没真模拟，是和稀泥'];
      }
      const bad = rows.filter(r => !(r.verdict || '').trim());
      if (bad.length) return ['warn', `${bad.length} 条冲突没写裁决、也没写被否的选项`];
      return ['ok', `${rows.length} 条冲突已裁决`];
    }
  },
  {
    id: 'failure-criteria', tier: 'core', name: '失败判据写得能认（B11）',
    run: d => {
      const t = (d.sections.failure || '').trim();
      if (!t) return ['empty', 'B11 还空着——不写失败判据的项目，最后都算"成功"'];
      if (!/\d|天|周|月|次|秒/.test(t)) return ['warn', 'B11 里没有可判定的量（时间/次数/阈值），将来没法对照'];
      return ['ok', ''];
    }
  },
  {
    id: 'tradeoff', tier: 'heavy', name: '权衡写明了（质量门4）',
    run: d => {
      const verdicts = (d.sections.conflicts || []).map(r => r.verdict || '').filter(s => s.trim());
      const dec = (d.sections.decisions || {}).decision || '';
      const blob = verdicts.join(' ') + ' ' + dec;
      if (!blob.trim()) return ['empty', '还没有裁决可查'];
      // 只看有没有写"放弃了什么"。选了 A 却不说放弃 B 的代价，那就是选项罗列
      if (!/放弃|被否|不选|舍弃|牺牲|代价|换取|换来|砍掉|不做/.test(blob))
        return ['warn', '看不到取舍。只写了选什么，没写放弃了什么——质量门第 4 条要的是「推荐项 + 取舍」，不是选项罗列'];
      return ['ok', ''];
    }
  },
  {
    id: 'roadmap', tier: 'optional', name: '路线图三要素（决策链⑤）',
    run: d => {
      const rows = liveRows(d, 'roadmap');
      if (!rows.length) return ['empty', 'E2 还没排路线图'];
      const label = { owner: '负责人', metric: '成功指标', window: '时间窗' };
      const miss = [];
      ['owner', 'metric', 'window'].forEach(k => {
        const n = rows.filter(r => !String(r[k] || '').trim()).length;
        if (n) miss.push(`${n} 条缺${label[k]}`);
      });
      if (miss.length) return ['warn', `${rows.length} 条路线里，${miss.join('、')}`];
      const now = rows.filter(r => r.when === 'Now').length;
      if (!now) return ['warn', '排了 ' + rows.length + ' 条，一条 Now 都没有——全是"以后做"就不叫排期'];
      return ['ok', `${rows.length} 条（Now ${now}）`];
    }
  },
  {
    id: 'validation', tier: 'optional', name: '关键假设有验证方案（决策链⑦）',
    run: d => {
      const hypotheses = liveRows(d, 'assumptions').length;
      const plans = liveRows(d, 'validation').length;
      if (!plans) return ['empty', hypotheses ? `E1 还空着，而 B6 有 ${hypotheses} 条假设没验证方案` : 'E1 还空着'];
      if (!hypotheses) return ['ok', `${plans} 条验证方案`];
      if (plans < hypotheses)
        return ['warn', `B6 有 ${hypotheses} 条假设，E1 只有 ${plans} 条验证方案。没覆盖到的那几条，最后会变成"当时觉得没问题"`];
      return ['ok', `${plans} 条验证方案，覆盖 ${hypotheses} 条假设`];
    }
  },
  {
    id: 'retro', tier: 'heavy', name: '复盘有结论、有下一步（决策链⑧）',
    run: d => {
      const r = d.sections.retro || {};
      const result = String(r.result || '').trim();
      const nextRound = String(r.nextRound || '').trim();
      if (!result && !nextRound) return ['empty', 'E3 还空着'];
      if (!result) return ['warn', 'E3 缺「对照成功指标的结论」'];
      // 结论要么带数，要么明说还没有数据。写"还行""差不多"不算
      if (!/\d|尚无|没有数据|未开始|还没/.test(result))
        return ['warn', 'E3 的结论既没有量、也没写"尚无数据"。⑧ 的退出标准要求「有量化结论 + 下轮行动项」'];
      if (!nextRound) return ['warn', 'E3 缺「下轮机会」'];
      return ['ok', ''];
    }
  },
  {
    id: 'antipattern', tier: 'core', name: '反模式关键词扫描',
    run: d => {
      const all = Object.entries(d.sections)
        .map(([_k, v]) => Array.isArray(v) ? v.map(r => Object.values(r).join(' ')).join(' ') : (typeof v === 'string' ? v : ''))
        .join(' ');
      // 空文档上扫不出反模式词，那是"没东西可扫"，不是"扫过且干净"。
      // 不加这道判断，这行会在白卷上报 ✓ —— 又是一个不会失败的度量。
      if (all.replace(/\s/g, '').length < 80)
        return ['empty', '还没写够内容，没什么可扫的'];
      const hits = [];
      if (/给所有人|面向所有|人人都/.test(all)) hits.push('自嗨式定位（"给所有人用"）');
      if (/功能更全|功能最多|比\S+更全/.test(all)) hits.push('拿功能数量当差异化');
      if (/提升用户体验|更好的体验|体验更佳/.test(all)) hits.push('空泛目标（"提升体验"）');
      if (/未来可能|也许可以|顺便也|反正不难/.test(all)) hits.push('范围蔓延话术');
      if (/先进|前沿|高大上/.test(all) && /技术|架构|算法/.test(d.sections.goals || '')) hits.push('技术成就感驱动写在目标里');
      if (!hits.length) return ['ok', '没扫到典型反模式词'];
      return ['warn', hits.join('；') + '。关键词扫描，工具看不见语境，你自己判断'];
    }
  },
  {
    id: 'ai-modelcap', tier: 'core', name: 'AI：模型能力验过吗',
    run: d => {
      const t = (d.sections.modelcap || '').trim();
      const anyAI = ['humanloop', 'fallback', 'datasource', 'evalset'].some(k => (d.sections[k] || '').trim());
      if (!t) return anyAI
        ? ['warn', 'G1 空着——别的 AI 栏都写了，却没写"模型到底干不干得了"。这是最容易返工的一处']
        : ['empty', 'G1 还空着'];
      if (!/实测|试过|跑了|测试过|验证过/.test(t))
        return ['warn', 'G1 里没有实测痕迹。写"模型支持 XX 能力"不算验证，要写你真跑出来什么结果'];
      return ['ok', '有实测痕迹'];
    }
  },
  {
    id: 'ai-humanloop', tier: 'core', name: 'AI：人机分工与退让条件',
    run: d => {
      const t = (d.sections.humanloop || '').trim();
      if (!t) return ['empty', 'G2 还空着'];
      if (!/人工|转人工|人确认|人审核|人复核|人来|介入/.test(t))
        return ['warn', 'G2 没写"人"在哪一步介入。没有人工闸门的 AI 产品，等于把风险全交给模型'];
      return ['ok', '写了人工环节'];
    }
  },
  {
    id: 'ai-fallback', tier: 'core', name: 'AI：失败兜底（不硬答）',
    run: d => {
      const t = (d.sections.fallback || '').trim();
      if (!t) return ['empty', 'G3 还空着'];
      const miss = [];
      if (!/不知道|无法回答|未覆盖|拒答|转人工/.test(t)) miss.push('答不出时怎么办');
      if (!/降级|回退|兜底|备用/.test(t)) miss.push('系统挂时降级到哪');
      if (miss.length) return ['warn', 'G3 缺：' + miss.join('、')];
      return ['ok', '答不出与降级都写了'];
    }
  },
  {
    id: 'ai-compliance', tier: 'optional', name: 'AI：合规三项（出境/个人信息/AI告知）',
    run: d => {
      const t = (d.sections.compliance || '').trim();
      const anyAI = ['modelcap', 'fallback', 'datasource'].some(k => (d.sections[k] || '').trim());
      if (!t) return anyAI
        ? ['warn', 'G8 空着——这是验收四项里最常被漏的一项（数据出境 / 个人信息 / AI 身份告知）']
        : ['empty', 'G8 还空着'];
      const miss = [];
      if (!/出境|境内|本地部署|私有化/.test(t)) miss.push('数据出境');
      if (!/个人信息|隐私|脱敏|授权/.test(t)) miss.push('个人信息');
      if (!/告知|是 AI|AI 助手|智能助手|机器人|非真人/.test(t)) miss.push('AI 身份告知');
      if (miss.length) return ['warn', 'G8 缺：' + miss.join('、')];
      return ['ok', '三项都查了'];
    }
  },
  {
    id: 'ai-consistency', tier: 'optional', name: 'AI：效果跟谁比（一致性）',
    run: d => {
      const t = (d.sections.consistency || '').trim();
      const anyAI = ['modelcap', 'evalset', 'datasource'].some(k => (d.sections[k] || '').trim());
      if (!t) return anyAI
        ? ['warn', 'G6 空着——写了模型能力和评测集，却没说"效果跟谁比"。没有对照就不叫验证']
        : ['empty', 'G6 还空着'];
      if (!/真人|人工|基线|旧版|上一版|对照/.test(t))
        return ['warn', 'G6 没写对照对象。至少要跟"真人"或"基线/旧版本"比，否则数字说明不了什么'];
      return ['ok', '有对照对象'];
    }
  }
];

const BLOCKS = [
  { id: 'A', title: '立项', caption: '决策链 ①–⑤：定位 → 竞品 → 需求 → KANO → 排序', sections: BLOCK_A },
  { id: 'B', title: 'PRD', caption: '决策链 ⑥：研发可执行的单一事实源', sections: BLOCK_B },
  {
    id: 'C', title: '多方要求模拟', caption: '§1.5：定稿前必须跑。每方都要有要求 + 质疑，冲突摆上桌再裁决',
    sections: [
      { id: 'stakeholders', no: 'C1', tier: 'heavy', aiTier: 'partial', title: '各方要求与质疑', hint: '', type: 'roles' },
      {
        id: 'conflicts', no: 'C2', tier: 'heavy', aiTier: 'partial', title: '冲突矩阵', hint: '列出互相矛盾的要求对。裁决要写明「被否的选项」和为什么——铁律 5 要求有观点、明权衡，不做 YES 机器。写不出冲突，通常不是没有冲突，是没敢写。',
        type: 'rows',
        columns: [
          { key: 'conflict', label: '冲突点', ph: '例：运营要实时数字，工程要离线异步' },
          { key: 'sideA', label: 'A 方要什么', ph: '' },
          { key: 'sideB', label: 'B 方要什么', ph: '' },
          { key: 'verdict', label: '裁决 + 被否的选项', ph: '例：选离线异步。放弃实时，理由是首版没人看实时数字' }
        ],
        warnEmpty: 'verdict'
      },
      {
        id: 'decisions', no: 'C3', tier: 'heavy', aiTier: 'partial', title: '裁决三件套',
        hint: '铁律 8：每次互动都以「决策 + 需验证假设 + 下一步」结尾。三样分开写，混在一起写会变成什么都没说。',
        type: 'triple',
        parts: [
          { key: 'decision', label: '修订决定', ph: '因为各方挑战，方案改了什么？' },
          { key: 'hypothesis', label: '待验证假设', ph: '下一步要靠什么证据来判断？' },
          { key: 'next', label: '下一步动作', ph: '谁、在什么时候、做什么？' }
        ]
      }
    ]
  },
  { id: 'E', title: '验证与复盘', caption: '决策链 ⑦–⑧：验证方案 → 路线图 → 复盘', sections: BLOCK_E },
  { id: 'F', title: '值不值得做', caption: 'product-audit 四阶段要审的东西：需求证据 → 投入产出失衡 → 用户旅程 → 反馈闭环', sections: BLOCK_F },
  { id: 'G', title: 'AI 专项', caption: 'AI 产品比传统产品多出来的十件事：模型能力验证 → 人机分工 → 失败兜底 → 数据与标注 → 评测集 → 一致性 → 成本 → 合规 → 灰度 → 规则梳理', sections: BLOCK_G }
];

const META_FIELDS = [
  { key: 'project', label: '项目名' },
  { key: 'status', label: '状态', ph: '想法 / 在做 / 暂停 / 已放弃' },
  { key: 'author', label: '作者' }
];

/* ── 存储 ─────────────────────────────────────────────── */
let store = { docs: {}, current: null };
let saveTimer = null;

function today() {
  const d = new Date();
  const p = n => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())}`;
}

function blankRow(section) {
  const r = {};
  section.columns.forEach(c => { r[c.key] = ''; });
  return r;
}

function blankSections() {
  const s = {};
  BLOCKS.forEach(b => b.sections.forEach(sec => {
    if (sec.type === 'rows') {
      // sec.seed 是一组预置行（如用户旅程的六个固定阶段）：
      // 先取全空行，再把预置值盖上去，免得用户手打固定部分还打错。
      const seed = Array.isArray(sec.seed) && sec.seed.length ? sec.seed : [{}];
      s[sec.id] = seed.map(o => Object.assign(blankRow(sec), o));
    }
    else if (sec.type === 'roles') s[sec.id] = ROLES.map(r => ({ role: r.id, response: '', verdict: '' }));
    else if (sec.type === 'triple') {
      // 必须按 sec.parts 生成键：本类型不止一处（C3 裁决三件套、E3 复盘），
      // 早先这里写死了 decision/hypothesis/next，加第二处会直接把键串掉。
      const t = {};
      (sec.parts || []).forEach(p => { t[p.key] = ''; });
      s[sec.id] = t;
    }
    else s[sec.id] = '';
  }));
  return s;
}

function blankDoc(name) {
  return {
    v: SCHEMA_V,
    meta: { project: name || '未命名项目', status: '想法', author: '', created: today(), updated: today() },
    sections: blankSections()
  };
}

/* v1 存档缺的栏目补上，已有内容不动 */
function migrate(doc) {
  if (!doc || typeof doc !== 'object') return null;
  if (!doc.sections) doc.sections = {};
  const fresh = blankSections();
  Object.keys(fresh).forEach(k => {
    if (doc.sections[k] === undefined) doc.sections[k] = fresh[k];
  });
  // roles：按固定角色补全
  if (!Array.isArray(doc.sections.stakeholders)) doc.sections.stakeholders = fresh.stakeholders;
  else {
    const byRole = {};
    doc.sections.stakeholders.forEach(r => { if (r && r.role) byRole[r.role] = r; });
    doc.sections.stakeholders = ROLES.map(r => byRole[r.id] || { role: r.id, response: '', verdict: '' });
  }
  // triple 类栏目（C3 裁决三件套、E3 复盘）逐字段补齐：老存档可能少了新加的段落
  allSections().filter(s => s.type === 'triple').forEach(sec => {
    const cur = doc.sections[sec.id];
    if (!cur || typeof cur !== 'object' || Array.isArray(cur)) {
      doc.sections[sec.id] = fresh[sec.id];
      return;
    }
    (sec.parts || []).forEach(p => {
      if (typeof cur[p.key] !== 'string') cur[p.key] = '';
    });
  });
  doc.v = SCHEMA_V;
  return doc;
}

/** 所有栏目的扁平列表（跨区块）。 */
function allSections() {
  return BLOCKS.reduce((acc, b) => acc.concat(b.sections), []);
}

function loadStore() {
  let raw = null, fromKey = null;
  try { raw = localStorage.getItem(STORE_KEY); } catch (_e) { /* 读不了就当没有 */ }
  if (!raw) {
    for (const k of LEGACY_KEYS) {
      try { raw = localStorage.getItem(k); } catch (_e) { raw = null; }
      if (raw) { fromKey = k; break; }
    }
    if (fromKey) setSaveState(`已从旧版（${fromKey}）迁移存档`);
  }
  if (raw) {
    try {
      const parsed = JSON.parse(raw);
      if (parsed && parsed.docs) {
        Object.keys(parsed.docs).forEach(k => { parsed.docs[k] = migrate(parsed.docs[k]); });
        store = parsed;
      }
    } catch (e) {
      setSaveState('本机存档读不出来（' + e.message + '）', true);
    }
  }
  if (!store.current || !store.docs[store.current]) {
    const name = '未命名项目';
    store.docs = { [name]: blankDoc(name) };
    store.current = name;
  }
  seedFromWindow();
}

/** 把内置种子文档（seed_docs.js 暴露的 window.SEED_DOCS）收进本机存档。
 *  只加不覆盖：同名不重复；用户删过的（seeded 标记）不复活。
 *  若当前文档还是一张没动过的白卷，落种子后把 current 指向它——
 *  打开就能看到，不需要任何导入动作（2026-09-26：用户两次反馈"要显示在这里"）。 */
function seedFromWindow() {
  const seeds = window.SEED_DOCS || null;
  if (!seeds) return;
  store.seeded = store.seeded || {};
  let added = false;
  Object.keys(seeds).forEach(name => {
    const seed = seeds[name];
    const seedRev = seed && seed.meta && seed.meta.seedRev;
    const existing = store.docs[name];
    if (existing) {
      store.seeded[name] = true;
      const curRev = existing.meta && existing.meta.seedRev;
      // 若浏览器 localStorage 缓存了旧版内置文档（如早先未脱敏版本），按 seedRev 强制刷新
      if (seedRev && curRev !== seedRev) {
        const refreshed = migrate(JSON.parse(JSON.stringify(seed)));
        if (refreshed) {
          store.docs[name] = refreshed;
          added = true;
        }
      }
      return;
    }
    if (store.seeded[name]) return;              // 删过就别再回来
    const doc = migrate(JSON.parse(JSON.stringify(seed)));
    if (!doc) return;
    store.docs[name] = doc;
    store.seeded[name] = true;
    added = true;
  });
  if (!added) return;
  const cur = currentDoc();
  if (cur && fillStats(cur).blank) store.current = Object.keys(seeds)[0];
  persist();
}

function persist() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify(store));
    setSaveState('已保存 ' + new Date().toLocaleTimeString('zh-CN', { hour12: false }));
  } catch (e) {
    setSaveState('存不进去：' + e.message + '（请用「导出 JSON」手动备份）', true);
  }
}

function schedulePersist() {
  setSaveState('输入中…');
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => { touchUpdated(); persist(); renderGaps(); renderAudit(); renderChecks(); renderQuestions(); renderCritique(); renderReader(); }, DEBOUNCE_MS);
}

function touchUpdated() { const d = currentDoc(); if (d) d.meta.updated = today(); }
function currentDoc() { return store.docs[store.current]; }

/* ── 工具 ─────────────────────────────────────────────── */
function esc(s) {
  return String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function setSaveState(text, isError) {
  const el = document.getElementById('saveState');
  if (!el) return;
  el.textContent = text;
  el.classList.toggle('err', !!isError);
}
function flash(text, isError) {
  const el = document.getElementById('saveState');
  if (!el) return;
  el.textContent = text;
  el.classList.toggle('err', !!isError);
}
function rowsOf(doc, id) { return Array.isArray(doc.sections[id]) ? doc.sections[id] : []; }
function liveRows(doc, id) { return rowsOf(doc, id).filter(r => Object.values(r).some(v => String(v).trim())); }

/** 只算"用户自己写过的行"。
 *
 *  和 liveRows 的区别在**预置行**：用户旅程的六个阶段是工具预填的
 *  （stage 列有值），用 liveRows 一数就是 6 行"有内容"，
 *  于是刚新建的空文档也被算成"填了 1 栏"——面板就会跳过错导、
 *  直接列"接着填"，而实际上一个字都还没写。
 *
 *  判定：某格非空、且（该格不在预置里，或它的值被改过）。
 */
function userRows(doc, sec) {
  const rows = rowsOf(doc, sec.id);
  const seed = Array.isArray(sec.seed) ? sec.seed : null;
  if (!seed || !seed.length) return rows.filter(r => Object.values(r).some(v => String(v).trim()));
  return rows.filter((r, i) => {
    const base = seed[i] || {};
    return Object.keys(r).some(k => {
      const cur = String(r[k] || '').trim();
      if (!cur) return false;
      return Object.prototype.hasOwnProperty.call(base, k)
        ? cur !== String(base[k]).trim()
        : true;
    });
  });
}

/** 这一栏用户填过东西没有。
 *
 *  **全工具只有这一处判据**，别再各写各的——这个"空状态算不算有内容"
 *  的问题在检查面板、跨项目总览、缺哪栏三处各错过一次，
 *  根因就是每处都手写了一套。要改就改这里。
 */
function sectionHasContent(doc, sec) {
  const v = doc.sections[sec.id];
  if (sec.type === 'rows') return userRows(doc, sec).length > 0;
  if (sec.type === 'roles') return (v || []).some(r => String(r.response || '').trim());
  if (sec.type === 'triple') return (sec.parts || []).some(p => String((v || {})[p.key] || '').trim());
  return String(v || '').trim().length > 0;
}

/** 数填了几栏，并给出"整份文档还没起步"这个判断。
 *  blank 是给空状态用的：空白文档上不该报"这个问题很严重"，该报"还没开始"。 */
function fillStats(doc) {
  const secs = allSections();
  const filled = secs.filter(sec => sectionHasContent(doc, sec)).length;
  return {
    filled,
    total: secs.length,
    blank: filled === 0,
    pct: Math.round(filled / secs.length * 100)
  };
}

/* ── 渲染 ─────────────────────────────────────────────── */
function renderDocSelect() {
  const sel = document.getElementById('docSelect');
  sel.innerHTML = '';
  Object.keys(store.docs).sort().forEach(k => {
    const o = document.createElement('option');
    o.value = k; o.textContent = k;
    if (k === store.current) o.selected = true;
    sel.appendChild(o);
  });
}

function renderToc() {
  const box = document.getElementById('tocList');
  box.innerHTML = '';
  BLOCKS.forEach(b => {
    const h = document.createElement('div');
    h.className = 'toc-block';
    h.textContent = `${b.id} · ${b.title}`;
    box.appendChild(h);
    b.sections.filter(s => tierVisible(s.tier)).forEach(s => {
      const a = document.createElement('a');
      a.href = '#sec-' + s.id;
      a.title = `${TIER_LABEL[s.tier] || ''}：${s.title}`;
      // 目录里用一个小色块标档位——实心=必填、灰=按需、虚线圈=可选
      a.innerHTML = `<span class="toc-tier toc-tier-${esc(s.tier)}"></span>${esc(s.no)} ${esc(s.title)}`;
      box.appendChild(a);
    });
  });
  const h = document.createElement('div');
  h.className = 'toc-block';
  h.textContent = 'D · 自检';
  box.appendChild(h);
  [['sec-questions', 'D1 PM 必问 ' + PM_QUESTIONS.length + ' 问'], ['sec-audit', 'D2 产品审视'], ['sec-check', 'D3 自动检查']].forEach(([id, label]) => {
    const a = document.createElement('a');
    a.href = '#' + id;
    a.textContent = label;
    box.appendChild(a);
  });
}

function renderMeta() {
  const d = currentDoc();
  META_FIELDS.forEach(f => {
    const el = document.getElementById('meta-' + f.key);
    if (el) el.value = d.meta[f.key] || '';
  });
  const upd = document.getElementById('metaUpdated');
  if (upd) upd.textContent = d.meta.updated || '—';
}

function buildRoles(sec) {
  const doc = currentDoc();
  const rows = doc.sections[sec.id] || [];
  const wrap = document.createElement('div');
  wrap.className = 'roles';

  ROLES.forEach(role => {
    const row = rows.find(r => r.role === role.id) || { role: role.id, response: '', verdict: '' };
    const card = document.createElement('div');
    card.className = 'role-card';

    const opt = role.id === 'legal' || role.id === 'sales';
    card.innerHTML =
      `<div class="role-head">
         <span class="role-who">${esc(role.who)}</span>
         ${opt ? '<span class="role-opt">按需</span>' : ''}
         <span class="role-care">最关心：${esc(role.care)}</span>
       </div>
       <div class="role-say">
         <div><span class="say-tag">他会要求</span>${esc(role.ask)}</div>
         <div><span class="say-tag say-doubt">他会质疑</span>${esc(role.doubt)}</div>
       </div>
       <div class="role-inputs">
         <label class="role-field">
           <span>我方的回应</span>
           <textarea rows="2" data-role="${role.id}" data-rolefield="response"
             placeholder="别写「已沟通」，写你打算怎么答">${esc(row.response || '')}</textarea>
         </label>
         <label class="role-field role-verdict">
           <span>裁决</span>
           <select data-role="${role.id}" data-rolefield="verdict">
             <option value="">— 还没裁 —</option>
             <option value="采纳"${row.verdict === '采纳' ? ' selected' : ''}>采纳</option>
             <option value="部分采纳"${row.verdict === '部分采纳' ? ' selected' : ''}>部分采纳</option>
             <option value="否决"${row.verdict === '否决' ? ' selected' : ''}>否决</option>
           </select>
         </label>
       </div>`;
    wrap.appendChild(card);
  });
  return wrap;
}

function buildTriple(sec) {
  const doc = currentDoc();
  const val = doc.sections[sec.id] || {};
  const wrap = document.createElement('div');
  wrap.className = 'triple';
  sec.parts.forEach(p => {
    const l = document.createElement('label');
    l.className = 'triple-item';
    l.innerHTML = `<span>${esc(p.label)}</span>
      <textarea rows="3" data-triple="${sec.id}" data-part="${p.key}" placeholder="${esc(p.ph || '')}">${esc(val[p.key] || '')}</textarea>`;
    wrap.appendChild(l);
  });
  return wrap;
}

function renderRows(sec) {
  const wrap = document.getElementById('rows-' + sec.id);
  const rows = currentDoc().sections[sec.id] || [];
  wrap.innerHTML = '';

  const head = document.createElement('div');
  head.className = 'row row-head';
  sec.columns.forEach(c => {
    const cell = document.createElement('div');
    cell.className = 'cell';
    cell.textContent = c.label;
    head.appendChild(cell);
  });
  const cd = document.createElement('div');
  cd.className = 'cell cell-del';
  head.appendChild(cd);
  wrap.appendChild(head);

  rows.forEach((row, i) => {
    const r = document.createElement('div');
    r.className = 'row';
    sec.columns.forEach(c => {
      const cell = document.createElement('div');
      cell.className = 'cell';
      let input;
      if (c.type === 'select') {
        input = document.createElement('select');
        (c.options || []).forEach(o => {
          const op = document.createElement('option');
          op.value = o; op.textContent = o || '—';
          if ((row[c.key] || '') === o) op.selected = true;
          input.appendChild(op);
        });
      } else {
        input = document.createElement('input');
        input.type = 'text';
        input.placeholder = c.ph || '';
        input.value = row[c.key] || '';
      }
      input.dataset.rowSec = sec.id;
      input.dataset.rowIdx = i;
      input.dataset.col = c.key;
      if (sec.id === 'rice' && c.key === 'score') {
        input.readOnly = true;
        input.title = '自动按 (触达 × 影响 × 信心) ÷ 费力 计算';
      }
      if (sec.warnEmpty === c.key) input.dataset.needsFilling = '1';
      cell.appendChild(input);
      r.appendChild(cell);
    });
    const del = document.createElement('div');
    del.className = 'cell cell-del';
    const b = document.createElement('button');
    b.className = 'btn btn-small btn-danger';
    b.textContent = '×';
    b.title = '删掉这一行';
    b.dataset.delRow = sec.id;
    b.dataset.rowIdx = i;
    del.appendChild(b);
    r.appendChild(del);
    wrap.appendChild(r);
  });
}

function renderSection(sec, _blockTitle) {
  const card = document.createElement('section');
  card.className = 'card';
  card.id = 'sec-' + sec.id;

  const head = document.createElement('div');
  head.className = 'card-head';
  const tierTitle = {
    core: '必填：不填就等于没立项',
    optional: '按需：有那个条件才填',
    heavy: '可选：个人项目基本用不上，填了也是空的',
  }[sec.tier] || '';
  const aiT = AI_TIP[sec.aiTier] || '';
  head.innerHTML =
    `<h2><span class="no">${esc(sec.no)}</span>${esc(sec.title)}` +
    `<span class="tier-chip tier-${esc(sec.tier)}" title="${esc(tierTitle)}">${esc(TIER_LABEL[sec.tier] || '')}</span>` +
    `<span class="ai-chip ai-${esc(sec.aiTier)}" title="${esc(aiT)}">${esc(AI_LABEL[sec.aiTier] || '')}</span>` +
    `<span class="warn-dot" id="warn-${sec.id}" title="有该填没填的地方"></span></h2>` +
    (sec.hint ? `<p class="hint">${esc(sec.hint)}</p>` : '');
  card.appendChild(head);

  if (sec.type === 'roles') {
    card.appendChild(buildRoles(sec));
  } else if (sec.type === 'triple') {
    card.appendChild(buildTriple(sec));
  } else if (sec.type === 'rows') {
    const wrap = document.createElement('div');
    wrap.className = 'rows';
    wrap.id = 'rows-' + sec.id;
    card.appendChild(wrap);
    const add = document.createElement('button');
    add.className = 'btn btn-small';
    add.textContent = '＋ 加一行';
    add.dataset.addRow = sec.id;
    card.appendChild(add);
  } else {
    const ta = document.createElement('textarea');
    ta.rows = sec.rows || 4;
    ta.placeholder = sec.ph || '';
    ta.dataset.sec = sec.id;
    ta.value = currentDoc().sections[sec.id] || '';
    card.appendChild(ta);
  }
  return card;
}

function renderForm() {
  const form = document.getElementById('form');
  form.innerHTML = '';

  const meta = document.createElement('div');
  meta.className = 'card meta-card';
  meta.id = 'metaBox';
  meta.innerHTML = '<div class="meta-grid">' + META_FIELDS.map(f =>
    `<label class="meta-item"><span>${esc(f.label)}</span>
      <input type="text" id="meta-${f.key}" data-meta="${f.key}" placeholder="${esc(f.ph || '')}"></label>`
  ).join('') + '<div class="meta-item meta-stamp"><span>最近改动</span><div id="metaUpdated">—</div></div></div>';
  form.appendChild(meta);

  BLOCKS.forEach(b => {
    const secs = b.sections.filter(s => tierVisible(s.tier));
    if (!secs.length) return;                 // 整块都被隐藏就不留分隔条
    const hidden = b.sections.length - secs.length;

    const bar = document.createElement('div');
    bar.className = 'block-bar';
    bar.innerHTML = `<span class="block-id">${esc(b.id)}</span><h2>${esc(b.title)}</h2><p>${esc(b.caption)}` +
      (hidden ? `　<button class="linkish" data-showall="${esc(b.id)}">这组还有 ${hidden} 栏是「可选」档，被过滤掉了——点开看</button>` : '') +
      '</p>';
    form.appendChild(bar);
    secs.forEach(sec => form.appendChild(renderSection(sec, b.title)));
  });

  const checkBar = document.createElement('div');
  checkBar.className = 'block-bar';
  checkBar.innerHTML = '<span class="block-id">D</span><h2>自检</h2><p>工具能看见文字，看不见你的脑子。下面每条都只是提醒。</p>';
  form.appendChild(checkBar);

  const qCard = document.createElement('section');
  qCard.className = 'card';
  qCard.id = 'sec-questions';
  qCard.innerHTML =
    '<div class="card-head"><h2><span class="no">D1</span>PM 必问 ' + PM_QUESTIONS.length + ' 问' +
    '<span class="warn-dot" id="warn-questions"></span></h2>' +
    '<p class="hint">这 ' + PM_QUESTIONS.length + ' 问不是新的栏目，是前面那些栏的另一种问法——所以这里只告诉你「哪一栏回答了它」。' +
    '判据来自 product-audit：有 3 个以上答不上来，说明定位还没清楚，先别往下做。</p></div>' +
    '<div id="questionList" class="question-list"></div>';
  form.appendChild(qCard);

  const aCard = document.createElement('section');
  aCard.className = 'card';
  aCard.id = 'sec-audit';
  aCard.innerHTML =
    '<div class="card-head"><h2><span class="no">D2</span>产品审视' +
    '<span class="warn-dot" id="warn-audit"></span></h2>' +
    '<p class="hint">出自 product-audit：审查流程四阶段（定位检验 / 需求真伪 / 优先级与投入产出 / 用户旅程与增长），' +
    '另按它的输出格式补一节反馈闭环，一共六段。它只做两件事：把已写的证据摆出来、把缺的证据点名——不给你打分，打分就越界了。</p></div>' +
    '<div id="auditList" class="audit-list"></div>';
  form.appendChild(aCard);

  const checkCard = document.createElement('section');
  checkCard.className = 'card';
  checkCard.id = 'sec-check';
  checkCard.innerHTML =
    '<div class="card-head"><h2><span class="no">D3</span>自动检查' +
    '<span class="warn-dot" id="warn-check"></span></h2>' +
    '<p class="hint">关键词与长度启发式，看得见文字、看不懂意思。报「通过」不代表写得好，只代表没踩到这些具体的坑。</p></div>' +
    '<div id="checkList" class="check-list"></div>';
  form.appendChild(checkCard);

  BLOCKS.forEach(b => b.sections.filter(s => s.type === 'rows' && tierVisible(s.tier)).forEach(renderRows));
  renderMeta();
  updateFilterButtons();
  renderGaps();
  renderAudit();
  renderChecks();
  renderQuestions();
}

const GAP_NEXT_MAX = 3;   // "接着填"最多列几条；其余折起来

function renderGaps() {
  const doc = currentDoc();
  const missing = [];   // 整栏空着：{no, title, block}
  const partial = [];   // 填了但有行级问题——这类是具体的，永远显示

  BLOCKS.forEach(b => b.sections.filter(sec => tierVisible(sec.tier)).forEach(sec => {
    const dot = document.getElementById('warn-' + sec.id);
    const has = sectionHasContent(doc, sec);     // 统一判据，别在这儿另写一套

    if (sec.type === 'roles') {
      const core = ROLES.filter(r => r.id !== 'legal' && r.id !== 'sales');
      const rows = doc.sections[sec.id] || [];
      const done = core.filter(r => {
        const row = rows.find(x => x.role === r.id);
        return row && (row.response || '').trim();
      }).length;
      // 黄点表示"开了头但没填完"，不是"这栏是空的"。
      // 后者对白卷的每一栏都成立，全亮等于没有信息。
      if (dot) dot.classList.toggle('on', done > 0 && done < core.length);
      if (done && done < core.length) partial.push(`${sec.no} ${sec.title}（${core.length - done} 方还没回应）`);
    } else if (sec.type === 'rows' && sec.warnEmpty) {
      const real = userRows(doc, sec);
      const bad = real.filter(r => !String(r[sec.warnEmpty] || '').trim());
      if (dot) dot.classList.toggle('on', bad.length > 0);
      if (bad.length) partial.push(`${sec.no} ${sec.title}（${bad.length} 行缺「${sec.columns.find(c => c.key === sec.warnEmpty).label}」）`);
    } else if (sec.type === 'triple') {
      const v = doc.sections[sec.id] || {};
      const parts = sec.parts || [];
      const filledParts = parts.filter(p => String(v[p.key] || '').trim()).length;
      if (dot) dot.classList.toggle('on', filledParts > 0 && filledParts < parts.length);
    } else if (dot) {
      dot.classList.toggle('on', false);
    }

    if (!has) missing.push({ no: sec.no, title: sec.title, block: b.title });
  }));

  const f = fillStats(doc);
  const el = document.getElementById('fillState');
  if (el) el.textContent = `填了 ${f.filled}/${f.total} 栏（${f.pct}%）`;

  const gl = document.getElementById('gapList');
  if (!gl) return;

  // 全填完
  if (!missing.length && !partial.length) {
    gl.innerHTML = '<div class="gap gap-ok">都填了</div>';
    return;
  }

  const html = [];

  if (f.blank) {
    // 一栏都没填：把 28 条全倒出来等于没有信息，只留一句该从哪开始。
    html.push('<div class="gap gap-hint">还没开始。从 <b>A1 定位三问</b> 填起——定位说不清，后面填了也白填。</div>');
  } else {
    const next = missing.slice(0, GAP_NEXT_MAX);
    if (next.length) {
      html.push('<div class="gap-sub">接着填</div>');
      next.forEach(m => html.push(`<div class="gap">${esc(m.no)} ${esc(m.title)}</div>`));
    }
  }

  // 行级问题始终显示：那是具体的、可操作的，被折叠掉就没人修了
  partial.forEach(p => html.push(`<div class="gap">${esc(p)}</div>`));

  // 其余按块折起来。目录就在上面，要看全的可以看那边。
  const shown = f.blank ? 0 : GAP_NEXT_MAX;
  const rest = missing.slice(shown);
  if (rest.length) {
    const byBlock = {};
    rest.forEach(m => { byBlock[m.block] = (byBlock[m.block] || 0) + 1; });
    const summary = Object.entries(byBlock).map(([k, n]) => `${k} ${n}`).join(' · ');
    html.push(
      `<details class="gap-more"><summary>另有 ${rest.length} 栏没填（${esc(summary)}）</summary>` +
      rest.map(m => `<div class="gap">${esc(m.no)} ${esc(m.title)}</div>`).join('') +
      '</details>'
    );
  }

  gl.innerHTML = html.join('');
}

function renderChecks() {
  const box = document.getElementById('checkList');
  if (!box) return;
  const doc = currentDoc();
  const results = CHECKS.filter(c => tierVisible(c.tier)).map(c => {
    let r;
    try { r = c.run(doc) || ['ok', '']; }
    catch (e) { r = ['warn', '检查出错：' + e.message]; }
    return { name: c.name, level: r[0], msg: r[1] || '' };
  });

  const nWarn = results.filter(r => r.level === 'warn').length;
  const nEmpty = results.filter(r => r.level === 'empty').length;
  // 卡头那个黄点：之前 HTML 里声明了却没人管，是个死元素
  const cdot = document.getElementById('warn-check');
  if (cdot) cdot.classList.toggle('on', nWarn > 0);
  const badge = document.getElementById('checkBadge');
  if (badge) {
    badge.textContent = nWarn ? `${nWarn} 处待想` : (nEmpty ? `${nEmpty} 栏未填` : '全过');
    badge.className = 'badge ' + (nWarn ? 'badge-warn' : (nEmpty ? 'badge-empty' : 'badge-ok'));
  }

  box.innerHTML = results.map(r => {
    const icon = r.level === 'ok' ? '✓' : (r.level === 'empty' ? '○' : '!');
    const cls = r.level === 'ok' ? 'ck-ok' : (r.level === 'empty' ? 'ck-empty' : 'ck-warn');
    return `<div class="check ${cls}"><span class="ck-icon">${icon}</span>
      <span class="ck-name">${esc(r.name)}</span>
      <span class="ck-msg">${esc(r.msg)}</span></div>`;
  }).join('');
}

function renderQuestions() {
  const box = document.getElementById('questionList');
  if (!box) return;
  const doc = currentDoc();
  const rows = PM_QUESTIONS.filter(q => tierVisible(q.tier)).map(item => {
    let answered = false;
    try { answered = !!item.probe(doc); } catch (_e) { answered = false; }
    return { q: item.q, where: item.where, answered };
  });
  const yes = rows.filter(r => r.answered).length;
  const miss = rows.length - yes;
  const blankDoc = fillStats(doc).blank;

  const dot = document.getElementById('warn-questions');
  // 空白文档上不点亮：还没开始，没有"待处理"可言
  if (dot) dot.classList.toggle('on', !blankDoc && miss >= 3);

  // product-audit 的原话：10 个问题有 3 个以上答不上来，先别写代码。
  // 但白卷不算"答不上"——那是还没开始。对白卷喊"先别往下做"是过头了。
  let cls, note;
  if (blankDoc) {
    cls = ''; note = `　—— 还没开始。这 ${rows.length} 问的答案就藏在 A 块和 B 块里，先填那边`;
  } else if (miss >= 3) {
    cls = 'q-bad'; note = `　答不上 ${miss} 问，到了 3 个以上的线——先把定位想清楚，别往下做`;
  } else if (miss === 0) {
    cls = 'q-good'; note = '　全答上了';
  } else {
    cls = ''; note = '';
  }
  const head = `<div class="q-summary ${cls}">答上 ${yes}/${rows.length} 问${note}</div>`;

  box.innerHTML = head + rows.map(r =>
    `<div class="question ${r.answered ? 'q-ok' : 'q-miss'}">
       <span class="q-icon">${r.answered ? '✓' : '○'}</span>
       <span class="q-text">${esc(r.q)}</span>
       <span class="q-where">${esc(r.where)}</span>
     </div>`).join('');
}

function renderAudit() {
  const box = document.getElementById('auditList');
  if (!box) return;
  const a = runAudit(currentDoc());

  if (a.blank) {
    const dot0 = document.getElementById('warn-audit');
    if (dot0) dot0.classList.toggle('on', false);
    box.innerHTML = '<div class="a-summary">还没开始——先把 A 块和 B 块填上，这里才有东西可审。</div>';
    return;
  }

  const dot = document.getElementById('warn-audit');
  if (dot) dot.classList.toggle('on', a.bad > 0);

  const lvl = l => l === 'ok' ? 'ok' : (l === 'bad' ? 'bad' : 'warn');
  const icon = l => l === 'ok' ? '✓' : (l === 'bad' ? '✕' : '!');

  const head = `<div class="a-summary ${a.bad ? 'a-bad' : (a.warn ? 'a-warn' : 'a-ok')}">
    ${a.ok} 段站得住 · ${a.warn} 段有红旗 · ${a.bad} 段塌了${
      a.bad ? '　—— 塌掉的那几段，通常就是"做完了才发现没人要"的来源' : ''}
  </div>`;

  box.innerHTML = head + a.results.map(r =>
    `<div class="stage stage-${lvl(r.level)}">
       <div class="stage-head"><span class="stage-icon">${icon(r.level)}</span>
         <span class="stage-name">${esc(r.name)}</span>
         <span class="stage-verdict">${esc(r.verdict)}</span></div>
       ${r.missing.length ? `<ul class="stage-missing">${r.missing.map(m => `<li>${esc(m)}</li>`).join('')}</ul>` : ''}
     </div>`).join('');
}

/* ── 跨项目总览 ───────────────────────────────────────── */
function overviewStats(doc) {
  const a = runAudit(doc);
  const f = fillStats(doc);
  const pmYes = PM_QUESTIONS.filter(q => { try { return !!q.probe(doc); } catch (_e) { return false; } }).length;
  const now = userRows(doc, findSection('roadmap')).filter(r => r.when === 'Now');
  return {
    project: doc.meta.project || '—',
    status: doc.meta.status || '—',
    updated: doc.meta.updated || '—',
    filled: f.filled, total: f.total, blank: f.blank,
    pmYes, auditBad: a.bad, auditWarn: a.warn,
    nowCount: now.length,
    nowItems: now.map(r => r.item).filter(Boolean)
  };
}

/* ── 取数据 ───────────────────────────────────────────── */
function collect() {
  const doc = currentDoc();
  document.querySelectorAll('[data-sec]').forEach(el => { doc.sections[el.dataset.sec] = el.value; });
  document.querySelectorAll('[data-meta]').forEach(el => { doc.meta[el.dataset.meta] = el.value; });
  document.querySelectorAll('[data-row-sec]').forEach(el => {
    const s = el.dataset.rowSec, i = +el.dataset.rowIdx, c = el.dataset.col;
    if (doc.sections[s] && doc.sections[s][i]) doc.sections[s][i][c] = el.value;
  });
  recomputeRice(doc);
  document.querySelectorAll('[data-role]').forEach(el => {
    const rows = doc.sections.stakeholders || [];
    const row = rows.find(r => r.role === el.dataset.role);
    if (row) row[el.dataset.rolefield] = el.value;
  });
  document.querySelectorAll('[data-triple]').forEach(el => {
    const t = doc.sections[el.dataset.triple];
    if (t) t[el.dataset.part] = el.value;
  });
  return doc;
}

/* ── RICE 自动计算 + 排序权重（sohaibt/strategy-mcp + phuryn） ─────── */
function calcRiceVal(row) {
  const r = parseFloat(row.reach);
  const i = parseFloat(row.impact);
  const c = parseFloat(row.conf);
  const e = parseFloat(row.effort);
  if (!isFinite(r) || !isFinite(i) || !isFinite(c) || !isFinite(e) || e <= 0) return null;
  const val = (r * i * c) / e;
  return Math.round(val * 10) / 10;
}

function recomputeRice(doc) {
  const rows = (doc.sections && doc.sections.rice) || [];
  rows.forEach((row, idx) => {
    const v = calcRiceVal(row);
    if (v !== null) {
      row.score = String(v);
      const inp = document.querySelector(`[data-row-sec="rice"][data-row-idx="${idx}"][data-col="score"]`);
      if (inp) inp.value = row.score;
    }
  });
}

/* ── Digidai Framing Gate（防偷塞方案）+ Critique 评分引擎（ythan-h/prd-studio） ── */
function detectFramingIssues(doc) {
  const sec = doc.sections || {};
  const issues = [];
  const ov = String(sec.overview || '').trim();
  const pos = String(sec.positioning || '').trim();
  const goals = String(sec.goals || '').trim();
  if (/(我们需要一个|需要开发一个|做一个).{0,10}(看板|按钮|弹窗|后台|页面|功能)/.test(pos + ' ' + ov) && !/(解决|定位|耗时|错误|成本|痛点)/.test(pos + ' ' + ov)) {
    issues.push('Solution Smuggling：定位或简介直接从 UI/功能入手，缺少用户痛点描述');
  }
  if (goals && !/\d/.test(goals)) {
    issues.push('Metrics Theater：目标里没有可量化基准或窗口数字，无法做验收对账');
  }
  const nongoals = String(sec.nongoals || '').trim();
  if (nongoals && !/(如果|若|当|除非|重启|再)/.test(nongoals)) {
    issues.push('非目标缺重启条件：仅写“不做”，未注明何时重启评估');
  }
  return issues;
}

function computeCritique(doc) {
  const f = fillStats(doc);
  if (f.blank) {
    return { score: 0, verdict: 'BLOCK', reason: '文档为空白卷，尚未填写入项。', framing: [], conflicts: [], clar: [], chks: [], recs: ['从 A1 定位三问开始填写，写清给谁解决什么问题。'] };
  }
  const audit = runAudit(doc);
  const framing = detectFramingIssues(doc);
  const conflicts = checkConstitution(doc);
  const clar = findClarifications(doc);
  const chkResults = CHECKS.filter(c => tierVisible(c.tier)).map(c => {
    let r; try { r = c.run(doc) || ['ok', '']; } catch (e) { r = ['warn', e.message]; }
    return { name: c.name, level: r[0], msg: r[1] || '' };
  });
  const okCnt = chkResults.filter(x => x.level === 'ok').length;
  const warnCnt = chkResults.filter(x => x.level === 'warn').length;
  const pmYes = PM_QUESTIONS.filter(q => { try { return !!q.probe(doc); } catch (_e) { return false; } }).length;

  let score = 40;
  score += Math.round((pmYes / PM_QUESTIONS.length) * 30);
  score += Math.round((okCnt / Math.max(1, chkResults.length)) * 25);
  score += Math.min(5, Math.round((f.filled / f.total) * 5));
  score -= conflicts.length * 18;
  score -= framing.length * 8;
  score -= clar.length * 4;
  score -= audit.bad * 8;
  score -= warnCnt * 2;
  score = Math.max(0, Math.min(100, score));

  let verdict = 'REVISE';
  let reason = `存在 ${warnCnt} 项自检提醒与 ${clar.length} 处待澄清项，建议补齐护栏与边界后立项。`;
  if (conflicts.length > 0 || audit.bad >= 2 || score < 55) {
    verdict = 'BLOCK';
    reason = conflicts.length ? '触发宪章硬冲突（合规或零幻觉边界打架），禁止带着矛盾开工。' : '核心论证段存在塌陷或关键约束缺失，需先补齐定位与证据。';
  } else if (score >= 82 && framing.length === 0 && clar.length === 0 && audit.bad === 0) {
    verdict = 'APPROVE';
    reason = '定位、非目标、AI 三件核心与可复现口径均完整，无宪章冲突，可进入灰度实施。';
  }

  const recs = [];
  conflicts.forEach(c => recs.push(c));
  framing.forEach(x => recs.push(x));
  clar.forEach(x => recs.push(x));
  chkResults.filter(x => x.level === 'warn').slice(0, 4).forEach(x => recs.push(`${x.name}：${x.msg}`));
  if (!recs.length) recs.push('已通过全部自动门禁，建议核对「验证方案 E1」完成外部小样本实测。');

  return { score, verdict, reason, framing, conflicts, clar, chks: chkResults, audit, pmYes, filled: f.filled, total: f.total, recs };
}

/* ── spec-kit 精华：存疑标记扫描与不可协商宪章冲突检测 ──────────── */
function findClarifications(doc) {
  const sec = doc.sections || {};
  const targets = [
    ['B1 一句话', sec.overview],
    ['B2 目标', sec.goals],
    ['B3 非目标', sec.nongoals],
    ['B7 约束', sec.constraints],
    ['G1 模型验证', sec.modelcap],
    ['G3 兜底', sec.fallback],
    ['G8 合规', sec.compliance],
  ];
  const out = [];
  targets.forEach(([label, raw]) => {
    const s = String(raw || '').trim();
    if (!s) return;
    const explicit = [...s.matchAll(/\[NEEDS CLARIFICATION:\s*([^\]]+)\]/gi)];
    explicit.forEach(m => out.push(`[NEEDS CLARIFICATION #${out.length + 1}] ${label}：${m[1].trim()}`));
    if (!explicit.length && /(\bTBD\b|待定|视情况|大概|差不多|以后再说)/i.test(s)) {
      const m = s.match(/(\bTBD\b|待定|视情况|大概|差不多|以后再说)/i);
      out.push(`[NEEDS CLARIFICATION #${out.length + 1}] ${label}含模糊词「${m[1]}」需定量澄清`);
    }
  });
  return out;
}

function checkConstitution(doc) {
  const sec = doc.sections || {};
  const blob = [sec.constraints, sec.compliance, sec.datasource, sec.modelcap].map(x => String(x || '')).join('\n');
  const conflicts = [];
  if (/(私有化|本地部署|数据不出域|禁外传)/.test(blob) && /(公网\s*API|境外接口|第三方云模型|外网云端)/i.test(blob)) {
    conflicts.push('CRITICAL：约束声明数据本地不出域，但模型/数据源写了公网或境外云接口');
  }
  if (/(禁编造|零幻觉|无证据拒答)/.test(blob) && /(不加校验|跳过核验|直接输出)/.test(blob)) {
    conflicts.push('CRITICAL：约束要求零幻觉拒答，但流程允许跳过核验');
  }
  return conflicts;
}

/* ── 导出 Markdown ────────────────────────────────────── */
function toMarkdown(doc) {
  const L = [];
  const m = doc.meta;
  L.push(`# ${m.project || '未命名项目'} — 产品需求文档`);
  L.push('');
  L.push(`- 状态：${m.status || '—'}`);
  if (m.author) L.push(`- 作者：${m.author}`);
  L.push(`- 建立：${m.created || '—'} · 最近改动：${m.updated || '—'}`);
  L.push('');
  L.push('> 按决策链八步走：定位 → 竞品 → 需求 → KANO → 排序 → PRD → 多方模拟 → 自检。');
  L.push('> PRD 十二栏的九段结构出自 `opulo-inc/prd-template`；决策链与多方模拟协议出自本地技能 `pm-decision-chain`。');
  L.push('');

  BLOCKS.forEach(b => {
    L.push(`# ${b.id}. ${b.title}`);
    L.push('');
    b.sections.forEach(sec => {
      L.push(`## ${sec.no} ${sec.title}`);
      L.push('');
      const val = doc.sections[sec.id];

      if (sec.type === 'roles') {
        ROLES.forEach(role => {
          const row = (val || []).find(r => r.role === role.id) || {};
          const opt = (role.id === 'legal' || role.id === 'sales') ? '（按需）' : '';
          L.push(`**${role.who}**${opt} — 最关心：${role.care}`);
          L.push('');
          L.push(`- 他会要求：${role.ask}`);
          L.push(`- 他会质疑：${role.doubt}`);
          L.push(`- 我方的回应：${(row.response || '').trim() || '_（未回应）_'}`);
          L.push(`- 裁决：${row.verdict || '_（未裁）_'}`);
          L.push('');
        });
      } else if (sec.type === 'triple') {
        (sec.parts || []).forEach(p => {
          L.push(`**${p.label}**`);
          L.push('');
          L.push(String((val || {})[p.key] || '').trim() || '_（空）_');
          L.push('');
        });
      } else if (sec.type === 'rows') {
        const rows = liveRows(doc, sec.id);
        if (!rows.length) L.push('_（空）_');
        else {
          L.push('| ' + sec.columns.map(c => c.label).join(' | ') + ' |');
          L.push('|' + sec.columns.map(() => '---').join('|') + '|');
          rows.forEach(r => {
            L.push('| ' + sec.columns.map(c =>
              String(r[c.key] || '').replace(/\|/g, '\\|').replace(/\n/g, '<br>')
            ).join(' | ') + ' |');
          });
        }
        L.push('');
      } else {
        L.push(String(val || '').trim() || '_（空）_');
        L.push('');
      }
    });
  });

  // 交付契约：结尾固定两节
  const pending = [];
  liveRows(doc, 'assumptions').forEach(r => {
    const s = String(r.source || '').trim();
    if (!s || /猜|待确认|未验证|没问过/.test(s)) pending.push(`假设待验证：${r.claim}（来源：${s || '未填'}）`);
  });
  liveRows(doc, 'metrics').forEach(r => {
    if (!String(r.cmd || '').trim()) pending.push(`数字待补复现命令：${r.name} = ${r.value}`);
  });
  const conflicts = liveRows(doc, 'conflicts').filter(r => !String(r.verdict || '').trim());
  conflicts.forEach(r => pending.push(`冲突待裁决：${r.conflict}`));
  checkConstitution(doc).forEach(c => pending.push(c));
  findClarifications(doc).forEach(c => pending.push(c));

  L.push('# 待确认清单');
  L.push('');
  L.push(pending.length ? pending.map(p => `- [ ] ${p}`).join('\n') : '_（无）_');
  L.push('');

  const dec = doc.sections.decisions || {};
  L.push('# 下一步动作');
  L.push('');
  L.push(String(dec.next || '').trim() || '_（未填）_');
  L.push('');

  // spec-kit 需求维度验收门禁（测需求自身完备与一致性）
  const chkItems = getChecklistItems(doc);
  L.push('# 验收清单（CHK）');
  L.push('');
  chkItems.forEach(([id, dim, passFlag, desc]) => {
    L.push(`- [${passFlag ? 'x' : ' '}] ${id} [${dim}] ${desc}`);
  });
  L.push('');

  L.push('---');
  L.push(`导出时间：${new Date().toLocaleString('zh-CN', { hour12: false })}`);
  return L.join('\n');
}

function getChecklistItems(doc) {
  return [
    ['CHK001', 'Completeness', !!String(doc.sections.positioning || '').trim() && !!String(doc.sections.goals || '').trim(), 'A1 定位与 B2 目标均已填写'],
    ['CHK002', 'Clarity', findClarifications(doc).length === 0, '无未解决的 [NEEDS CLARIFICATION] 或模糊待定词'],
    ['CHK003', 'Measurability', /\d/.test(String(doc.sections.goals || '')) && liveRows(doc, 'metrics').every(r => String(r.cmd || '').trim()), '目标含可量化数字且口径均配复现命令'],
    ['CHK004', 'Consistency', checkConstitution(doc).length === 0, '无 CRITICAL 宪章与合规约束冲突'],
    ['CHK005', 'Boundary & Fallback', !!String(doc.sections.nongoals || '').trim() && !!String(doc.sections.failure || '').trim(), 'B3 非目标与 B11 失败判据已明确'],
  ];
}

/* ── 阅读展示视图（ythan-h/prd-studio + RoadmapSnap + Digidai + phuryn） ── */
let aiCostState = { dau: 200, callsPerDay: 8, inTok: 3200, outTok: 450, cacheHit: 50, model: 'deepseek' };
const MODEL_PRICES = {
  free: { label: '免费轻量路由 (glm-4-flash)', inPerM: 0, outPerM: 0 },
  deepseek: { label: 'DeepSeek-V3 (¥2 / ¥8 每百万)', inPerM: 2, outPerM: 8 },
  mini: { label: 'GPT-4o-mini / 轻量商业 (¥1.1 / ¥4.4)', inPerM: 1.1, outPerM: 4.4 },
  sonnet: { label: '旗舰推理模型 (¥21 / ¥105 每百万)', inPerM: 21, outPerM: 105 },
};

function renderRiceSvg(rows) {
  const valid = (rows || []).map(r => ({
    name: String(r.item || '').trim() || '未命名',
    reach: parseFloat(r.reach) || 1,
    impact: parseFloat(r.impact) || 1,
    conf: parseFloat(r.conf) || 0.8,
    effort: Math.max(0.2, parseFloat(r.effort) || 1),
    score: calcRiceVal(r) ?? (parseFloat(r.score) || 0),
  })).filter(r => r.name && r.score > 0);

  if (!valid.length) {
    return '<div class="rd-body">暂未填写 RICE 条目，切至「逐栏编辑 → A6」填写后自动生成四象限图。</div>';
  }
  const maxE = Math.max(4, ...valid.map(v => v.effort));
  const W = 420, H = 250, padL = 40, padR = 24, padT = 36, padB = 34;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const xOf = e => padL + 22 + ((e / (maxE * 1.12)) * (plotW - 44));
  const yOf = imp => H - padB - 18 - ((Math.min(3, Math.max(0.25, imp)) / 3.45) * (plotH - 42));
  const midX = padL + plotW * 0.5, midY = yOf(1.65);

  const pts = valid.map((v, idx) => {
    const cx = Math.round(xOf(v.effort));
    const cy = Math.round(yOf(v.impact));
    const rad = Math.min(15, Math.max(8, Math.round(Math.sqrt(v.score) * 2.0)));
    const col = v.impact >= 1.65 && cx <= midX ? '#35d39a' : (v.impact >= 1.65 ? '#4aa8ff' : '#e2ac3c');
    const lblY = cy + rad + 12;
    return `<g>` +
      `<title>#${idx + 1} ${esc(v.name)} · RICE=${v.score} (Impact=${v.impact}, Effort=${v.effort}w)</title>` +
      `<circle cx="${cx}" cy="${cy}" r="${rad}" fill="${col}" fill-opacity="0.26" stroke="${col}" stroke-width="1.7"/>` +
      `<text x="${cx}" y="${cy + 3.5}" text-anchor="middle" fill="#e4ebf2" font-size="10" font-weight="700">#${idx + 1}</text>` +
      `<text x="${cx}" y="${lblY}" text-anchor="middle" fill="#cbd5e1" font-size="9.5">RICE ${v.score}</text>` +
      `</g>`;
  }).join('');

  return `<svg class="rice-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="RICE 影响费力四象限图">
    <rect x="${padL}" y="${padT}" width="${midX - padL}" height="${midY - padT}" fill="rgba(53,211,154,0.06)"/>
    <line x1="${padL}" y1="${midY}" x2="${W - padR}" y2="${midY}" stroke="#33404f" stroke-dasharray="4 3"/>
    <line x1="${midX}" y1="${padT}" x2="${midX}" y2="${H - padB}" stroke="#33404f" stroke-dasharray="4 3"/>
    <rect x="${padL}" y="${padT}" width="${plotW}" height="${plotH}" fill="none" stroke="#232d38"/>
    <text x="${padL + 8}" y="${padT + 14}" fill="#6ee7b7" font-size="10" font-weight="700">速赢优先</text>
    <text x="${midX + 8}" y="${padT + 14}" fill="#9dcaff" font-size="10">战略大项目</text>
    <text x="${padL + 8}" y="${H - padB - 7}" fill="#98a7b5" font-size="10">填充项</text>
    <text x="${midX + 8}" y="${H - padB - 7}" fill="#e2ac3c" font-size="10">慎做/延后</text>
    <text x="${padL + plotW / 2}" y="${H - 9}" text-anchor="middle" fill="#67788a" font-size="10">费力 Effort (人周) →</text>
    <text x="14" y="${padT + plotH / 2}" text-anchor="middle" fill="#67788a" font-size="10" transform="rotate(-90 14 ${padT + plotH / 2})">影响 Impact →</text>
    ${pts}
  </svg>`;
}

function updateAiCostOutput() {
  const box = document.getElementById('aiCostResult');
  if (!box) return;
  const p = MODEL_PRICES[aiCostState.model] || MODEL_PRICES.deepseek;
  const effIn = aiCostState.inTok * (1 - aiCostState.cacheHit / 100);
  const perCall = (effIn * p.inPerM + aiCostState.outTok * p.outPerM) / 1e6;
  const perUserMonth = perCall * aiCostState.callsPerDay * 30;
  const totalMonth = perUserMonth * aiCostState.dau;
  const noCacheMonth = ((aiCostState.inTok * p.inPerM + aiCostState.outTok * p.outPerM) / 1e6) * aiCostState.callsPerDay * 30 * aiCostState.dau;
  const savedMonth = Math.max(0, noCacheMonth - totalMonth);
  box.innerHTML =
    `<div class="calc-stat"><div class="k">单次调用成本</div><div class="v">¥${perCall.toFixed(4)}</div></div>` +
    `<div class="calc-stat"><div class="k">单用户月成本</div><div class="v">¥${perUserMonth.toFixed(2)}</div></div>` +
    `<div class="calc-stat"><div class="k">月度总 API 账单</div><div class="v">¥${totalMonth.toFixed(1)}</div></div>` +
    `<div class="calc-stat"><div class="k">缓存/规则月省</div><div class="v" style="color:#4aa8ff;">¥${savedMonth.toFixed(1)}</div></div>`;
}

function renderReader() {
  const box = document.getElementById('readerView');
  if (!box || displayMode !== 'reader') return;
  const doc = currentDoc();
  const sec = doc.sections || {};
  const f = fillStats(doc);
  const cr = computeCritique(doc);
  const audit = runAudit(doc);

  const riceRows = liveRows(doc, 'rice').map(r => Object.assign({}, r, { _calc: calcRiceVal(r) ?? (parseFloat(r.score) || 0) }))
    .sort((a, b) => b._calc - a._calc);
  const roadRows = liveRows(doc, 'roadmap');
  const byWhen = { Now: [], Next: [], Later: [] };
  roadRows.forEach(r => { byWhen[byWhen[r.when] ? r.when : 'Later'].push(r); });

  const metricsRows = liveRows(doc, 'metrics');
  const compRows = liveRows(doc, 'competitors');
  const chkItems = getChecklistItems(doc);
  const chkPassed = chkItems.filter(x => x[2]).length;
  const modelOpts = Object.entries(MODEL_PRICES).map(([k, v]) => `<option value="${k}"${aiCostState.model === k ? ' selected' : ''}>${esc(v.label)}</option>`).join('');

  const verdictCls = cr.verdict === 'APPROVE' ? 'ok' : (cr.verdict === 'BLOCK' ? 'bad' : 'warn');
  box.innerHTML = `
    <section class="rd-hero">
      <div class="rd-hero-top">
        <div style="flex:1;min-width:240px;">
          <div class="rd-kicker">PRD · 决策链可读成品视图</div>
          <h1 class="rd-title">${esc(doc.meta.project || '未命名项目')}</h1>
          <p class="rd-overview">${esc(String(sec.overview || '').trim() || '尚未填写「B1 一句话是什么」')}</p>
        </div>
        <div style="display:flex;gap:8px;flex-wrap:wrap;">
          <button class="btn btn-accent" data-open-critique="1">打开 PM 评审 (${cr.score} 分 · ${cr.verdict})</button>
          <button class="btn btn-primary" data-switch-editor="1">切到逐栏编辑</button>
        </div>
      </div>
      <div class="rd-meta-row">
        <span class="rd-tag">状态：${esc(doc.meta.status || '—')}</span>
        ${doc.meta.author ? `<span class="rd-tag">作者：${esc(doc.meta.author === 'wzy' ? 'Alelasi' : doc.meta.author)}</span>` : ''}
        <span class="rd-tag">更新：${esc(doc.meta.updated || '—')}</span>
        <span class="rd-tag ${verdictCls}">验收门禁 CHK：${chkPassed}/${chkItems.length}</span>
      </div>
    </section>

    <section class="rd-kpis">
      <div class="rd-kpi"><div class="rd-kpi-lbl">PM Critique 评分</div><div class="rd-kpi-val">${cr.score}/100</div><div class="rd-kpi-sub">判决：${cr.verdict}</div></div>
      <div class="rd-kpi"><div class="rd-kpi-lbl">栏位完整度</div><div class="rd-kpi-val">${f.filled}/${f.total}</div><div class="rd-kpi-sub">完成 ${f.pct}%</div></div>
      <div class="rd-kpi"><div class="rd-kpi-lbl">PM 必问 ${PM_QUESTIONS.length} 问</div><div class="rd-kpi-val">${cr.pmYes ?? 0}/${PM_QUESTIONS.length}</div><div class="rd-kpi-sub">${(cr.pmYes ?? 0) >= 10 ? '定位扎实' : '建议补齐缺口'}</div></div>
      <div class="rd-kpi"><div class="rd-kpi-lbl">六段产品审视</div><div class="rd-kpi-val">${audit.ok || 0} 段稳</div><div class="rd-kpi-sub">${audit.bad || 0} 塌 · ${audit.warn || 0} 红旗</div></div>
    </section>

    <section class="rd-grid-2">
      <div class="rd-card"><div class="rd-card-head"><h3>A1 定位三问</h3><button class="btn btn-small" data-jump-sec="positioning">编辑</button></div><div class="rd-body">${esc(String(sec.positioning || '').trim() || '—')}</div></div>
      <div class="rd-card"><div class="rd-card-head"><h3>B2 可衡量目标与护栏</h3><button class="btn btn-small" data-jump-sec="goals">编辑</button></div><div class="rd-body">${esc(String(sec.goals || '').trim() || '—')}</div></div>
      <div class="rd-card"><div class="rd-card-head"><h3>B3 非目标（带原因与重启条件）</h3><button class="btn btn-small" data-jump-sec="nongoals">编辑</button></div><div class="rd-body">${esc(String(sec.nongoals || '').trim() || '—')}</div></div>
      <div class="rd-card"><div class="rd-card-head"><h3>B11 失败判据与 B12 明确边界</h3><button class="btn btn-small" data-jump-sec="failure">编辑</button></div><div class="rd-body">${esc([sec.failure, sec.notdoing].filter(Boolean).join('\n\n') || '—')}</div></div>
    </section>

    <section class="rd-card">
      <div class="rd-card-head">
        <h3>A6 性价比排序（RICE 自动计分与四象限图）</h3>
        <button class="btn btn-small" data-jump-sec="rice">编辑 RICE</button>
      </div>
      <div class="rice-wrap">
        <div class="rd-table-wrap">
          <table class="rd-table">
            <thead><tr><th>#</th><th>事项</th><th>R</th><th>I</th><th>C</th><th>E</th><th>RICE</th></tr></thead>
            <tbody>${riceRows.length ? riceRows.map((r, i) => `<tr><td>${i + 1}</td><td><b>${esc(r.item)}</b></td><td>${esc(r.reach)}</td><td>${esc(r.impact)}</td><td>${esc(r.conf)}</td><td>${esc(r.effort)}</td><td><b style="color:#7fe3bd;">${esc(r._calc)}</b></td></tr>`).join('') : '<tr><td colspan="7">暂无条目</td></tr>'}</tbody>
          </table>
        </div>
        <div>${renderRiceSvg(riceRows)}</div>
      </div>
    </section>

    <section class="rd-card">
      <div class="rd-card-head">
        <h3>E2 治理路线图泳道（Now / Next / Later）</h3>
        <button class="btn btn-small" data-jump-sec="roadmap">编辑路线图</button>
      </div>
      <div class="lane-grid">
        ${['Now', 'Next', 'Later'].map(k => `<div class="lane lane-${k.toLowerCase()}">
          <div class="lane-title"><span>${k}</span><span>${byWhen[k].length} 项</span></div>
          ${byWhen[k].length ? byWhen[k].map(r => `<div class="lane-item"><div class="lane-item-title">${esc(r.item)}</div><div class="lane-item-meta"><span>负责人：${esc(r.owner || '未指定')}</span><span>指标：${esc(r.metric || '—')}</span><span>窗口：${esc(r.window || '—')}</span></div></div>`).join('') : '<div class="rd-body" style="font-size:12px;">暂无排期</div>'}
        </div>`).join('')}
      </div>
    </section>

    <section class="rd-card">
      <div class="rd-card-head">
        <h3>G7 AI 边际成本实时算器（输入 + 输出 + 缓存命中）</h3>
        <button class="btn btn-small" data-jump-sec="cost">编辑文档成本口径</button>
      </div>
      <div class="calc-grid">
        <label class="calc-field">日活用户 (DAU)<input type="number" min="1" data-cost="dau" value="${aiCostState.dau}"></label>
        <label class="calc-field">人均日调用次数<input type="number" min="1" data-cost="callsPerDay" value="${aiCostState.callsPerDay}"></label>
        <label class="calc-field">缓存 / 规则拦截率 (%)<input type="number" min="0" max="95" data-cost="cacheHit" value="${aiCostState.cacheHit}"></label>
        <label class="calc-field">单次输入 Tokens<input type="number" min="50" step="100" data-cost="inTok" value="${aiCostState.inTok}"></label>
        <label class="calc-field">单次输出 Tokens<input type="number" min="20" step="50" data-cost="outTok" value="${aiCostState.outTok}"></label>
        <label class="calc-field">模型路由档位<select data-cost="model">${modelOpts}</select></label>
      </div>
      <div id="aiCostResult" class="calc-out"></div>
    </section>

    <section class="rd-grid-2">
      <div class="rd-card">
        <div class="rd-card-head"><h3>G1–G3 AI 专项核心（能力验证 · 人机分工 · 失败兜底）</h3><button class="btn btn-small" data-jump-sec="modelcap">编辑 AI 专项</button></div>
        <div class="rd-body"><b>[G1 模型能力验证]</b>\n${esc(String(sec.modelcap || '').trim() || '—')}\n\n<b>[G2 人机分工]</b>\n${esc(String(sec.humanloop || '').trim() || '—')}\n\n<b>[G3 失败兜底]</b>\n${esc(String(sec.fallback || '').trim() || '—')}</div>
      </div>
      <div class="rd-card">
        <div class="rd-card-head"><h3>A3 竞品与 B10 可复现评测口径</h3><button class="btn btn-small" data-jump-sec="metrics">编辑口径</button></div>
        <div class="rd-table-wrap">
          <table class="rd-table">
            <thead><tr><th>口径 / 竞品</th><th>数值 / 差异不足</th><th>复现命令 / 定位</th></tr></thead>
            <tbody>
              ${metricsRows.map(m => `<tr><td><b>${esc(m.name)}</b></td><td>${esc(m.value)}</td><td><code>${esc(m.cmd)}</code></td></tr>`).join('')}
              ${compRows.map(c => `<tr><td>${esc(c.name)}</td><td>${esc(c.gap)}</td><td>${esc(c.what)}</td></tr>`).join('')}
              ${(!metricsRows.length && !compRows.length) ? '<tr><td colspan="3">暂未填写</td></tr>' : ''}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  `;
  updateAiCostOutput();
}

function renderCritique() {
  const doc = currentDoc();
  const cr = computeCritique(doc);
  const pill = document.getElementById('critiquePill');
  if (pill) {
    pill.textContent = `${cr.score}分 · ${cr.verdict}`;
    pill.className = 'pill-mini ' + (cr.verdict === 'APPROVE' ? 'ok' : (cr.verdict === 'BLOCK' ? 'bad' : 'warn'));
  }
  const body = document.getElementById('critiqueBody');
  if (!body) return;
  const r = 26, c = 2 * Math.PI * r, dash = ((cr.score / 100) * c).toFixed(1);
  const ringCol = cr.verdict === 'APPROVE' ? '#35d39a' : (cr.verdict === 'BLOCK' ? '#e5534b' : '#e2ac3c');
  const chkItems = getChecklistItems(doc);

  body.innerHTML = `
    <div class="verdict-box ${cr.verdict}">
      <div>
        <div class="verdict-badge">${cr.verdict}</div>
        <div class="verdict-desc">${esc(cr.reason)}</div>
      </div>
      <div class="score-ring">
        <svg width="64" height="64"><circle cx="32" cy="32" r="${r}" fill="none" stroke="#232d38" stroke-width="5"/><circle cx="32" cy="32" r="${r}" fill="none" stroke="${ringCol}" stroke-width="5" stroke-dasharray="${dash} ${c.toFixed(1)}" stroke-linecap="round"/></svg>
        <span>${cr.score}</span>
      </div>
    </div>

    <div class="cr-sec">
      <h4><span>1. 宪章冲突与 Framing Gate</span><span>${cr.conflicts.length + cr.framing.length} 项</span></h4>
      ${cr.conflicts.map(x => `<div class="cr-item bad">${esc(x)}</div>`).join('')}
      ${cr.framing.map(x => `<div class="cr-item warn">${esc(x)}</div>`).join('')}
      ${(!cr.conflicts.length && !cr.framing.length) ? '<div class="cr-item ok">未检出「偷塞方案」或合规自相矛盾</div>' : ''}
    </div>

    <div class="cr-sec">
      <h4><span>2. 待澄清标记 [NEEDS CLARIFICATION]</span><span>${cr.clar.length} 处</span></h4>
      ${cr.clar.length ? cr.clar.map(x => `<div class="cr-item warn">${esc(x)}</div>`).join('') : '<div class="cr-item ok">无 TBD 或未澄清模糊用词</div>'}
    </div>

    <div class="cr-sec">
      <h4><span>3. spec-kit 验收门禁（CHK001–005）</span><span>${chkItems.filter(x => x[2]).length}/${chkItems.length}</span></h4>
      ${chkItems.map(([id, dim, ok, desc]) => `<div class="cr-item ${ok ? 'ok' : 'warn'}">${ok ? '✓' : '!'} <b>${id} [${dim}]</b>：${esc(desc)}</div>`).join('')}
    </div>

    <div class="cr-sec">
      <h4><span>4. 下一步改进动作</span><span>${cr.recs.length} 条</span></h4>
      ${cr.recs.map(x => `<div class="cr-item">${esc(x)}</div>`).join('')}
    </div>
  `;
}

function applyDisplayMode() {
  const rd = document.getElementById('readerView');
  const fm = document.getElementById('form');
  if (rd) rd.hidden = displayMode !== 'reader';
  if (fm) fm.hidden = displayMode !== 'editor';
  document.querySelectorAll('#viewSwitch button').forEach(b => {
    b.classList.toggle('on', b.dataset.view === displayMode);
  });
  if (displayMode === 'reader') renderReader();
}

function renderOverview() {
  const body = document.getElementById('overlayBody');
  if (!body) return;
  const rows = Object.keys(store.docs).sort().map(k => overviewStats(store.docs[k]));

  // 跨项目层面的红旗。工具只能看见这几条，别的要靠你自己。
  const flags = [];
  const busy = rows.filter(r => r.nowCount > 0);
  if (busy.length > 1)
    flags.push(`有 ${busy.length} 个项目同时排了 Now（${busy.map(r => r.project).join('、')}）——一个人同一时间做不了这么多件"这期就做"的事`);
  rows.filter(r => r.status === '想法' && r.filled >= 8).forEach(r =>
    flags.push(`「${r.project}」状态还是"想法"，却已填了 ${r.filled} 栏——想法阶段填这么细，容易拿文档代替验证`));
  // 只在"这份文档确实写了不少东西"时才报审视塌陷。
  // 门槛是必要的：空文档各段全塌，但对空文档说"塌了"等于什么都没说，
  // 满屏都是这条会把真正该看的那几条淹掉。
  rows.filter(r => r.auditBad >= 2 && r.filled >= 8).forEach(r =>
    flags.push(`「${r.project}」填了 ${r.filled} 栏，而产品审视里有 ${r.auditBad} 段是塌的——写了不少，但没人要的那几问还没答`));
  rows.filter(r => r.status === '暂停').forEach(r =>
    flags.push(`「${r.project}」已暂停。挂着不动的项目会持续占注意力，要么重开要么明确停掉`));

  // 还没起步的项目不写"5 段塌"——那是白卷，不是塌
  const auditCell = r => r.blank
    ? '<span class="ov-dim">还没开始</span>'
    : (r.auditBad
      ? `<span class="ov-bad">${r.auditBad} 段塌</span>`
      : (r.auditWarn ? `<span class="ov-warn">${r.auditWarn} 段红旗</span>` : '<span class="ov-good">全站得住</span>'));

  body.innerHTML =
    (flags.length
      ? `<div class="ov-flags">${flags.map(f => `<div class="ov-flag">⚠ ${esc(f)}</div>`).join('')}</div>`
      : '<div class="ov-flags"><div class="ov-flag ov-flag-ok">没扫到跨项目的红旗</div></div>') +
    `<table class="ov-table">
      <thead><tr><th>项目</th><th>状态</th><th>填了</th><th>必问 ${PM_QUESTIONS.length} 问</th><th>产品审视</th><th>Now</th><th>最近改动</th></tr></thead>
      <tbody>${rows.map(r => `<tr>
        <td class="ov-name">${esc(r.project)}</td>
        <td>${esc(r.status)}</td>
        <td>${r.filled}/${r.total}</td>
        <td class="${r.pmYes >= 9 ? 'ov-good' : 'ov-warn'}">${r.pmYes}/${PM_QUESTIONS.length}</td>
        <td>${auditCell(r)}</td>
        <td>${r.nowCount || '—'}</td>
        <td class="ov-dim">${esc(r.updated)}</td>
      </tr>`).join('')}</tbody>
    </table>
    <p class="ov-note">只统计本机浏览器里存着的文档。至于哪个该主攻、哪个该砍，工具给不了——它只能把同一时间要做的事摆到一张表上。</p>`;
}

let toastTimer = null;

/** 顶部提示条。复制到剪贴板这种动作在界面上没有痕迹，不给提示会以为按钮坏了。 */
function showToast(msg, isError) {
  const el = document.getElementById('toast');
  if (!el) { flash(msg, isError); return; }
  el.textContent = msg;
  el.classList.toggle('err', !!isError);
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, isError ? 6000 : 3200);
}

/** 把文本塞进剪贴板；file:// 下常被拒，退回到开新窗口手动复制。 */
async function copyText(text, okMsg) {
  const n = text.length;
  try {
    await navigator.clipboard.writeText(text);
    showToast(`${okMsg}　（${n.toLocaleString()} 字，直接粘到文档里就行）`);
  } catch (_e) {
    const w = window.open('', '_blank', 'noopener');
    if (w) {
      w.opener = null;
      w.document.write('<meta charset="utf-8"><title>复制</title><pre style="white-space:pre-wrap;font:13px/1.7 ui-monospace,Menlo,Consolas,monospace;padding:24px"></pre>');
      w.document.querySelector('pre').textContent = text;
      w.document.close();
      showToast('浏览器拒绝了剪贴板，已开新窗口——在里面全选复制即可');
    } else {
      showToast('复制被拒，且弹窗也被拦了。改用「导出 JSON」再想办法', true);
    }
  }
  schedulePersist();
}

/* ── 事件 ─────────────────────────────────────────────── */
function bind() {
  document.getElementById('form').addEventListener('input', e => {
    if (e.target.matches('textarea, input[type=text], select')) schedulePersist();
  });
  document.getElementById('form').addEventListener('change', e => {
    if (e.target.matches('select')) schedulePersist();
  });

  document.getElementById('form').addEventListener('click', e => {
    const add = e.target.closest('[data-add-row]');
    if (add) {
      const sec = findSection(add.dataset.addRow);
      collect();
      currentDoc().sections[sec.id].push(blankRow(sec));
      schedulePersist();
      renderRows(sec);
      return;
    }
    const del = e.target.closest('[data-del-row]');
    if (del) {
      const sec = findSection(del.dataset.delRow);
      collect();
      const rows = currentDoc().sections[sec.id];
      rows.splice(+del.dataset.rowIdx, 1);
      if (!rows.length) rows.push(blankRow(sec));
      schedulePersist();
      renderRows(sec);
    }
  });

  document.getElementById('btnCheck').addEventListener('click', () => {
    renderChecks();
    if (displayMode === 'reader') {
      renderCritique();
      const dr = document.getElementById('critiqueDrawer');
      if (dr) dr.hidden = false;
      return;
    }
    const el = document.getElementById('sec-check');
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  });

  document.getElementById('btnCritique').addEventListener('click', () => {
    if (displayMode === 'editor') collect();
    renderCritique();
    const dr = document.getElementById('critiqueDrawer');
    if (dr) dr.hidden = !dr.hidden;
  });
  document.getElementById('btnCritiqueClose').addEventListener('click', () => {
    const dr = document.getElementById('critiqueDrawer');
    if (dr) dr.hidden = true;
  });

  document.querySelectorAll('#viewSwitch button').forEach(b => {
    b.addEventListener('click', () => {
      if (displayMode === 'editor') collect();
      displayMode = b.dataset.view;
      saveView();
      applyDisplayMode();
      renderCritique();
    });
  });

  document.getElementById('tocList').addEventListener('click', e => {
    const a = e.target.closest('a');
    if (!a) return;
    if (displayMode === 'reader') {
      displayMode = 'editor';
      saveView();
      applyDisplayMode();
    }
  });

  document.getElementById('readerView').addEventListener('click', e => {
    if (e.target.closest('[data-open-critique]')) {
      renderCritique();
      const dr = document.getElementById('critiqueDrawer');
      if (dr) dr.hidden = false;
      return;
    }
    if (e.target.closest('[data-switch-editor]')) {
      displayMode = 'editor';
      saveView();
      applyDisplayMode();
      return;
    }
    const jmp = e.target.closest('[data-jump-sec]');
    if (jmp) {
      displayMode = 'editor';
      saveView();
      applyDisplayMode();
      const card = document.getElementById('sec-' + jmp.dataset.jumpSec);
      if (card) card.scrollIntoView({ behavior: 'smooth', block: 'start' });
    }
  });

  document.getElementById('readerView').addEventListener('input', e => {
    const k = e.target.dataset.cost;
    if (!k) return;
    aiCostState[k] = k === 'model' ? e.target.value : (parseFloat(e.target.value) || 0);
    updateAiCostOutput();
  });
  document.getElementById('readerView').addEventListener('change', e => {
    if (e.target.dataset.cost === 'model') {
      aiCostState.model = e.target.value;
      updateAiCostOutput();
    }
  });

  // 档位过滤：三档按钮，只切渲染不动数据
  document.querySelectorAll('#tierFilter button').forEach(b => {
    b.addEventListener('click', () => {
      if (displayMode === 'editor') collect(); // 先把当前输入收进内存，免得切换时丢字
      viewMode = b.dataset.mode;
      saveView();
      renderForm();
      renderToc();
      updateFilterButtons();
      renderCritique();
    });
  });

  // 分组标题上那个「还有 N 栏」——点一下切到完整模式（不丢已填内容）
  document.getElementById('form').addEventListener('click', e => {
    const a = e.target.closest('[data-showall]');
    if (!a) return;
    if (displayMode === 'editor') collect();
    viewMode = 'full';
    saveView();
    renderForm();
    renderToc();
    updateFilterButtons();
    renderCritique();
  });

  document.getElementById('docSelect').addEventListener('change', e => {
    if (displayMode === 'editor') collect();
    persist();
    store.current = e.target.value;
    renderForm(); renderDocSelect(); applyDisplayMode(); renderCritique(); persist();
  });

  document.getElementById('btnNew').addEventListener('click', () => {
    const name = prompt('新项目叫什么？', '');
    if (!name || !name.trim()) return;
    const key = name.trim();
    if (store.docs[key] && !confirm(`「${key}」已经有了，覆盖重建？`)) return;
    if (displayMode === 'editor') collect();
    store.docs[key] = blankDoc(key);
    store.current = key;
    displayMode = 'editor'; saveView();
    renderDocSelect(); renderForm(); applyDisplayMode(); renderCritique(); persist();
  });

  document.getElementById('btnRename').addEventListener('click', () => {
    const old = store.current;
    const name = prompt('改成什么名？', old);
    if (!name || !name.trim() || name.trim() === old) return;
    const key = name.trim();
    if (store.docs[key] && !confirm(`「${key}」已存在，覆盖？`)) return;
    if (displayMode === 'editor') collect();
    store.docs[key] = store.docs[old];
    store.docs[key].meta.project = key;
    delete store.docs[old];
    store.current = key;
    renderDocSelect(); renderForm(); applyDisplayMode(); renderCritique(); persist();
  });

  document.getElementById('btnDelete').addEventListener('click', () => {
    const key = store.current;
    if (Object.keys(store.docs).length <= 1) {
      alert('这是最后一份了。要清空内容就直接删正文，别删文档。');
      return;
    }
    if (!confirm(`删掉「${key}」？删了就没了，localStorage 里不留底。\n（想留着就先「导出 JSON」）`)) return;
    delete store.docs[key];
    store.current = Object.keys(store.docs)[0];
    renderDocSelect(); renderForm(); applyDisplayMode(); renderCritique(); persist();
  });

  document.getElementById('btnMd').addEventListener('click', () => {
    copyText(toMarkdown(displayMode === 'editor' ? collect() : currentDoc()), 'Markdown 已复制到剪贴板');
  });

  document.getElementById('btnOverview').addEventListener('click', () => {
    if (displayMode === 'editor') collect();
    persist();
    renderOverview();
    const ov = document.getElementById('overlay');
    if (ov) ov.hidden = false;
  });

  document.getElementById('btnOverviewClose').addEventListener('click', () => {
    const ov = document.getElementById('overlay');
    if (ov) ov.hidden = true;
  });

  // 点遮罩空白处也能关掉浮层
  document.getElementById('overlay').addEventListener('click', e => {
    if (e.target && e.target.id === 'overlay') e.target.hidden = true;
  });

  document.getElementById('btnJson').addEventListener('click', () => {
    const doc = displayMode === 'editor' ? collect() : currentDoc();
    const blob = new Blob([JSON.stringify(doc, null, 2)], { type: 'application/json' });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = `${(doc.meta.project || 'prd').replace(/[\\/:*?"<>|]/g, '_')}.json`;
    a.click();
    URL.revokeObjectURL(a.href);
    showToast('JSON 已导出到下载目录');
  });

  document.getElementById('fileImport').addEventListener('change', e => {
    const f = e.target.files[0];
    if (!f) return;
    const r = new FileReader();
    r.onload = () => {
      try {
        const doc = migrate(JSON.parse(r.result));
        if (!doc || !doc.sections) throw new Error('不像是本工具导出的文件（缺 sections）');
        const name = (doc.meta && doc.meta.project) || f.name.replace(/\.json$/i, '');
        if (store.docs[name] && !confirm(`「${name}」已存在，覆盖？`)) return;
        if (displayMode === 'editor') collect();
        store.docs[name] = doc;
        store.current = name;
        renderDocSelect(); renderForm(); applyDisplayMode(); renderCritique(); persist();
        showToast('已导入：' + name);
      } catch (err) {
        alert('导入失败：' + err.message);
      }
      e.target.value = '';
    };
    r.readAsText(f, 'utf-8');
  });

  document.getElementById('btnPrint').addEventListener('click', () => { if (displayMode === 'editor') collect(); window.print(); });

  // 存档被别的标签页写入（如一键导入页）时，把新文档收进本页下拉框。
  // 只加不覆盖：本地已有的文档不动。storage 事件 + 切回标签页双保险——
  // 没有这条，先开着的旧标签页永远看不到新导入的文档（2026-09-26 实测踩过）。
  const absorbIncoming = () => {
    let incoming;
    try { incoming = JSON.parse(localStorage.getItem(STORE_KEY) || 'null'); } catch (_e) { return; }
    if (!incoming || !incoming.docs) return;
    let added = false;
    Object.keys(incoming.docs).forEach(k => {
      if (!store.docs[k]) { store.docs[k] = migrate(incoming.docs[k]); added = true; }
    });
    if (added) { renderDocSelect(); setSaveState('有新文档导入（来自其他标签页）'); }
  };
  window.addEventListener('storage', e => { if (e.key === STORE_KEY || e.key === null) absorbIncoming(); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) absorbIncoming(); });

  window.addEventListener('beforeunload', () => {
    if (saveTimer) { clearTimeout(saveTimer); collect(); touchUpdated(); persist(); }
  });
}

function updateFilterButtons() {
  document.querySelectorAll('#tierFilter button').forEach(b => {
    b.classList.toggle('on', b.dataset.mode === viewMode);
  });
}

function findSection(id) {
  for (const b of BLOCKS) {
    const s = b.sections.find(x => x.id === id);
    if (s) return s;
  }
  return null;
}

/* ── 启动 ─────────────────────────────────────────────── */
loadView();
loadStore();
renderDocSelect();
renderToc();
renderForm();
applyDisplayMode();
renderCritique();
bind();
setSaveState('就绪（改动会自动存本机）');

/* ── Driver.js v1.4.0（MIT）3 步新手导览 + 提示条记忆 ───────── */
(function initPrdOnboarding() {
  const introBar = document.getElementById('prdIntroBar');
  const btnDismiss = document.getElementById('btnIntroDismiss');
  const btnTour = document.getElementById('btnTour');
  const DISMISS_KEY = 'deeprag-prd-intro-hidden';

  try {
    if (localStorage.getItem(DISMISS_KEY) === '1' && introBar) {
      introBar.hidden = true;
    }
  } catch (_e) {}

  if (btnDismiss && introBar) {
    btnDismiss.addEventListener('click', () => {
      introBar.hidden = true;
      try { localStorage.setItem(DISMISS_KEY, '1'); } catch (_e) {}
    });
  }

  function runTour() {
    const factory = window.driver && window.driver.js && window.driver.js.driver;
    if (typeof factory !== 'function') {
      showToast('导览脚本未加载，可直接按顶部 1-2-3 提示操作', true);
      return;
    }
    const tour = factory({
      showProgress: true,
      nextBtnText: '下一步',
      prevBtnText: '上一步',
      doneBtnText: '完成',
      steps: [
        {
          element: '#tourStepDoc',
          popover: {
            title: '第 1 步：先选预置 PRD 样例',
            description: '内置 2 份脱敏 PRD（DeepRAG 成本仪表盘 / IoT-AI 评测台），直接切换即可看完整案例，无需从零填写。'
          }
        },
        {
          element: '#viewSwitch',
          popover: {
            title: '第 2 步：默认阅读展示，按需切逐栏编辑',
            description: '阅读态只呈现核心结论、RICE 四象限图与路线图；切到编辑态后默认也只展开「核心 11 栏」，避免被 38 栏吓到。'
          }
        },
        {
          element: '#btnCritique',
          popover: {
            title: '第 3 步：打开 PM 评审抽屉查漏',
            description: '自动检查立项证据缺口、宪章冲突与 AI 十查风险，所有「待补项」集中在此核对。'
          }
        }
      ]
    });
    tour.drive();
  }

  if (btnTour) {
    btnTour.addEventListener('click', runTour);
  }
})();
