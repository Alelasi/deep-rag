/* DeepRAG 前端逻辑 — 原生 JS，无构建、无 CDN。
   功能：登录/注册、按用户历史、历史推荐（非按钮）、模型与速度档设置、token 流式渲染。 */
"use strict";

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const LS = {
  key: "deeprag.apiKey",
  theme: "deeprag.theme",
  coll: "deeprag.collection.v3",
  profile: "deeprag.profile",
};

const state = {
  apiKey: localStorage.getItem(LS.key) || "",
  theme: localStorage.getItem(LS.theme) || (matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark"),
  collection: localStorage.getItem(LS.coll) || "",
  profile: localStorage.getItem(LS.profile) || "balanced",
  streaming: true,
  memory: false,
  queueMode: false,
  memoryBank: [],
  session: [],
  restored: false,
  busy: false,
  stick: true,
  user: "",
  authEnabled: true,
  authMode: "login",
  suggestAll: [],
  suggestPool: [],
  profiles: [],
  runtime: null,
  started: false,
};

const SEEDS = [
  "牛顿第二定律为什么是 F=ma，而不是别的形式？",
  "元素周期表为什么按原子序数排，而不是按原子量？",
  "DNA 双螺旋结构是怎么被发现的？",
  "概率论里的中心极限定理到底在说什么？",
  "通货膨胀对普通人意味着什么？",
  "复利和单利的差别在长期里有多大？",
  "工业革命为什么先发生在英国？",
  "功利主义和义务论最大的分歧在哪里？",
  "合同成立的必备要件有哪些？",
  "认知偏差为什么会系统性地影响判断？",
  "悲剧为什么能带来快感？",
  "季风是怎么形成的？",
];

/* ── 工具 ─────────────────────────────────────────── */

function esc(s) {
  return String(s == null ? "" : s)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}
const num = (n) => Number(n || 0).toLocaleString("zh-CN");
function bytes(n) {
  const v = Number(n || 0);
  if (v < 1024) return v + " B";
  if (v < 1048576) return (v / 1024).toFixed(1) + " KB";
  return (v / 1048576).toFixed(1) + " MB";
}
function toast(msg, ms = 2200) {
  const el = $("#toast");
  el.textContent = msg;
  el.hidden = false;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => { el.hidden = true; }, ms);
}
function setTheme(t) {
  state.theme = t;
  document.documentElement.setAttribute("data-theme", t);
  document.documentElement.style.colorScheme = t;
  localStorage.setItem(LS.theme, t);
}

function mdLite(src) {
  const lines = String(src || "").replace(/\r\n/g, "\n").split("\n");
  const out = [];
  let inList = false, listTag = "ul", inQuote = false, inCode = false;
  let codeBuf = [], tableBuf = [];
  const inline = (s) => esc(s)
    .replace(/`([^`]+)`/g, "<code>$1</code>")
    .replace(/\*\*([^*]+)\*\*/g, "<b>$1</b>")
    .replace(/(^|[^*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>")
    .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, '<a href="$2" target="_blank" rel="noopener noreferrer">$1</a>');
  const flushList = () => { if (inList) { out.push(`</${listTag}>`); inList = false; } };
  const flushQuote = () => { if (inQuote) { out.push("</blockquote>"); inQuote = false; } };
  const flushTable = () => {
    if (!tableBuf.length) return;
    const rows = tableBuf.filter((l) => !/^\|?[\s:|-]+\|?$/.test(l));
    const cells = rows.map((l) => l.replace(/^\||\|$/g, "").split("|").map((c) => c.trim()));
    if (cells.length) {
      const head = cells.shift();
      out.push("<table><thead><tr>" + head.map((c) => `<th>${inline(c)}</th>`).join("") + "</tr></thead><tbody>");
      cells.forEach((r) => out.push("<tr>" + r.map((c) => `<td>${inline(c)}</td>`).join("") + "</tr>"));
      out.push("</tbody></table>");
    }
    tableBuf = [];
  };
  let inDirect = false;
  const closeDirect = () => { if (inDirect) { out.push("</div>"); inDirect = false; } };
  for (const raw of lines) {
    if (/^\s*```/.test(raw)) {
      flushList(); flushQuote(); flushTable();
      if (!inCode) { inCode = true; codeBuf = []; }
      else { out.push(`<pre><code>${esc(codeBuf.join("\n"))}</code></pre>`); inCode = false; codeBuf = []; }
      continue;
    }
    if (inCode) { codeBuf.push(raw); continue; }
    const line = raw.trimEnd();
    if (/^\|.*\|$/.test(line)) { flushList(); flushQuote(); tableBuf.push(line); continue; }
    flushTable();
    if (!line.trim()) { flushList(); flushQuote(); continue; }
    if (/^【直接回答】/.test(line.trim())) {
      flushList(); flushQuote(); closeDirect();
      const rest = line.trim().replace(/^【直接回答】\s*/, "");
      out.push(`<div class="ans-direct"><span class="ans-tag">直接回答</span>${rest ? `<p>${inline(rest)}</p>` : ""}`);
      inDirect = true;
      continue;
    }
    if (/^【(详细解释|引用来源)】/.test(line.trim())) {
      flushList(); flushQuote(); closeDirect();
      const m = line.trim().match(/^【(详细解释|引用来源)】\s*(.*)$/);
      out.push(`<h3>${m[1]}</h3>`);
      if (m[2]) out.push(`<p>${inline(m[2])}</p>`);
      continue;
    }
    if (/^>\s?/.test(line)) {
      flushList();
      if (!inQuote) { out.push("<blockquote>"); inQuote = true; }
      out.push(`<p>${inline(line.replace(/^>\s?/, ""))}</p>`);
      continue;
    }
    flushQuote();
    if (/^#{1,4}\s+/.test(line)) {
      flushList(); closeDirect();
      const lvl = Math.min(4, Math.max(3, (line.match(/^#+/) || ["#"])[0].length));
      out.push(`<h${lvl}>${inline(line.replace(/^#+\s+/, ""))}</h${lvl}>`);
      continue;
    }
    if (/^(-{3,}|\*{3,})$/.test(line.trim())) { flushList(); closeDirect(); out.push("<hr>"); continue; }
    if (/^\s*[-*+]\s+/.test(raw)) {
      if (!inList || listTag !== "ul") { flushList(); out.push("<ul>"); inList = true; listTag = "ul"; }
      out.push(`<li>${inline(raw.replace(/^\s*[-*+]\s+/, ""))}</li>`);
      continue;
    }
    if (/^\s*\d+[.)]\s+/.test(raw)) {
      if (!inList || listTag !== "ol") { flushList(); out.push("<ol>"); inList = true; listTag = "ol"; }
      out.push(`<li>${inline(raw.replace(/^\s*\d+[.)]\s+/, ""))}</li>`);
      continue;
    }
    flushList();
    out.push(`<p>${inline(line)}</p>`);
  }
  if (inCode) out.push(`<pre><code>${esc(codeBuf.join("\n"))}</code></pre>`);
  flushList(); flushQuote(); flushTable(); closeDirect();
  return out.join("");
}

/* ── HTTP ─────────────────────────────────────────── */

function headers(extra = {}) {
  const h = Object.assign({ "Content-Type": "application/json" }, extra);
  if (state.apiKey) h["X-API-Key"] = state.apiKey;
  return h;
}

async function api(path, opts = {}) {
  const res = await fetch(path, opts);
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch (_) { data = text; }
  if (res.status === 401 && opts.auth !== false) {
    showAuth("请先登录（或登录已过期）");
  }
  if (!res.ok) {
    const detail = data && data.detail ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : res.statusText;
    const err = new Error(`HTTP ${res.status} · ${detail}`.slice(0, 300));
    err.status = res.status;
    throw err;
  }
  return data;
}

function setPill(sel, stateName, value) {
  const el = $(sel);
  if (!el) return;
  const dot = el.querySelector(".dot");
  if (dot) dot.dataset.state = stateName;
  const v = el.querySelector("b") || el.querySelector("span:last-child");
  if (v && value != null) v.textContent = value;
}

/* ── 登录 ─────────────────────────────────────────── */

function showAuth(msg) {
  const box = $("#auth-screen");
  box.hidden = false;
  $("#auth-error").hidden = !msg;
  $("#auth-error").textContent = msg || "";
  setTimeout(() => $("#auth-user").focus(), 30);
}

function switchAuthMode(mode) {
  state.authMode = mode;
  $$(".auth-tab").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("#auth-submit").textContent = mode === "login" ? "登录" : "注册并登录";
  $("#auth-pass").autocomplete = mode === "login" ? "current-password" : "new-password";
}

async function submitAuth(e) {
  e.preventDefault();
  const username = $("#auth-user").value.trim();
  const password = $("#auth-pass").value;
  const errBox = $("#auth-error");
  errBox.hidden = true;
  $("#auth-submit").disabled = true;
  try {
    const path = state.authMode === "login" ? "/auth/login" : "/auth/register";
    const data = await api(path, { method: "POST", headers: headers(), body: JSON.stringify({ username, password }), auth: false });
    state.user = data.username;
    $("#auth-screen").hidden = true;
    startApp();
    toast(state.authMode === "login" ? "已登录" : "账号已创建");
  } catch (err) {
    errBox.hidden = false;
    errBox.textContent = err.message;
  } finally {
    $("#auth-submit").disabled = false;
  }
}

async function logout() {
  try { await api("/auth/logout", { method: "POST", headers: headers(), auth: false }); } catch (_) {}
  state.user = "";
  state.suggestAll = [];
  $("#chat").innerHTML = '<div class="empty" id="chat-empty"><p class="empty-title">还没有对话</p><p class="empty-sub">登录后开始。</p></div>';
  showAuth("已退出登录");
}

/* ── 状态轮询 ─────────────────────────────────────── */

async function refreshStatus() {
  try {
    const h = await api("/health", { auth: false });
    // 延迟哨兵自动降载时，这里直接说清楚，别让人以为是模型变笨了
    if (h.degraded && h.degraded.degraded) {
      setPill("#pill-health", "warn", "降载中");
    } else {
      setPill("#pill-health", "ok", "在线");
    }
    $("#ver").textContent = "v" + (h.version || "—");
    $("#side-auth").textContent = h.auth_enabled ? "API Key" : "开发模式";
  } catch (_) {
    setPill("#pill-health", "bad", "离线");
  }

  try {
    const c = await api("/collections/all");
    state.collections = c.collections || [];
    const total = c.total_points || 0;
    if (c.degraded) {
      setPill("#pill-db", "warn", "降级");
      $("#pill-db-val").textContent = "未连接";
      $("#vec-summary").textContent = c.reason || "向量库未连接";
    } else {
      setPill("#pill-db", "ok", `${state.collections.length} 集合`);
      $("#pill-db-val").textContent = `${state.collections.length} 集合 · ${num(total)} 向量`;
      const pickedObj = state.collections.find((x) => x.name === state.collection);
      const isBadPick = !pickedObj || pickedObj.compatible === false || Number(pickedObj.points || 0) <= 0;
      if (state.collections.length && isBadPick) {
        const preferred = c.default_collection
          && state.collections.find((x) => x.name === c.default_collection && x.compatible !== false);
        const compatBest = [...state.collections]
          .filter((x) => x.compatible !== false && Number(x.points || 0) > 0)
          .sort((a, b) => (b.points || 0) - (a.points || 0))[0];
        const fallback = [...state.collections].sort((a, b) => (b.points || 0) - (a.points || 0))[0];
        const chosen = preferred || compatBest || fallback;
        if (chosen) {
          state.collection = chosen.name;
          localStorage.setItem(LS.coll, state.collection);
        }
      }
      $("#side-coll").textContent = state.collection;
      const curCol = state.collections.find((x) => x.name === state.collection);
      $("#side-points").textContent = num(curCol ? curCol.points : total);
      const upColl = $("#upload-coll");
      const ixColl = $("#index-coll");
      if (upColl && (!upColl.value || upColl.value === "general_kb") && state.collection) upColl.value = state.collection;
      if (ixColl && (!ixColl.value || ixColl.value === "general_kb") && state.collection) ixColl.value = state.collection;
      $("#vec-summary").textContent = `${state.collections.length} 个集合 · 共 ${num(total)} 个向量`;
      syncCollectionSelect();
    }
  } catch (_) { /* 登录层未完成时忽略 */ }

  try {
    const s = await api("/settings/llm");
    // 胶囊显示当前实际出字的模型；发生降级时配置值与实际值不同，别让人以为还在用主模型
    const shown = s.active || s.current.model || "";
    const tag = shown && s.current.model && shown !== s.current.model ? "（降级）" : "";
    $("#pill-mode-val").textContent = `${s.current.backend}${shown ? " / " + shown : ""}${tag}`;
    state.llmInfo = s;
  } catch (_) {}
}

function syncCollectionSelect() {
  const sel = $("#qa-collection");
  if (!sel) return;
  const cols = state.collections || [];
  if (!cols.length) {
    sel.innerHTML = `<option value="${esc(state.collection)}">${esc(state.collection)}</option>`;
    return;
  }
  sel.innerHTML = cols.map((c) => {
    const incompat = c.compatible === false ? " · 维度不兼容" : "";
    const dimTag = c.dim ? ` · ${c.dim}d` : "";
    return `<option value="${esc(c.name)}">${esc(c.name)} (${num(c.points)}${dimTag}${incompat})</option>`;
  }).join("");
  if (cols.some((c) => c.name === state.collection)) sel.value = state.collection;
}

/* ── 视图 ─────────────────────────────────────────── */

function switchView(name) {
  $$(".navitem").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
  $$(".view").forEach((v) => v.classList.toggle("active", v.id === "view-" + name));
  const loaders = { history: loadHistory, vector: loadVector, evaluation: loadEvaluation, datasets: loadDatasets, budget: loadBudget };
  if (loaders[name]) loaders[name]();
}

/* ── 推荐 ─────────────────────────────────────────── */

function bigrams(s) {
  const clean = s.replace(/[\s，。？！、,.?!；;：:"'“”‘’（）()]/g, "");
  const set = new Set();
  for (let i = 0; i < clean.length - 1; i++) set.add(clean.slice(i, i + 2));
  return set;
}
function similarity(a, b) {
  const A = bigrams(a), B = bigrams(b);
  if (!A.size || !B.size) return a === b ? 1 : 0;
  let inter = 0;
  A.forEach((x) => { if (B.has(x)) inter++; });
  return inter / (A.size + B.size - inter);
}

const SUG_STOP = /^(核心|主要|基本|具体|判断|关键)?(差异|区别|不同|关系|联系|特点|特征|概念|定义|原理|方法|步骤|原因|影响|作用|意义|应用|场景|案例|例子|优势|劣势|优缺点|注意事项|依据|标准|误区|内容|问题|方面|情况|时候|东西|部分)$/;
const SUG_LEAD = /^(什么|哪些|怎么|如何|为什么|是否|多少|一下|到底|究竟|请问|能否)/;
const SUG_QWORDS = new Set(["什么", "怎么", "如何", "哪些", "哪个", "为什么", "是否", "可以", "怎样", "多少", "一下", "到底", "究竟", "请问", "能否", "是不是", "有没有",
  "经济", "物理", "化学", "生物", "数学", "历史", "哲学", "法律", "医学", "心理", "文学", "地理", "金融", "计算机"]);
const SUG_TPL_ONE = [
  (t) => `${t} 到底指什么，能举个具体例子吗？`,
  (t) => `${t} 有哪些常见的误区？`,
  (t) => `${t} 在实际场景里怎么用？`,
  (t) => `为什么 ${t} 值得单独拿出来讲？`,
];
const SUG_TPL_TWO = [
  (a, b) => `${a} 和 ${b} 是什么关系？`,
  (a, b) => `${a} 跟 ${b} 放在一起怎么理解？`,
];

function normQ(s) {
  return String(s || "").replace(/[\s？?！!。，,、；;：:"'“”‘’（）()《》]/g, "").toLowerCase();
}

/* 从历史问题里抽实体/术语：英文缩写与中文片段，去掉疑问框架词，
   再用模板重组成新问题，保证不原样复读。 */
function keyTerms(text) {
  const out = [];
  const seen = new Set();
  const add = (t) => {
    const k = t.toLowerCase();
    if (seen.has(k)) return;
    seen.add(k);
    out.push(t);
  };
  (String(text).match(/[A-Za-z][A-Za-z0-9.+#-]{1,}/g) || []).forEach(add);
  String(text)
    .replace(/[？?！!。，,、；;：:"'“”‘’（）()《》\s]/g, "|")
    .split("|")
    .forEach((seg) => {
      seg.split(/的|和|与|跟|及|在|中|里|上|下|把|被|对|给|让|是|有|要|会|能|就|也|都|还|很|更|最|着|过|了|吗|呢|吧|啊/).forEach((s) => {
        const t = s.trim();
        if (t.length < 2 || t.length > 10) return;
        if (/^\d+$/.test(t) || SUG_STOP.test(t) || SUG_QWORDS.has(t) || SUG_LEAD.test(t)) return;
        add(t);
      });
    });
  return out;
}

function buildSuggestions(history) {
  const asked = new Set(history.map(normQ));
  const terms = [];
  const seen = new Set();
  history.forEach((q) => keyTerms(q).forEach((t) => {
    const k = t.toLowerCase();
    if (!seen.has(k)) { seen.add(k); terms.push(t); }
  }));
  const pool = [];
  const push = (q) => {
    const k = normQ(q);
    if (!k || asked.has(k)) return;
    if (pool.some((p) => normQ(p) === k)) return;
    if (history.some((h) => similarity(h, q) > 0.75)) return;
    pool.push(q);
  };
  const top = terms.slice(0, 10);
  top.forEach((t, i) => push(SUG_TPL_ONE[i % SUG_TPL_ONE.length](t)));
  // 只给同一历史问题里一起出现过的术语组对比句，避免硬凑无关组合
  const pairs = new Set();
  history.forEach((q) => {
    const hit = top.filter((t) => q.includes(t));
    for (let i = 0; i < hit.length; i++) {
      for (let j = i + 1; j < hit.length; j++) {
        const a = hit[i], b = hit[j];
        if (a.includes(b) || b.includes(a)) continue;
        const latin = (t) => /^[A-Za-z]/.test(t);
        if (latin(a) !== latin(b)) continue;
        const k = [a, b].sort().join("|");
        if (pairs.has(k)) continue;
        pairs.add(k);
        push(SUG_TPL_TWO[pairs.size % SUG_TPL_TWO.length](a, b));
      }
    }
  });
  return pool;
}

async function loadSuggestions() {
  try {
    const d = await api("/history?limit=60");
    if (!d.available) return;
    const seen = new Set();
    const qs = [];
    for (const it of d.items || []) {
      const q = String(it.question || "").trim();
      if (q && !seen.has(q)) { seen.add(q); qs.push(q); }
    }
    state.suggestAll = qs;
    state.suggestPool = buildSuggestions(qs);
  } catch (_) { state.suggestAll = []; state.suggestPool = []; }
  renderSuggestions($("#q").value);
}

function renderSuggestions(seed) {
  const box = $("#suggest");
  if (!box) return;
  const label = $("#suggest-label");
  const pool = state.suggestPool || [];
  const s = String(seed || "").trim();
  let list = [];
  let why = "推断";
  if (s.length >= 2) {
    const ranked = pool.map((q) => ({ q, score: similarity(q, s) }))
      .sort((a, b) => b.score - a.score);
    const picked = [];
    for (const item of ranked) {
      if (item.score <= 0.08) break;
      // 与当前问题几乎相同的不要推荐（历史里有原句，等于把刚问的重贴一遍）
      if (item.score > 0.8) continue;
      // 候选之间也去重，避免四条里有三条是同一句话的变体
      if (picked.some((p) => similarity(p, item.q) > 0.8)) continue;
      picked.push(item.q);
      if (picked.length >= 4) break;
    }
    list = picked;
    if (!list.length) {
      const bare = s.replace(/[？?。！!,，]+$/, "");
      list = [`${bare} 具体指什么？`, `围绕「${bare}」有哪些容易混淆的概念？`];
      why = "补全";
    }
    label.textContent = "猜你想问";
  } else if (pool.length) {
    list = pool.filter((q) => !/^[^ ]{2,4} (到底|具体)/.test(q)).slice(0, 1);
    label.textContent = "根据你的历史推断";
  } else {
    list = SEEDS.slice(0, 4);
    why = "示例";
    label.textContent = "还没有历史，试试这些";
  }
  // 补足到 4 条时混入其他学科的示例题，避免整屏都是同一个领域
  if (list.length < 4) {
    const asked = new Set(list.map(normQ));
    for (const q of SEEDS) {
      if (list.length >= 4) break;
      if (asked.has(normQ(q))) continue;
      list.push(q);
    }
  }
  const items = list.slice(0, 4);
  box.innerHTML = items.map((q, i) =>
    `<button class="sug" data-q="${esc(q)}">${esc(q)}${i === 0 ? `<span class="why">${why}</span>` : ""}</button>`
  ).join("");
  $$(".sug", box).forEach((b) => {
    b.onclick = () => fillInput(b.dataset.q);
    b.addEventListener("keydown", (e) => {
      if (e.key === "Tab" && !e.shiftKey) { e.preventDefault(); fillInput(b.dataset.q); }
    });
  });
}

function fillInput(text) {
  const el = $("#q");
  el.value = text;
  el.dispatchEvent(new Event("input"));
  el.focus();
  el.setSelectionRange(text.length, text.length);
  toast("已填入输入框，按 Enter 发送", 1600);
}

/* ── 问答 ─────────────────────────────────────────── */

function newTurn(question) {
  const empty = $("#chat-empty");
  if (empty) empty.remove();
  const turn = document.createElement("div");
  turn.className = "turn";
  turn._stages = [];
  turn.innerHTML = `
    <div class="ask">${esc(question)}</div>
    <div class="reply">
      <div class="reply-head"><span class="st">检索中</span><span class="live"><b>0.0s</b> · 检索</span></div>
      <div class="progress-wrap" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="4" aria-label="回答生成进度">
        <div class="progress-bar"><i class="progress-fill" style="width:4%"></i></div>
        <span class="progress-pct">4%</span>
        <span class="progress-msg">正在连接并分析问题…</span>
      </div>
      <div class="stages"></div>
      <div class="reply-body md"></div>
      <div class="turn-extra"></div>
    </div>`;
  $("#chat").appendChild(turn);
  turn.dataset.t0 = String(Date.now());
  turn._prog = { pct: 4, cap: 8, msg: "正在连接并分析问题…", rate: 0.06, floorStep: 0.12 };
  const t0 = Date.now();
  turn._timer = setInterval(() => {
    const elapsed = (Date.now() - t0) / 1000;
    const live = turn.querySelector(".live");
    if (live) live.innerHTML = `<b>${elapsed.toFixed(1)}s</b> · ${esc(live.dataset.phase || "检索")}`;
    const pg = turn._prog;
    if (pg && pg.pct < pg.cap) {
      const rate = pg.rate != null ? pg.rate : 0.04;
      const floorStep = pg.floorStep != null ? pg.floorStep : 0.08;
      pg.pct = Math.min(pg.cap, pg.pct + (pg.cap - pg.pct) * rate + floorStep);
      applyProgress(turn, pg.pct, pg.msg);
    }
    if (pg && elapsed >= 12 && pg.pct < 76 && !String(pg.msg || "").includes("排队")) {
      applyProgress(turn, pg.pct, `${pg.msg}（云端免费模型高峰期可能排队，可点右侧停止）`);
    }
  }, 250);
  stickToBottom();
  return turn;
}

function applyProgress(turn, pct, msg, stateClass = "") {
  if (!turn) return;
  const wrap = turn.querySelector(".progress-wrap");
  if (!wrap) return;
  const clamped = Math.max(0, Math.min(100, Math.round(pct)));
  wrap.setAttribute("aria-valuenow", String(clamped));
  wrap.classList.remove("done", "error", "stopped");
  if (stateClass) wrap.classList.add(stateClass);
  const fill = wrap.querySelector(".progress-fill");
  const pctEl = wrap.querySelector(".progress-pct");
  const msgEl = wrap.querySelector(".progress-msg");
  if (fill) fill.style.width = `${clamped}%`;
  if (pctEl) pctEl.textContent = `${clamped}%`;
  if (msgEl && msg) msgEl.textContent = msg;
}

function setProgressStage(turn, pct, cap, msg, opts = {}) {
  if (!turn) return;
  const curPct = (turn._prog && typeof turn._prog.pct === "number") ? turn._prog.pct : 0;
  const nextPct = Math.max(curPct, pct);
  turn._prog = {
    pct: nextPct,
    cap: Math.max(nextPct, cap),
    msg,
    rate: opts.rate != null ? opts.rate : 0.035,
    floorStep: opts.floorStep != null ? opts.floorStep : 0.08,
  };
  applyProgress(turn, nextPct, msg);
}

function renderStages(box, stages) {
  if (!box || !Array.isArray(stages) || !stages.length) return;
  box.innerHTML = "";
  let prev = 0;
  for (const s of stages) {
    const el = document.createElement("span");
    el.className = "stage done";
    const ms = Number(s.elapsed_ms || 0);
    const delta = s.delta_ms != null ? Number(s.delta_ms) : Math.max(0, ms - prev);
    if (s.elapsed_ms != null) prev = ms;
    el.innerHTML = `<b>${(delta / 1000).toFixed(1)}s</b>${esc(s.label || s.name || "")}`;
    box.appendChild(el);
  }
}

function turnParts(turn) {
  return {
    head: turn.querySelector(".reply-head .st"),
    live: turn.querySelector(".live"),
    body: turn.querySelector(".reply-body"),
    extra: turn.querySelector(".turn-extra"),
  };
}

function credibilityBanner(p, cites) {
  const bits = [];
  let kind = "ok", title = "有据可查";
  const hasRelevantField = p.relevant_count !== undefined && p.relevant_count !== null;
  const relevant = hasRelevantField ? Number(p.relevant_count) : -1;
  const hasRelevant = hasRelevantField ? relevant > 0 : cites.length > 0;
  if (p.no_knowledge) { kind = "bad"; title = "没有知识库依据"; bits.push("检索未命中可引用片段，答案不能当作有据结论。"); }
  else if (p.used_mock_web) { kind = "warn"; title = "联网兜底为占位数据"; bits.push("Web 结果不可用，可信度低于正常链路。"); }
  else if (!hasRelevant) {
    // 相关片段 0 时仍可能用存疑片段生成并抽出引用，此时不能冒充「有据可查」。
    kind = "warn";
    title = cites.length ? "依据存疑" : "没有知识库依据";
    bits.push(cites.length
      ? "文档评分没有命中明确相关片段，答案只依据存疑片段生成，不能当作有据结论。"
      : "检索未命中可引用片段，答案不能当作有据结论。");
  }
  if (p.fact_check_skipped) {
    kind = kind === "ok" ? "warn" : kind;
    if (title === "有据可查") title = "未做事实校验";
    bits.push("当前速度档跳过逐句核查，这里没有幻觉分，不代表 0 风险。");
  } else if (p.fact_check_passed === false) {
    kind = kind === "bad" ? "bad" : "warn";
    if (title === "有据可查") title = "事实校验未通过";
    bits.push("生成后的事实校验判为不通过。");
  }
  const hs = Number(p.hallucination_score || 0);
  if (!p.fact_check_skipped && hs >= 0.6 && kind === "ok") { kind = "warn"; title = "幻觉风险偏高"; }
  const scoreNote = (!hasRelevant && !p.fact_check_skipped) ? "（基于存疑片段，不能视为 0 风险）" : "";
  const relText = hasRelevantField ? ` · 相关片段 ${Math.max(relevant, 0)} 个` : "";
  bits.push(`引用 ${cites.length} 条${relText} · ` +
    (p.fact_check_skipped ? "校验：跳过" : `幻觉分 ${hs.toFixed(2)}${scoreNote}`));
  return `<div class="banner" data-kind="${kind}"><div><b>${esc(title)}</b><span class="b-sub">${bits.join(" ")}</span></div></div>`;
}

function renderCitations(cites) {
  if (!cites || !cites.length) return "";
  const items = cites.map((c, i) => {
    const loc = c.file_page ? `第 ${esc(c.file_page)} 页` : (c.page != null ? `第 ${esc(c.page)} 块` : "");
    const badges = [];
    if (typeof c.vector_score === "number") badges.push(`<span class="cite-badge">vec ${c.vector_score.toFixed(3)}</span>`);
    if (typeof c.bm25_score === "number") badges.push(`<span class="cite-badge">BM25 ${c.bm25_score.toFixed(2)}</span>`);
    if (typeof c.rrf_score === "number") badges.push(`<span class="cite-badge">RRF ${c.rrf_score.toFixed(4)}</span>`);
    if (typeof c.rerank_score === "number") badges.push(`<span class="cite-badge">重排 ${c.rerank_score.toFixed(3)}</span>`);
    if (typeof c.match_score === "number" && c.match_score > 0) badges.push(`<span class="cite-badge">匹配 ${Math.round(c.match_score * 100)}%</span>`);
    if (c.source_collapsed_count > 0) badges.push(`<span class="cite-badge">同源折叠+${esc(c.source_collapsed_count)}</span>`);
    if (c.bib_penalized) badges.push(`<span class="cite-badge warn">参考文献降权</span>`);
    const headingLine = c.heading_path ? `<div class="cite-path">章节：${esc(c.heading_path)}</div>` : "";
    return `
    <details class="cite">
      <summary><span class="idx">[${i + 1}]</span><span class="src">${esc(c.source || "未知来源")}</span>
      ${loc ? `<span class="page">${loc}</span>` : ""}${badges.join("")}<span class="page">展开原文</span></summary>
      ${headingLine}
      <p class="txt">${esc(c.text || "（该引用没有附带原文）")}</p>
    </details>`;
  }).join("");
  return `<div class="cites"><div class="cites-title">引用</div>${items}</div>`;
}

function fmtOptNum(v, digits) {
  return (typeof v === "number" && Number.isFinite(v)) ? v.toFixed(digits) : "—";
}

function renderScoreBar(val, maxVal, cls = "") {
  if (typeof val !== "number" || !Number.isFinite(val) || maxVal <= 0) return "";
  const pct = Math.max(4, Math.min(100, Math.round((Math.max(0, val) / maxVal) * 100)));
  return `<span class="diag-bar"><i class="${cls}" style="width:${pct}%"></i></span>`;
}

function renderDiagnostics(diag) {
  if (!diag || typeof diag !== "object") return "";
  const ret = diag.retrieval || {};
  const g = diag.guardrails || {};
  const cost = diag.cost || {};
  const cands = Array.isArray(ret.candidates) ? ret.candidates : [];
  const failovers = Array.isArray(g.failover_events) ? g.failover_events : [];
  const paths = Array.isArray(ret.fusion_paths) ? ret.fusion_paths : [];
  const avoided = Number(g.llm_nodes_avoided || 0);
  const llmCalls = Number(cost.llm_calls || 0);
  const totalTok = Number(cost.total_tokens || 0);
  const inTok = Number(cost.input_tokens || 0);
  const outTok = Number(cost.output_tokens || 0);
  const hasAny = cands.length > 0 || g.refuse_triggered || g.skip_rag_reason || failovers.length > 0 || avoided > 0 || totalTok > 0 || llmCalls > 0 || ret.retrieved_count > 0;
  if (!hasAny) return "";

  const pills = [];
  if (ret.retrieved_count > 0 || paths.length > 0) {
    const pLabel = paths.length ? paths.join("+") : "未上报";
    const pCls = ret.single_path_degraded ? "warn" : (paths.length >= 2 ? "ok" : "");
    pills.push(`<span class="diag-pill ${pCls}">召回 ${esc(pLabel)}${ret.single_path_degraded ? " (单路退化)" : ""}</span>`);
  }
  const rrMode = String(ret.rerank_mode || "off");
  pills.push(`<span class="diag-pill ${rrMode === "api" || rrMode === "local" ? "ok" : ""}">重排 ${esc(rrMode === "off" ? "关闭" : rrMode)}</span>`);
  if (avoided > 0) {
    pills.push(`<span class="diag-pill ok">规则节流 省 ${avoided} 次模型节点</span>`);
  }
  if (cost.ttft_ms != null) {
    pills.push(`<span class="diag-pill">首字 ${(Number(cost.ttft_ms) / 1000).toFixed(2)}s</span>`);
  }
  if (totalTok > 0) {
    const estNote = cost.token_method === "tiktoken" ? "精确" : "估算";
    pills.push(`<span class="diag-pill">${num(totalTok)} tok (${inTok}/${outTok}·${estNote})</span>`);
  } else if (llmCalls === 0) {
    pills.push(`<span class="diag-pill ok">0 Token</span>`);
  }
  if (failovers.length > 0) {
    pills.push(`<span class="diag-pill warn">切换 ${failovers.length} 次 Failover</span>`);
  }
  if (g.offline_fallback) {
    pills.push(`<span class="diag-pill warn">离线摘要兜底</span>`);
  }
  if (g.auto_downgraded) {
    pills.push(`<span class="diag-pill warn">降载至 fast 档</span>`);
  }
  if (Number(ret.bib_penalized_count || 0) > 0) {
    pills.push(`<span class="diag-pill warn">文献降权 ${ret.bib_penalized_count} 块</span>`);
  }
  if (Number(ret.source_collapsed_total || 0) > 0) {
    pills.push(`<span class="diag-pill">同源折叠 ${ret.source_collapsed_total} 块</span>`);
  }

  const notices = [];
  if (g.refuse_triggered && g.refuse_reason) {
    notices.push(`<div class="diag-note bad"><b>拒答护栏：</b>${esc(g.refuse_reason)}</div>`);
  }
  if (g.skip_rag_reason) {
    notices.push(`<div class="diag-note ok"><b>跳过检索：</b>${esc(g.skip_rag_reason)}（直接回答，省掉检索耗时）</div>`);
  }
  if (ret.confidence_low && !g.refuse_triggered) {
    notices.push(`<div class="diag-note warn"><b>低置信度告警：</b>最高相关度 ${fmtOptNum(ret.top_score, 3)} 低于 0.5 阈值，建议人工复核</div>`);
  }
  if (g.offline_fallback && g.offline_reason) {
    notices.push(`<div class="diag-note warn"><b>模型降级：</b>${esc(g.offline_reason)}</div>`);
  }
  if (failovers.length > 0) {
    const fRows = failovers.map((ev) =>
      `<li>${esc(ev.from || "?")} → ${esc(ev.to || "?")}（${esc(ev.reason || "异常")}）</li>`
    ).join("");
    notices.push(`<div class="diag-note warn"><b>Failover 切换轨迹：</b><ul>${fRows}</ul></div>`);
  }

  let tableHtml = "";
  if (cands.length > 0) {
    const maxBm25 = Math.max(0.01, ...cands.map((d) => Math.max(0, Number(d.bm25_score || 0))));
    const maxVec = Math.max(0.01, ...cands.map((d) => Math.max(0, Number(d.vector_score || 0))));
    const maxRrf = Math.max(0.0001, ...cands.map((d) => Math.max(0, Number(d.rrf_score || 0))));
    const maxRr = Math.max(0.01, ...cands.map((d) => Math.max(0, Number(d.rerank_score || 0))));
    const gradeLabel = (gr) => gr === "relevant" ? "相关" : (gr === "ambiguous" ? "存疑" : (gr === "irrelevant" ? "剔除" : "—"));
    const rows = cands.map((d, i) => {
      const tags = [];
      if (d.bib_penalized) tags.push(`<span class="diag-tag warn">文献-0.08</span>`);
      if (d.source_collapsed_count > 0) tags.push(`<span class="diag-tag">折叠+${esc(d.source_collapsed_count)}</span>`);
      const loc = d.file_page ? `p${esc(d.file_page)}` : (d.page != null ? `#${esc(d.page)}` : "");
      const mp = Array.isArray(d.matched_paths) && d.matched_paths.length ? d.matched_paths.join("+") : "—";
      const gr = String(d.grade || "");
      return `<tr>
        <td class="diag-src" title="${esc(d.source || "")}"><span>${i + 1}. ${esc(d.source || "未知")} ${loc}</span>${tags.join("")}</td>
        <td><span class="diag-grade ${esc(gr)}">${gradeLabel(gr)}</span></td>
        <td class="num">${fmtOptNum(d.bm25_score, 2)}${renderScoreBar(d.bm25_score, maxBm25, "bm25")}</td>
        <td class="num">${fmtOptNum(d.vector_score, 3)}${renderScoreBar(d.vector_score, maxVec, "vec")}</td>
        <td class="num">${fmtOptNum(d.rrf_score, 4)}${renderScoreBar(d.rrf_score, maxRrf, "rrf")}</td>
        <td class="num">${fmtOptNum(d.rerank_score, 3)}${renderScoreBar(d.rerank_score, maxRr, "rr")}</td>
        <td class="mono">${esc(mp)}</td>
      </tr>`;
    }).join("");
    tableHtml = `<div class="diag-table-wrap"><table class="diag-table">
      <thead><tr><th>候选片段</th><th>判级</th><th>BM25</th><th>Vector</th><th>RRF</th><th>重排</th><th>命中路</th></tr></thead>
      <tbody>${rows}</tbody>
    </table></div>`;
  }

  const ruleText = Array.isArray(g.rule_nodes_executed) && g.rule_nodes_executed.length
    ? `规则直跑：${esc(g.rule_nodes_executed.join(" / "))}`
    : (g.pipeline_nodes_mode === "llm" ? "管线节点：LLM 模式" : "管线节点：规则模式");
  const modelMeta = cost.model ? ` · 实际模型 ${esc(cost.model)}` : "";
  const costMeta = Number(cost.cost_usd || 0) > 0 ? ` · 估算 $${Number(cost.cost_usd).toFixed(5)}` : " · $0（免费/本地/未定价）";
  const shouldOpen = cands.length > 0 || g.refuse_triggered || failovers.length > 0 || g.offline_fallback;

  return `<details class="diag-panel" ${shouldOpen ? "open" : ""}>
    <summary class="diag-sum">
      <span class="diag-title">透明诊断台</span>
      <span class="diag-pills">${pills.join("")}</span>
    </summary>
    <div class="diag-body">
      ${notices.join("")}
      ${tableHtml}
      <div class="diag-foot">${ruleText}${modelMeta}${costMeta}</div>
    </div>
  </details>`;
}

function renderTrace(steps, _conflicts) {
  const list = (steps || []).map((s) => `<li>${esc(s)}</li>`).join("");
  if (!list) return "";
  return `<details class="trace"><summary>执行轨迹（${(steps || []).length} 步）</summary><ol>${list}</ol></details>`;
}

function finishTurn(turn, payload, record = true) {
  // 收尾前掐掉未执行的合并帧，否则纯文本会盖掉刚渲染好的 markdown
  if (_rafId) { cancelAnimationFrame(_rafId); _rafId = 0; }
  clearInterval(turn._timer);
  const { head, live, body, extra } = turnParts(turn);
  const cites = payload.citations || [];
  const stages = (turn._stages && turn._stages.length) ? turn._stages : (payload.stages || []);
  // 若流式结束走 fallback 没触发 ev.type==="answer" 结算，也要把运行态胶囊转回完成态
  if (turn._genEl && turn._genEl.classList.contains("running")) {
    const genMs = payload.elapsed_ms && turn._stageMs != null
      ? Math.max(0, payload.elapsed_ms - turn._stageMs)
      : Math.max(0, Date.now() - Number(turn.dataset.t0 || Date.now()) - Number(turn._stageMs || 0));
    turn._genEl.className = "stage done";
    turn._genEl.innerHTML = `<b>${(genMs / 1000).toFixed(1)}s</b>生成答案`;
    const lastGen = stages.find((x) => x.name === "generate");
    if (lastGen && lastGen.delta_ms == null) lastGen.delta_ms = genMs;
  }
  const stagesBox = turn.querySelector(".stages");
  if (stagesBox && !stagesBox.children.length && stages.length) {
    renderStages(stagesBox, stages);
  }
  if (body) body.classList.remove("streaming");
  head.textContent = payload.no_knowledge ? "已拒答" : "已完成";
  applyProgress(turn, 100, payload.no_knowledge ? "已完成 · 未命中可靠依据，已拒答" : "已完成", "done");
  const modelTag = payload.model ? ` · ${esc(payload.model)}` : "";
  if (live) live.innerHTML = (payload.elapsed_ms ? `<b>${(payload.elapsed_ms / 1000).toFixed(1)}s</b> · 完成` : "完成") + modelTag;
  body.innerHTML = mdLite(payload.content || payload.answer || "（空答案）");
  extra.innerHTML = credibilityBanner(payload, cites) + renderDiagnostics(payload.diagnostics) + renderCitations(cites) + renderTrace(payload.history, payload.conflicts);
  loadSuggestions();
  if (record) rememberTurn(turn, payload, stages);
  // markdown 重排后高度会变，贴着底部时补一次对齐（含下一帧排版结算）
  if (state.stick) {
    stickToBottom();
    if (typeof requestAnimationFrame === "function") {
      requestAnimationFrame(() => { if (state.stick) stickToBottom(); });
    }
  }
}

function failTurn(turn, msg) {
  clearInterval(turn._timer);
  if (turn._genEl && turn._genEl.classList.contains("running")) {
    turn._genEl.className = "stage error";
    turn._genEl.innerHTML = `<b>中断</b>生成答案`;
  }
  const { head, live, body } = turnParts(turn);
  head.textContent = "失败";
  applyProgress(turn, 100, "请求中断或失败", "error");
  if (live) live.textContent = "中断";
  body.innerHTML = `<div class="errbox">${esc(msg)}</div>`;
}

/* ── 会话持久化 ───────────────────────────────────────
   刷新页面后当前会话要还在，跟 Web AI 一样；点「新会话」才清空。 */
const LS_SESSION = "deeprag.session.v1";

function sessionKey() {
  return `${LS_SESSION}.${state.user || "local"}`;
}

function saveSession() {
  try { localStorage.setItem(sessionKey(), JSON.stringify(state.session.slice(-40))); } catch (_) {}
}

function rememberTurn(turn, payload, stages = []) {
  const q = (turn.querySelector(".ask") || {}).textContent || "";
  if (!q) return;
  state.session.push({
    q,
    payload: {
      content: payload.content || payload.answer || "",
      citations: payload.citations || [],
      model: payload.model || "",
      elapsed_ms: payload.elapsed_ms || 0,
      no_knowledge: !!payload.no_knowledge,
      used_mock_web: !!payload.used_mock_web,
      relevant_count: payload.relevant_count ?? 0,
      fact_check_skipped: !!payload.fact_check_skipped,
      fact_check_passed: payload.fact_check_passed !== false,
      hallucination_score: Number(payload.hallucination_score || 0),
      history: payload.history || [],
      stages: stages || payload.stages || [],
      diagnostics: payload.diagnostics || {},
      mode: payload.mode || "",
    },
  });
  if (state.session.length > 40) state.session.shift();
  saveSession();
}

function restoreSession() {
  try {
    state.session = JSON.parse(localStorage.getItem(sessionKey()) || "[]") || [];
  } catch (_) { state.session = []; }
  for (const item of state.session) {
    const turn = newTurn(item.q);
    finishTurn(turn, item.payload || {}, false);
  }
  stickToBottom();
}

function clearSession() {
  state.session = [];
  try { localStorage.removeItem(sessionKey()); } catch (_) {}
  const box = $("#chat");
  box.querySelectorAll(".turn").forEach((el) => el.remove());
  if (!box.querySelector(".empty")) {
    box.innerHTML = `<div class="empty" id="chat-empty">
      <p class="empty-title">还没有对话</p>
      <p class="empty-sub">先问一句，之后这里会根据你的历史给出可复用的追问。</p>
    </div>`;
  }
  $("#q").focus();
}

function effectiveQuestion(q) {
  if (!state.memory || !state.memoryBank.length) return q;
  const ctx = state.memoryBank.slice(-2).map((m) => `问：${m.q}\n答：${m.a}`).join("\n");
  return `【上文回顾】\n${ctx}\n【当前问题】\n${q}`;
}

async function askOnce(question, turn) {
  const body = JSON.stringify({ question: effectiveQuestion(question), collection_name: state.collection, max_retries: 1, profile: state.profile });
  const signal = state.abortCtrl ? state.abortCtrl.signal : undefined;
  const { head, live, body: bodyEl } = turnParts(turn);

  if (!state.streaming) {
    const data = await api("/query", { method: "POST", headers: headers(), body });
    finishTurn(turn, data);
    return data;
  }

  const res = await fetch("/query/stream", { method: "POST", headers: headers(), body, signal });
  if (res.status === 401) { showAuth("请先登录"); throw new Error("未登录"); }
  if (!res.ok || !res.body) {
    let detail = res.statusText;
    try { detail = JSON.stringify((await res.json()).detail); } catch (_) {}
    throw new Error(`HTTP ${res.status} · ${detail}`);
  }

  const reader = res.body.getReader();
  const dec = new TextDecoder();
  let buf = "", answer = "", final = null;
  head.textContent = "生成中";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let idx;
    while ((idx = buf.indexOf("\n\n")) >= 0) {
      const chunk = buf.slice(0, idx);
      buf = buf.slice(idx + 2);
      const line = chunk.split("\n").find((l) => l.startsWith("data:"));
      if (!line) continue;
      let ev;
      try { ev = JSON.parse(line.slice(5).trim()); } catch (_) { continue; }

      if (ev.type === "accepted") {
        if (live) { live.dataset.phase = "检索"; }
        setProgressStage(turn, 6, 10, "已接收请求，准备分析问题…", { rate: 0.05, floorStep: 0.1 });
      } else if (ev.type === "stage") {
        const box = turn.querySelector(".stages");
        const prev = turn._stageMs || 0;
        const delta = Math.max(0, (ev.elapsed_ms || 0) - prev);
        turn._stageMs = ev.elapsed_ms || 0;
        turn._stages = turn._stages || [];
        const isPendingGen = ev.name === "generate";
        const stg = {
          name: ev.name || "",
          label: ev.label || ev.name || "",
          elapsed_ms: turn._stageMs,
          delta_ms: isPendingGen ? null : delta,
        };
        turn._stages.push(stg);
        if (box) {
          const el = document.createElement("span");
          el.className = isPendingGen ? "stage running" : "stage done";
          el.dataset.t0 = String(turn._stageMs);
          el.innerHTML = isPendingGen
            ? `<b>生成中</b>${esc(stg.label)}`
            : `<b>${(delta / 1000).toFixed(1)}s</b>${esc(stg.label)}`;
          box.appendChild(el);
          if (isPendingGen) turn._genEl = el;
        }
        if (ev.name === "analyze") {
          setProgressStage(turn, 12, 18, "正在向量与关键词检索…", { rate: 0.05, floorStep: 0.1 });
        } else if (ev.name === "retrieve") {
          setProgressStage(turn, 20, 26, `${stg.label}，正在筛选相关性…`, { rate: 0.05, floorStep: 0.1 });
        } else if (ev.name === "grade") {
          setProgressStage(turn, 28, 34, `${stg.label}，准备调用模型生成…`, { rate: 0.05, floorStep: 0.1 });
        } else if (ev.name === "generate") {
          // 大模型首字通常最慢，把中间大段（32%→72%）按慢速率留给等首字，避免前 1s 冲到 88%
          setProgressStage(turn, 32, 72, "等待模型返回首字…", { rate: 0.015, floorStep: 0.08 });
        }
        if (live) live.dataset.phase = isPendingGen ? "生成" : "检索";
      } else if (ev.type === "token") {
        if (live) live.dataset.phase = "生成";
        answer += ev.content || "";
        const estPct = Math.min(92, 62 + answer.length / 18);
        setProgressStage(turn, estPct, 93, `正在流式生成（已收 ${answer.length} 字）…`, { rate: 0.04, floorStep: 0.08 });
        // 按帧合并渲染：逐 token 写 DOM 会卡，纯文本铺又避免半截 markdown 被包成空段落
        queueAnswerRender(bodyEl, answer);
      } else if (ev.type === "step") {
        if (live) live.dataset.phase = "校验";
        setProgressStage(turn, 94, 98, "正在提取引用并整理校验结果…", { rate: 0.06, floorStep: 0.1 });
      } else if (ev.type === "warning") {
        toast("输入被清洗：" + [].concat(ev.content).join("；"), 3200);
      } else if (ev.type === "answer") {
        final = ev;
        if (turn._genEl && ev.elapsed_ms && turn._stageMs != null) {
          const genMs = Math.max(0, ev.elapsed_ms - turn._stageMs);
          turn._genEl.className = "stage done";
          turn._genEl.innerHTML = `<b>${(genMs / 1000).toFixed(1)}s</b>生成答案`;
          const lastGen = (turn._stages || []).find((x) => x.name === "generate");
          if (lastGen) lastGen.delta_ms = genMs;
        }
        finishTurn(turn, ev);
      } else if (ev.type === "error") {
        throw new Error(ev.detail || ev.message || "流式查询失败");
      }
    }
  }
  if (!final) {
    if (answer.trim()) {
      final = {
        type: "answer",
        content: answer,
        answer,
        citations: [],
        hallucination_score: 0,
        fact_check_passed: false,
        fact_check_skipped: true,
        relevant_count: 0,
        history: ["流式连接提前结束，已保留已收到的部分正文"],
        stages: turn._stages || [],
        mode: "",
      };
      finishTurn(turn, final);
      return final;
    }
    throw new Error("流式连接在生成完成前中断（常见于云端冷启动或免费容器重启），请重试一次");
  }
  return final;
}

async function sendQuestion(question) {
  const q = String(question || "").trim();
  if (!q || state.busy) return;
  state.stick = true;
  state.busy = true;
  state.abortCtrl = new AbortController();
  const ctrl = state.abortCtrl;
  const timeout = setTimeout(() => ctrl.abort("timeout"), 180000);
  $("#send").hidden = true;
  $("#stop").hidden = false;
  const turn = newTurn(q);
  try {
    const payload = await askOnce(q, turn);
    if (state.memory) {
      state.memoryBank.push({ q, a: String(payload.content || "").slice(0, 300) });
      if (state.memoryBank.length > 6) state.memoryBank.shift();
    }
  } catch (e) {
    if (e && (e.name === "AbortError" || String(e).includes("aborted"))) {
      clearInterval(turn._timer);
      if (turn._genEl && turn._genEl.classList.contains("running")) {
        turn._genEl.className = "stage stopped";
        turn._genEl.innerHTML = `<b>已停</b>生成答案`;
      }
      const parts = turnParts(turn);
      parts.head.textContent = "已停止";
      applyProgress(turn, (turn._prog && turn._prog.pct) || 0, "已手动停止，保留当前已收到内容", "stopped");
      if (parts.live) parts.live.textContent = "已停止";
      toast("已停止，已生成的部分保留在页面上");
    } else {
      failTurn(turn, e.message || String(e));
    }
  } finally {
    clearTimeout(timeout);
    state.abortCtrl = null;
    state.busy = false;
    $("#send").hidden = false;
    $("#stop").hidden = true;
    $("#q").focus();
  }
}

/* ── 队列 ─────────────────────────────────────────── */

/* 队列切分：一段连续文字算一条问题。
   只有「空行分隔」或者「每行都以问号结尾」才拆成多条，
   否则粘进来的长文里每一处换行都会变成一次独立提问。 */
/* 实际滚动的是整页还是 #chat 取决于容器高度：
   .app 用 min-height:100vh，内容一长就由 document 滚，只盯 #chat 会盯错对象。 */
/* 流式渲染节流：模型一秒能推几十个 token，每个都写 DOM 再滚一次会明显卡。
   合并到每帧一次，肉眼上还是连续出字。 */
let _pendingText = "";
let _rafId = 0;

function queueAnswerRender(bodyEl, text) {
  _pendingText = text;
  if (_rafId) return;
  _rafId = requestAnimationFrame(() => {
    _rafId = 0;
    if (!bodyEl) return;
    bodyEl.textContent = _pendingText;
    bodyEl.classList.add("streaming");
    if (state.stick) stickToBottom();
  });
}

function chatScroller() {
  const box = $("#chat");
  if (!box) return document.scrollingElement || document.documentElement;
  const ov = typeof getComputedStyle === "function" ? getComputedStyle(box).overflowY : "";
  if ((ov === "auto" || ov === "scroll") && box.scrollHeight > box.clientHeight + 1) {
    return box;
  }
  return box.scrollHeight - box.clientHeight > 8
    ? box
    : document.scrollingElement || document.documentElement;
}

function stickToBottom() {
  const sc = chatScroller();
  if (!sc) return;
  if (typeof sc.scrollTo === "function") {
    sc.scrollTo({ top: sc.scrollHeight, behavior: "instant" });
  } else {
    sc.scrollTop = sc.scrollHeight;
  }
}

function trackStick() {
  const sc = chatScroller();
  state.stick = sc.scrollHeight - sc.scrollTop - sc.clientHeight < 80;
}

function splitQueue(text) {
  const raw = String(text == null ? "" : text).replace(/\r\n?/g, "\n");
  const cleanLine = (s) => s.trim().replace(/^[，,、；;]+/, "").trim();
  const paras = raw.split(/\n[ \t]*\n/).map((p) => p.split("\n").map(cleanLine).filter(Boolean).join("\n")).filter(Boolean);
  if (paras.length > 1) return paras;
  const lines = raw.split("\n").map(cleanLine).filter(Boolean);
  if (lines.length > 1 && lines.every((l) => /[？?]\s*$/.test(l))) return lines;
  return lines.length ? [lines.join("\n")] : [];
}

function dedupeQueue(lines) {
  const kept = [], merged = [];
  for (const raw of lines) {
    const q = raw.trim();
    if (!q) continue;
    // 去重只针对短问句；成段的正文各自独立，撞上一个相同短语不算重复
    const short = q.length <= 60;
    const hit = short
      ? kept.find((k) => k.length <= 60 && (similarity(k, q) >= 0.8 ||
          (q.length > 6 && (k.includes(q) || q.includes(k)))))
      : null;
    if (hit) merged.push({ from: q, into: hit });
    else kept.push(q);
  }
  return { kept, merged };
}

function renderQueuePreview() {
  const { kept, merged } = dedupeQueue(splitQueue($("#queue-input").value));
  $("#queue-note").textContent = merged.length ? `${kept.length} 条待跑，${merged.length} 条判为重复已合并` : `${kept.length} 条待跑`;
  $("#queue-list").innerHTML =
    merged.map((m) => `<div class="qitem"><span class="st">合并</span><span class="t">${esc(m.from)} → ${esc(m.into)}</span></div>`).join("") +
    kept.map((q) => `<div class="qitem" data-q="${esc(q)}"><span class="st">待跑</span><span class="t">${esc(q)}</span></div>`).join("");
}

async function runQueue() {
  const { kept } = dedupeQueue(splitQueue($("#queue-input").value));
  if (!kept.length) return toast("队列为空");
  if (state.busy) return toast("先等当前查询结束");
  $("#queue-run").disabled = true;
  const rows = $$("#queue-list .qitem[data-q]");
  for (let i = 0; i < kept.length; i++) {
    const row = rows[i];
    if (row) { row.className = "qitem running"; row.querySelector(".st").textContent = "运行"; }
    const turn = newTurn(kept[i]);
    try {
      const p = await askOnce(kept[i], turn);
      if (row) { row.className = "qitem done"; row.querySelector(".st").textContent = p.no_knowledge ? "拒答" : "完成"; }
    } catch (e) {
      failTurn(turn, e.message || String(e));
      if (row) { row.className = "qitem fail"; row.querySelector(".st").textContent = "失败"; }
    }
  }
  $("#queue-run").disabled = false;
}

/* ── 历史 ─────────────────────────────────────────── */

async function loadHistory() {
  let q = $("#hist-q").value.trim();
  // 浏览器会把账号名自动填进这个文本框（两个 input 长得一样），
  // 于是每次进历史页都带着 q=abc 去过滤，明明有记录也显示"没有匹配"。
  if (q && state.user && q === state.user) {
    $("#hist-q").value = "";
    q = "";
  }
  const box = $("#hist-list");
  box.innerHTML = `<div class="skel"></div><div class="skel" style="width:80%"></div>`;
  try {
    const data = await api(`/history?limit=100${q ? `&q=${encodeURIComponent(q)}` : ""}`);
    if (!data.available) { box.innerHTML = `<p class="muted">历史不可用：${esc(data.reason || "")}</p>`; return; }
    if (!data.items.length) {
      const legacy = Number(data.legacy_total || 0);
      const who = state.user ? `当前账号 ${esc(state.user)} ` : "";
      box.innerHTML = `<p class="muted">${q ? "没有匹配的记录。" : `${who}还没有历史记录，去问答台问一句。`}</p>` +
        (legacy && !q ? `<div class="legacy-tip"><p>检测到旧版单机历史 ${num(legacy)} 条（未归属账号）。</p>
          <button class="btn" id="btn-import-legacy" type="button">导入到当前账号</button></div>` : "");
      const imp = $("#btn-import-legacy");
      if (imp) imp.onclick = async () => {
        imp.disabled = true;
        imp.textContent = "导入中…";
        try {
          const r = await api("/history/import-legacy", { method: "POST", headers: headers() });
          toast(`已导入 ${num(r.imported)} 条`, 2600);
          loadHistory();
          loadSuggestions();
        } catch (e) {
          toast("导入失败：" + e.message, 3200);
          imp.disabled = false;
          imp.textContent = "导入到当前账号";
        }
      };
      return;
    }
    // 同一个问题反复问过就合并成一条，右侧标次数，否则列表被十几条同题刷屏
    const groups = [];
    const seen = new Map();
    data.items.forEach((it, i) => {
      const key = (it.question || "").trim();
      const hit = seen.get(key);
      if (hit) { hit.n += 1; return; }
      const g = { it, i, n: 1 };
      seen.set(key, g);
      groups.push(g);
    });
    box.innerHTML = groups.map((g, gi) => `
      <button class="listrow" data-g="${gi}">
        <span class="t">${esc(g.it.question || "（空）")}</span>
        <span class="meta">${g.n > 1 ? `×${g.n} · ` : ""}${esc((g.it.timestamp || "").slice(5, 16).replace("T", " "))}</span>
      </button>`).join("");
    box._groups = groups;
    $$(".listrow", box).forEach((btn) => {
      btn.onclick = () => {
        $$(".listrow", box).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const it = box._groups[Number(btn.dataset.g)].it;
        $("#hist-detail").innerHTML = `<h2>${esc(it.question || "")}</h2>
          <p class="muted">${esc(it.timestamp || "")} · 模式 ${esc(it.mode || "—")}</p>
          <div class="md">${mdLite(it.answer || "")}</div>
          ${renderCitations(it.citations || [])}${renderTrace(it.agent_trace || [], [])}`;
      };
    });
    $("#hist-detail").innerHTML = `<p class="muted">共 ${num(data.total)} 条（去重后 ${groups.length} 条），仅当前账号可见。选左侧一条查看。</p>`;
  } catch (e) {
    box.innerHTML = `<p class="muted">读取失败：${esc(e.message)}</p>`;
  }
}

/* ── 向量库 ───────────────────────────────────────── */

async function loadVector() {
  const box = $("#vec-colls");
  box.innerHTML = `<div class="skel"></div>`;
  await refreshStatus();
  try {
    const data = await api("/collections/all");
    if (data.degraded || !data.collections.length) {
      box.innerHTML = `<p class="muted">${esc(data.reason || "没有可用集合")}</p>`;
    } else {
      box.innerHTML = data.collections.map((c) => `
        <button class="listrow" data-name="${esc(c.name)}"><span class="t">${esc(c.name)}</span><span class="meta">${num(c.points)} 点</span></button>`).join("");
      $$(".listrow", box).forEach((btn) => {
        btn.onclick = () => {
          $$(".listrow", box).forEach((b) => b.classList.remove("active"));
          btn.classList.add("active");
          state.collection = btn.dataset.name;
          localStorage.setItem(LS.coll, state.collection);
          loadCollectionDocs(btn.dataset.name);
        };
      });
    }
  } catch (e) { box.innerHTML = `<p class="muted">读取失败：${esc(e.message)}</p>`; }

  try {
    const p = await api("/parsers");
    const exts = (p.active_exts || p.parser_exts || []).filter(Boolean);
    $("#upload-exts").textContent = exts.length ? "支持 " + exts.join(" ") : "解析器信息不可用";
  } catch (_) { $("#upload-exts").textContent = "解析器信息需登录"; }
}

function vecDocHtml(d, i) {
  const src = d.source || (d.meta && (d.meta.source || d.meta.doc_id)) || "片段";
  const tag = d.match === "keyword" ? "关键词" : d.match === "semantic" ? "语义" : "";
  const badge = tag ? `<span class="meta">${tag}</span>` : "";
  return `<details class="cite" ${i === 0 ? "open" : ""}>
    <summary><span class="idx">#${esc(String(d.id).slice(0, 8))}</span><span class="src">${esc(src)}</span>${badge}</summary>
    <p class="txt">${esc(d.content || "")}</p>
  </details>`;
}

async function loadCollectionDocs(name) {
  const box = $("#vec-docs");
  $("#vec-docs-hint").textContent = name;
  box.innerHTML = `<div class="skel"></div>`;
  try {
    const data = await api(`/collections/${encodeURIComponent(name)}/docs?limit=12`);
    if (!data.available) { box.innerHTML = `<p class="muted">${esc(data.reason || "读取失败")}</p>`; return; }
    box.innerHTML = data.items.map(vecDocHtml).join("") || `<p class="muted">该集合没有可读片段。</p>`;
  } catch (e) { box.innerHTML = `<p class="muted">读取失败：${esc(e.message)}</p>`; }
}

async function searchCollection(name, q) {
  const box = $("#vec-docs");
  const hint = $("#vec-docs-hint");
  if (!q) return loadCollectionDocs(name);
  hint.textContent = `${name} · 搜索中`;
  box.innerHTML = `<div class="skel"></div>`;
  try {
    const data = await api(`/collections/${encodeURIComponent(name)}/search?q=${encodeURIComponent(q)}&limit=8`);
    if (!data.available) { hint.textContent = name; box.innerHTML = `<p class="muted">${esc(data.reason || "检索不可用")}</p>`; return; }
    hint.textContent = `${name} · 「${q}」 · ${data.items.length} 条命中`;
    box.innerHTML = data.items.map(vecDocHtml).join("") || `<p class="muted">没有命中，换个词试试。</p>`;
  } catch (e) { hint.textContent = name; box.innerHTML = `<p class="muted">检索失败：${esc(e.message)}</p>`; }
}

/* ── 评估 / 数据集 / 预算 ─────────────────────────── */

async function loadEvaluation() {
  const box = $("#eval-list");
  box.innerHTML = `<div class="skel"></div>`;
  try {
    const data = await api("/evaluation/reports");
    // 半成品和备份件不进列表：.partial/.bak/backup 这类是跑测中途留下的，点开也没意义
    const items = (data.items || []).filter((f) => !/(\.partial\.|\.bak|backup)/i.test(f.name));
    if (!data.available || !items.length) { box.innerHTML = `<p class="muted">${esc(data.reason || "没有报告文件")}</p>`; return; }
    box.innerHTML = items.map((f, i) => `<button class="listrow" data-i="${i}"><span class="t">${esc(f.name)}</span><span class="meta">${bytes(f.size)}</span></button>`).join("");
    box._items = items;
    $$(".listrow", box).forEach((btn) => {
      btn.onclick = async () => {
        $$(".listrow", box).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const f = box._items[Number(btn.dataset.i)];
        $("#eval-detail").innerHTML = `<div class="skel"></div>`;
        try {
          const r = await api(`/evaluation/reports/${encodeURIComponent(f.name)}`);
          const isJson = f.name.toLowerCase().endsWith(".json");
          $("#eval-detail").innerHTML = `<h2>${esc(r.name)}</h2>
            <p class="muted">${bytes(r.size)} · ${isJson ? "JSON 原文" : "Markdown 渲染"}${r.truncated ? " · 已截断 200KB" : ""}</p>
            ${isJson ? `<pre>${esc(r.content)}</pre>` : `<div class="md">${mdLite(r.content)}</div>`}`;
        } catch (e) { $("#eval-detail").innerHTML = `<p class="muted">读取失败：${esc(e.message)}</p>`; }
      };
    });
  } catch (e) { box.innerHTML = `<p class="muted">读取失败：${esc(e.message)}</p>`; }
}

async function loadDatasets() {
  const box = $("#ds-list");
  box.innerHTML = `<div class="skel"></div>`;
  try {
    const data = await api("/evaluation/datasets");
    const items = (data.items || []).filter((d) => !/(\.bak|backup|\.partial\.)/i.test(d.name));
    if (!items.length) { box.innerHTML = `<p class="muted">没有找到数据集文件。</p>`; return; }
    box.innerHTML = items.map((d, i) => `<button class="listrow" data-i="${i}"><span class="t">${esc(d.name)}</span><span class="meta">${num(d.count)} 条</span></button>`).join("");
    box._items = items;
    $$(".listrow", box).forEach((btn) => {
      btn.onclick = () => {
        $$(".listrow", box).forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        loadDatasetCases(box._items[Number(btn.dataset.i)].name);
      };
    });
  } catch (e) { box.innerHTML = `<p class="muted">读取失败：${esc(e.message)}</p>`; }
}

async function loadDatasetCases(name) {
  const box = $("#ds-detail");
  box.innerHTML = `<div class="skel"></div>`;
  try {
    const data = await api(`/evaluation/datasets/${encodeURIComponent(name)}?limit=120`);
    if (!data.cases.length) { box.innerHTML = `<p class="muted">该数据集没有可用用例。</p>`; return; }
    box.innerHTML = `<h2>${esc(name)}</h2><p class="muted">前 ${data.cases.length} 条 · 共 ${data.total} 条</p>` +
      data.cases.map((c, i) => `
        <div class="listrow" style="cursor:default;align-items:flex-start">
          <span class="meta" style="min-width:34px">${i + 1}</span>
          <span class="t" style="white-space:normal;overflow:visible">${esc(c.question || "（无问题字段）")}
            ${c.answer ? `<span class="muted" style="display:block">参考：${esc(c.answer)}</span>` : ""}
            ${c.category ? `<span class="badge" style="margin-top:4px">${esc(c.category)}</span>` : ""}</span>
          <button class="btn small ghost" data-q="${esc(c.question || "")}">填入</button>
        </div>`).join("");
    $$("#ds-detail .btn[data-q]").forEach((b) => {
      b.onclick = () => {
        if (!b.dataset.q) return toast("这条没有 question 字段");
        switchView("qa");
        fillInput(b.dataset.q);
      };
    });
  } catch (e) { box.innerHTML = `<p class="muted">读取失败：${esc(e.message)}</p>`; }
}

async function loadBudget() {
  const box = $("#budget-stats");
  try {
    const data = await api("/budget");
    const b = data.budget || {};
    box.innerHTML = `
      <div class="stat"><div class="k">累计成本</div><div class="v">$${Number(data.total_cost_usd || 0).toFixed(4)}</div></div>
      <div class="stat"><div class="k">调用次数</div><div class="v">${num(data.total_calls)}</div></div>
      <div class="stat"><div class="k">Token 总量</div><div class="v">${num(data.total_tokens)}</div></div>
      <div class="stat"><div class="k">预算上限</div><div class="v">${b.budget_usd != null ? "$" + Number(b.budget_usd).toFixed(2) : "未设置"}</div></div>
      <div class="stat"><div class="k">硬拦截</div><div class="v">${b.enforce ? "开启" : "关闭"}</div></div>`;
    if (b.budget_usd != null) {
      $("#budget-usd").value = Number(b.budget_usd).toFixed(2);
      $("#budget-thr").value = Number(b.warning_threshold || 0.8);
      $("#budget-enforce").checked = !!b.enforce;
    }
  } catch (e) { box.innerHTML = `<p class="muted">不可用：${esc(e.message)}</p>`; }
  try {
    const res = await fetch("/metrics");
    $("#metrics-box").textContent = (await res.text()).split("\n").slice(0, 60).join("\n");
  } catch (_) { $("#metrics-box").textContent = "读取失败"; }
}

/* ── 设置 ─────────────────────────────────────────── */

async function loadSettings() {
  try {
    const llm = await api("/settings/llm");
    const sel = $("#set-backend");
    sel.innerHTML = llm.backends.map((b) =>
      `<option value="${esc(b.name)}">${esc(b.name)}${b.key_configured ? "" : "（未配 key）"}</option>`).join("");
    sel.value = llm.current.backend;
    sel.onchange = () => loadModelOptions(sel.value, "");
    await loadModelOptions(llm.current.backend, llm.current.model || "");
    renderChain(llm);
  } catch (e) { toast("模型设置读取失败：" + e.message); }

  try {
    const rt = await api("/settings/runtime");
    state.runtime = rt;
    state.profiles = rt.profiles || [];
    $("#set-reranker").checked = !!rt.reranker;
    $("#set-mode").value = rt.retrieval_mode || "enhanced";
    $("#set-readonly").textContent = rt.note || "";
    renderProfiles();
  } catch (e) { toast("检索设置读取失败：" + e.message); }
}

function renderChain(llm) {
  const el = $("#set-chain");
  if (!el) return;
  const chain = llm.chain || [];
  const parts = [];
  if (chain.length) {
    const alive = llm.active ? ` ｜ 实际出字：${llm.active}` : "";
    parts.push(`降级链：${chain.join(" → ")}${alive}`);
  }
  const last = llm.auto_smart_last || {};
  if (llm.current && llm.current.backend === "auto_smart" && last.model) {
    parts.push(`智能选模最近命中：[${last.tier || "fast"} / ${last.question_type || "default"}] ${last.provider}/${last.model}`);
  }
  const pool = llm.key_pool || [];
  if (pool.length) {
    const summary = pool.map((s) => {
      const cd = s.cooldown_s > 0 ? `冷却${s.cooldown_s}s` : s.status;
      return `${s.provider}(${s.masked_key})[${cd}]`;
    }).join(" · ");
    parts.push(`Key 池(${pool.length})：${summary}`);
  }
  el.textContent = parts.join("\n");
}

let _modelReqSeq = 0;

async function loadModelOptions(backend, current) {
  const box = $("#set-model");
  if (!box) return;
  const reqSeq = ++_modelReqSeq;
  const small = !!($("#set-small-models") && $("#set-small-models").checked);
  box.innerHTML = `<option value="">读取中…</option>`;
  try {
    const d = await api(`/settings/models?backend=${encodeURIComponent(backend)}&include_small=${small ? "true" : "false"}`);
    if (reqSeq !== _modelReqSeq) return;
    const list = d.models || [];
    if (!list.length) {
      box.innerHTML = `<option value="">该后端没有 ≥30B 的可用模型</option>`;
      if (current) {
        const opt = document.createElement("option");
        opt.value = current;
        opt.textContent = `${current} · 当前值（<30B / 未标注）`;
        box.insertBefore(opt, box.firstChild);
        box.value = current;
      }
      $("#set-llm-note").textContent = "小模型（<30B）按你的口径不列出，可勾选下方开关查看";
      return;
    }
    box.innerHTML = list.map((m) =>
      `<option value="${esc(m.id)}">${esc(m.id)} · ${esc(m.size_label)}${m.free ? " · 免费" : ""}</option>`).join("");
    if (current && list.some((m) => m.id === current)) {
      box.value = current;
    } else if (current) {
      // 当前模型的参数量未标注或在 30B 以下：单独列出来，别让下拉静默跳到别的模型
      const opt = document.createElement("option");
      opt.value = current;
      opt.textContent = `${current} · 当前值（未达 30B / 未标注）`;
      box.insertBefore(opt, box.firstChild);
      box.value = current;
    }
    $("#set-llm-note").textContent = list.some((m) => m.params_b)
      ? `共 ${list.length} 个 ≥30B 模型`
      : `共 ${list.length} 个模型（厂商未公开参数量）`;
  } catch (e) {
    if (reqSeq !== _modelReqSeq) return;
    box.innerHTML = current
      ? `<option value="${esc(current)}">${esc(current)} · 读取失败（沿用当前）</option>`
      : `<option value="">${esc(e.message || "读取失败")}</option>`;
    if ($("#set-llm-note")) $("#set-llm-note").textContent = "模型列表加载失败：" + (e.message || "");
  }
}

function renderProfiles() {
  const box = $("#set-profiles");
  if (!box) return;
  box.innerHTML = state.profiles.map((p) => `
    <button class="profile ${p.name === state.profile ? "active" : ""}" data-p="${esc(p.name)}">
      <b>${esc(p.label)}</b><span>top_k ${p.top_k} · ${esc(p.note)}</span>
    </button>`).join("");
  $$(".profile", box).forEach((b) => {
    b.onclick = () => {
      state.profile = b.dataset.p;
      localStorage.setItem(LS.profile, state.profile);
      renderProfiles();
      toast(`已切到${state.profiles.find((x) => x.name === state.profile)?.label || state.profile}档`);
    };
  });
}

/* ── 事件绑定 ─────────────────────────────────────── */

function wire() {
  setTheme(state.theme);
  $$(".navitem").forEach((b) => b.onclick = () => switchView(b.dataset.view));
  $$(".auth-tab").forEach((b) => b.onclick = () => switchAuthMode(b.dataset.mode));
  $("#auth-form").onsubmit = submitAuth;
  $("#pill-user").onclick = () => {
    if (!state.authEnabled) {
      toast("当前为免登录演示模式");
      return;
    }
    if (state.user && (typeof window.confirm !== "function" || window.confirm(`退出当前账号「${state.user}」吗？`))) {
      logout();
    }
  };

  $("#btn-theme").onclick = () => setTheme(state.theme === "dark" ? "light" : "dark");
  $("#btn-refresh").onclick = () => { refreshStatus(); loadSuggestions(); toast("状态已刷新"); };
  $("#btn-settings").onclick = async () => { $("#drawer").hidden = false; await loadSettings(); };
  $("#drawer-close").onclick = () => { $("#drawer").hidden = true; };
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !$("#drawer").hidden) $("#drawer").hidden = true;
  });

  $("#set-llm-save").onclick = async () => {
    try {
      await api("/settings/llm", { method: "POST", headers: headers(), body: JSON.stringify({ backend: $("#set-backend").value, model: $("#set-model").value.trim() }) });
      toast("模型已切换");
      refreshStatus();
      // 切完重读一次设置，降级链会跟着变
      try { renderChain(await api("/settings/llm")); } catch (_e) { /* 读不到就沿用旧的 */ }
    } catch (e) { toast("切换失败：" + e.message); }
  };
  const smallBox = $("#set-small-models");
  if (smallBox) smallBox.onchange = () => loadModelOptions($("#set-backend").value, $("#set-model").value);
  $("#set-runtime-save").onclick = async () => {
    try {
      await api("/settings/runtime", { method: "POST", headers: headers(), body: JSON.stringify({ reranker: $("#set-reranker").checked, retrieval_mode: $("#set-mode").value }) });
      toast("检索设置已保存");
    } catch (e) { toast("保存失败：" + e.message); }
  };

  $("#btn-key").onclick = () => { $("#key-input").value = state.apiKey; $("#modal-key").hidden = false; $("#key-input").focus(); };
  $("#key-save").onclick = () => {
    state.apiKey = $("#key-input").value.trim();
    if (state.apiKey) localStorage.setItem(LS.key, state.apiKey); else localStorage.removeItem(LS.key);
    $("#modal-key").hidden = true;
    toast(state.apiKey ? "Key 已保存" : "Key 已清除");
  };
  $("#key-clear").onclick = () => { state.apiKey = ""; localStorage.removeItem(LS.key); $("#key-input").value = ""; $("#modal-key").hidden = true; toast("Key 已清除"); };
  $("#modal-key").onclick = (e) => { if (e.target.id === "modal-key") $("#modal-key").hidden = true; };

  $("#opt-stream").onchange = (e) => { state.streaming = e.target.checked; };
  $("#opt-memory").onchange = (e) => {
    state.memory = e.target.checked;
    if (!state.memory) state.memoryBank = [];
    toast(state.memory ? "多轮记忆已开（浏览器侧拼上文）" : "多轮记忆已关");
  };
  const qaColl = $("#qa-collection");
  if (qaColl) {
    qaColl.onchange = () => {
      state.collection = qaColl.value;
      localStorage.setItem(LS.coll, state.collection);
      $("#side-coll").textContent = state.collection;
      const curCol = (state.collections || []).find((x) => x.name === state.collection);
      if (curCol) $("#side-points").textContent = num(curCol.points);
      toast(`已切换到知识库：${state.collection}`);
    };
  }
  $("#opt-queue").onchange = (e) => {
    state.queueMode = e.target.checked;
    $("#queue-panel").hidden = !state.queueMode;
    $("#composer").hidden = state.queueMode;
    $(".suggest-wrap").hidden = state.queueMode;
    const dp = $("#demo-presets-wrap");
    if (dp) dp.hidden = state.queueMode;
    if (state.queueMode) renderQueuePreview();
  };

  $$("#demo-presets .chip").forEach((b) => {
    b.onclick = () => {
      if (state.busy) return toast("正在回答上一个问题，请稍候");
      const presetQ = b.dataset.q || "";
      if (presetQ) sendQuestion(presetQ);
    };
  });

  const q = $("#q");
  q.addEventListener("input", () => {
    q.style.height = "auto";
    q.style.height = Math.min(160, q.scrollHeight) + "px";
    clearTimeout(wire._t);
    wire._t = setTimeout(() => renderSuggestions(q.value), 220);
  });
  q.addEventListener("keydown", (e) => {
    if (e.key === "Tab" && !e.shiftKey && !q.value.trim()) {
      const first = $("#suggest .sug");
      if (first && first.dataset.q) {
        e.preventDefault();
        fillInput(first.dataset.q);
      }
      return;
    }
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) {
      e.preventDefault();
      const v = q.value;
      if (!v.trim()) return;
      q.value = ""; q.style.height = "auto";
      sendQuestion(v);
    }
  });
  $("#composer").onsubmit = (e) => {
    e.preventDefault();
    const v = q.value;
    if (!v.trim()) return;
    q.value = ""; q.style.height = "auto";
    sendQuestion(v);
  };

  $("#stop").onclick = () => { if (state.abortCtrl) state.abortCtrl.abort("user"); };
  $("#queue-input").addEventListener("input", renderQueuePreview);
  // 往上翻看历史对话时记下来，别让流式输出把人拽回底部。
  // scroll 不冒泡，用捕获阶段才收得到 #chat 和外层 document 的滚动。
  document.addEventListener("scroll", trackStick, { passive: true, capture: true });
  $("#btn-new-chat").onclick = () => { clearSession(); toast("已开新会话"); };
  $("#queue-run").onclick = runQueue;
  $("#queue-clear").onclick = () => { $("#queue-input").value = ""; $("#queue-list").innerHTML = ""; $("#queue-note").textContent = ""; };

  $("#hist-reload").onclick = loadHistory;
  $("#hist-q").addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); loadHistory(); } });
  $("#vec-reload").onclick = loadVector;
  $("#vec-search").onclick = () => searchCollection(state.collection, $("#vec-q").value.trim());
  $("#vec-q").addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); searchCollection(state.collection, $("#vec-q").value.trim()); }
  });
  $("#eval-reload").onclick = loadEvaluation;
  $("#ds-reload").onclick = loadDatasets;
  $("#budget-reload").onclick = loadBudget;

  $("#upload-form").onsubmit = async (e) => {
    e.preventDefault();
    const input = $("#upload-file");
    if (!input.files.length) return toast("先选文件");
    const fd = new FormData();
    for (const f of input.files) fd.append("files", f);
    fd.append("collection", $("#upload-coll").value.trim() || "general_kb");
    const box = $("#upload-result");
    box.innerHTML = `<span class="muted">上传中…</span>`;
    try {
      const res = await fetch("/documents/upload", { method: "POST", headers: state.apiKey ? { "X-API-Key": state.apiKey } : {}, body: fd });
      const data = await res.json();
      if (!res.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
      const rej = (data.rejected || []).map((r) => `<li><span class="bad">拒收</span> ${esc(r.filename)} — ${esc(r.reason)}</li>`).join("");
      box.innerHTML = `<p><span class="ok">接收 ${(data.accepted || []).length} 个</span>，拒收 ${(data.rejected || []).length} 个</p>
        <p class="muted">stats: ${esc(JSON.stringify(data.stats || {}))}</p>${rej ? `<ul>${rej}</ul>` : ""}`;
      loadVector();
    } catch (err) { box.innerHTML = `<span class="bad">失败：${esc(err.message)}</span>`; }
  };

  $("#index-form").onsubmit = async (e) => {
    e.preventDefault();
    const box = $("#index-result");
    box.innerHTML = `<span class="muted">索引中…</span>`;
    try {
      const data = await api("/index/incremental", { method: "POST", headers: headers(), body: JSON.stringify({
        directory: $("#index-dir").value.trim(), collection: $("#index-coll").value.trim() || "general_kb",
        mode: $("#index-mode").value, prune: $("#index-prune").checked,
      }) });
      box.innerHTML = `<p class="muted">完成：${esc(JSON.stringify(data.stats || {}))}</p>`;
      loadVector();
    } catch (err) { box.innerHTML = `<span class="bad">失败：${esc(err.message)}</span>`; }
  };

  $("#budget-form").onsubmit = async (e) => {
    e.preventDefault();
    const box = $("#budget-result");
    box.innerHTML = `<span class="muted">保存中…</span>`;
    try {
      const data = await api("/budget", { method: "POST", headers: headers(), body: JSON.stringify({
        budget_usd: Number($("#budget-usd").value), warning_threshold: Number($("#budget-thr").value),
        enforce: $("#budget-enforce").checked,
      }) });
      box.innerHTML = `<span class="ok">已保存</span> <span class="muted">${esc(JSON.stringify(data.budget || {}))}</span>`;
      loadBudget();
    } catch (err) { box.innerHTML = `<span class="bad">失败：${esc(err.message)}</span>`; }
  };

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape") { $("#modal-key").hidden = true; $("#drawer").hidden = true; }
  });
}

/* ── 启动 ─────────────────────────────────────────── */

function startApp() {
  $("#auth-screen").hidden = true;
  $("#pill-user").textContent = state.user === "local" ? "本地模式" : state.user;
  $("#side-user").textContent = state.user === "local" ? "本地" : state.user;
  refreshStatus();
  if (!state.restored) {
    state.restored = true;
    restoreSession();
  }
  loadSuggestions();
  if (!state.started) {
    state.started = true;
    setInterval(refreshStatus, 20000);
    // 每 6 小时静默续期一次 7 天会话 cookie，长期开着标签页也不会中途 401
    setInterval(() => { api("/auth/me", { auth: false }).catch(() => {}); }, 6 * 3600 * 1000);
  }
}

(async function boot() {
  wire();
  try {
    const me = await api("/auth/me", { auth: false });
    state.authEnabled = !!me.web_auth_enabled;
    if (state.authEnabled && !me.authenticated) { showAuth(); return; }
    state.user = me.username || "local";
    startApp();
  } catch (e) {
    startApp();
    toast("后端不可用：" + e.message, 4200);
  }
})();
