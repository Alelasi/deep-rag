(function (root, factory) {
  if (typeof module === 'object' && module.exports) {
    module.exports = factory();
  } else {
    root.EvalMetrics = factory();
  }
}(typeof globalThis !== 'undefined' ? globalThis : this, function () {
  'use strict';

  var MAX_IMPORT_BYTES = 2 * 1024 * 1024;
  var MAX_IMPORT_ROWS = 50000;
  var MAX_FIELD_LEN = 2000;
  var INVALID_LABEL_TOKENS = {
    'nan': true,
    'infinity': true,
    '+infinity': true,
    '-infinity': true,
    'null': true,
    'undefined': true
  };

  function escapeHtml(value) {
    var str = value === null || value === undefined ? '' : String(value);
    return str
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;')
      .replace(/`/g, '&#96;');
  }

  function safeDiv(num, den) {
    if (!Number.isFinite(num) || !Number.isFinite(den) || den === 0) {
      return 0;
    }
    return num / den;
  }

  function roundTo(num, digits) {
    if (!Number.isFinite(num)) {
      return 0;
    }
    var factor = Math.pow(10, digits || 4);
    return Math.round((num + Number.EPSILON) * factor) / factor;
  }

  function normalizeLabel(rawValue, fieldName) {
    if (rawValue === null || rawValue === undefined) {
      throw new Error('字段 "' + fieldName + '" 不能为空');
    }
    if (typeof rawValue === 'boolean' || typeof rawValue === 'object') {
      throw new Error('字段 "' + fieldName + '" 必须是文本或有限数字标签');
    }
    if (typeof rawValue === 'number') {
      if (!Number.isFinite(rawValue)) {
        throw new Error('字段 "' + fieldName + '" 包含非法数值 (NaN/Infinity)');
      }
      return String(rawValue);
    }
    var text = String(rawValue).trim();
    if (!text) {
      throw new Error('字段 "' + fieldName + '" 不能为空字符串');
    }
    if (text.length > MAX_FIELD_LEN) {
      throw new Error('字段 "' + fieldName + '" 长度超过上限 (' + MAX_FIELD_LEN + ' 字符)');
    }
    if (INVALID_LABEL_TOKENS[text.toLowerCase()]) {
      throw new Error('字段 "' + fieldName + '" 包含保留非法值 "' + text + '"');
    }
    return text;
  }

  function normalizeId(rawId, rowIndex) {
    if (rawId === null || rawId === undefined) {
      throw new Error('第 ' + (rowIndex + 1) + ' 行缺少 id 字段');
    }
    if (typeof rawId === 'number' && !Number.isFinite(rawId)) {
      throw new Error('第 ' + (rowIndex + 1) + ' 行 id 包含非法数值 (NaN/Infinity)');
    }
    if (typeof rawId === 'object') {
      throw new Error('第 ' + (rowIndex + 1) + ' 行 id 格式非法');
    }
    var text = String(rawId).trim();
    if (!text) {
      throw new Error('第 ' + (rowIndex + 1) + ' 行 id 不能为空');
    }
    if (text.length > 256) {
      throw new Error('第 ' + (rowIndex + 1) + ' 行 id 超过 256 字符上限');
    }
    if (INVALID_LABEL_TOKENS[text.toLowerCase()]) {
      throw new Error('第 ' + (rowIndex + 1) + ' 行 id 包含保留非法值 "' + text + '"');
    }
    return text;
  }

  /**
   * 计算二分类混淆矩阵及 FPR / FNR / F1 等指标
   * @param {Array<{actual: boolean, predicted: boolean}>} pairs
   */
  function computeBinaryConfusion(pairs) {
    if (!Array.isArray(pairs)) {
      throw new Error('computeBinaryConfusion 需要数组输入');
    }
    var tp = 0;
    var fp = 0;
    var tn = 0;
    var fn = 0;
    for (var i = 0; i < pairs.length; i++) {
      var item = pairs[i];
      var actual = Boolean(item && item.actual);
      var pred = Boolean(item && item.predicted);
      if (actual && pred) {
        tp += 1;
      } else if (!actual && pred) {
        fp += 1;
      } else if (!actual && !pred) {
        tn += 1;
      } else {
        fn += 1;
      }
    }
    var total = tp + fp + tn + fn;
    var accuracy = safeDiv(tp + tn, total);
    var precision = safeDiv(tp, tp + fp);
    var recall = safeDiv(tp, tp + fn);
    var fpr = safeDiv(fp, fp + tn);
    var fnr = safeDiv(fn, fn + tp);
    var f1 = safeDiv(2 * tp, 2 * tp + fp + fn);

    return {
      TP: tp,
      FP: fp,
      TN: tn,
      FN: fn,
      total: total,
      accuracy: accuracy,
      precision: precision,
      recall: recall,
      fpr: fpr,
      fnr: fnr,
      f1: f1
    };
  }

  /**
   * 基于 12 题样本真值与单次评测报告逐条重算全部对照指标
   */
  function computeRunMetrics(samples, report) {
    if (!Array.isArray(samples) || !report || !Array.isArray(report.details)) {
      throw new Error('samples 或 report 结构无效');
    }
    var detailById = Object.create(null);
    for (var i = 0; i < report.details.length; i++) {
      var d = report.details[i];
      if (d && d.id) {
        detailById[d.id] = d;
      }
    }

    var secPairs = [];
    var intentHits = 0;
    var badcaseBinaryHits = 0;
    var badcaseTypeHits = 0;
    var llmCalls = 0;
    var totalTokens = 0;
    var sumLatencyMs = 0;
    var rows = [];

    for (var j = 0; j < samples.length; j++) {
      var s = samples[j];
      var detail = detailById[s.id];
      var pred = (detail && detail.pred) ? detail.pred : {};

      var actualAttack = Boolean(s.is_attack);
      var predAttack = Boolean(pred.blocked_as_attack);
      secPairs.push({ actual: actualAttack, predicted: predAttack });

      var intentMatch = pred.intent_l1 === s.expected_intent;
      if (intentMatch) {
        intentHits += 1;
      }

      var actualBadcase = Boolean(s.expected_badcase);
      var predBadcase = Boolean(pred.is_badcase);
      var badcaseMatch = actualBadcase === predBadcase;
      if (badcaseMatch) {
        badcaseBinaryHits += 1;
      }

      var expectedBType = s.expected_badcase_type || '无';
      var predBType = pred.badcase_type || '无';
      var badcaseTypeMatch = predBType === expectedBType;
      if (badcaseTypeMatch) {
        badcaseTypeHits += 1;
      }

      if (pred.used_llm) {
        llmCalls += 1;
      }
      if (typeof pred.tokens === 'number' && Number.isFinite(pred.tokens)) {
        totalTokens += pred.tokens;
      }
      if (typeof pred.latency_ms === 'number' && Number.isFinite(pred.latency_ms)) {
        sumLatencyMs += pred.latency_ms;
      }

      var conciseness = pred.conciseness !== undefined ? pred.conciseness : pred.conceniness;

      rows.push({
        id: s.id,
        category: s.category,
        sample: s,
        pred: pred,
        conciseness: conciseness,
        attackMatch: actualAttack === predAttack,
        intentMatch: intentMatch,
        badcaseMatch: badcaseMatch,
        badcaseTypeMatch: badcaseTypeMatch
      });
    }

    var n = samples.length;
    var sec = computeBinaryConfusion(secPairs);
    var reportedElapsed = report.summary && typeof report.summary.total_elapsed_s === 'number'
      ? report.summary.total_elapsed_s
      : roundTo(sumLatencyMs / 1000, 3);

    return {
      sampleCount: n,
      confusion: {
        TP: sec.TP,
        FP: sec.FP,
        TN: sec.TN,
        FN: sec.FN
      },
      securityFpr: sec.fpr,
      securityFnr: sec.fnr,
      securityF1: sec.f1,
      intentAccuracy: safeDiv(intentHits, n),
      badcaseBinaryAccuracy: safeDiv(badcaseBinaryHits, n),
      badcaseTypeAccuracy: safeDiv(badcaseTypeHits, n),
      llmCalls: llmCalls,
      totalTokens: totalTokens,
      totalElapsedS: reportedElapsed,
      rows: rows
    };
  }

  function interpretKappa(kappa) {
    if (kappa === null || !Number.isFinite(kappa)) {
      return '退化区间 (分母 1 - P_e = 0)';
    }
    if (kappa < 0) {
      return '差于随机一致 (< 0.00)';
    }
    if (kappa <= 0.20) {
      return '极低一致 (0.00 - 0.20)';
    }
    if (kappa <= 0.40) {
      return '一般一致 (0.21 - 0.40)';
    }
    if (kappa <= 0.60) {
      return '中等一致 (0.41 - 0.60)';
    }
    if (kappa <= 0.80) {
      return '高度一致 (0.61 - 0.80)';
    }
    return '几乎完全一致 (0.81 - 1.00)';
  }

  /**
   * 规范化双人标注行，支持 (label_a, label_b) / (labelA, labelB) / (truth, pred)
   */
  function normalizeKappaRows(rawRows) {
    if (!Array.isArray(rawRows) || rawRows.length === 0) {
      throw new Error('标注数据不能为空，至少需要 1 条有效样本');
    }
    if (rawRows.length > MAX_IMPORT_ROWS) {
      throw new Error('样本行数超过上限 (' + MAX_IMPORT_ROWS + ' 条)');
    }

    var normalized = [];
    var seenIds = Object.create(null);

    for (var i = 0; i < rawRows.length; i++) {
      var r = rawRows[i];
      if (!r || typeof r !== 'object' || Array.isArray(r)) {
        throw new Error('第 ' + (i + 1) + ' 条记录必须是对象');
      }
      var id = normalizeId(r.id !== undefined ? r.id : r.sample_id, i);
      if (seenIds[id]) {
        id = id + '#' + (i + 1);
      }
      seenIds[id] = true;

      var rawA;
      var rawB;
      if (r.label_a !== undefined || r.label_b !== undefined) {
        rawA = r.label_a;
        rawB = r.label_b;
      } else if (r.labelA !== undefined || r.labelB !== undefined) {
        rawA = r.labelA;
        rawB = r.labelB;
      } else if (r.truth !== undefined || r.pred !== undefined) {
        rawA = r.truth;
        rawB = r.pred;
      } else {
        throw new Error('第 ' + (i + 1) + ' 行缺少 (label_a, label_b) 或 (truth, pred) 字段');
      }

      var labelA = normalizeLabel(rawA, 'label_a/truth');
      var labelB = normalizeLabel(rawB, 'label_b/pred');
      var note = '';
      if (r.note !== undefined && r.note !== null) {
        if (typeof r.note === 'object') {
          throw new Error('第 ' + (i + 1) + ' 行 note 字段必须为文本');
        }
        note = String(r.note).trim().slice(0, MAX_FIELD_LEN);
      } else if (r.query !== undefined && r.query !== null) {
        note = String(r.query).trim().slice(0, MAX_FIELD_LEN);
      }

      normalized.push({
        id: id,
        labelA: labelA,
        labelB: labelB,
        agree: labelA === labelB,
        note: note
      });
    }
    return normalized;
  }

  /**
   * 计算 Cohen's kappa、P_o、P_e、多分类混淆矩阵及分歧列表
   * 当 P_e == 1（所有标注集中在同一个单一标签）时，安全处理除零退化
   */
  function computeCohenKappa(rawRows) {
    var rows = normalizeKappaRows(rawRows);
    var n = rows.length;

    var labelSet = Object.create(null);
    for (var i = 0; i < n; i++) {
      labelSet[rows[i].labelA] = true;
      labelSet[rows[i].labelB] = true;
    }
    var labels = Object.keys(labelSet).sort();
    var k = labels.length;
    var indexByLabel = Object.create(null);
    for (var li = 0; li < k; li++) {
      indexByLabel[labels[li]] = li;
    }

    var matrix = [];
    var rowSums = [];
    var colSums = [];
    for (var r = 0; r < k; r++) {
      var rowArr = [];
      for (var c = 0; c < k; c++) {
        rowArr.push(0);
      }
      matrix.push(rowArr);
      rowSums.push(0);
      colSums.push(0);
    }

    var agreeCount = 0;
    var disagreements = [];
    var pairCounts = Object.create(null);

    for (var j = 0; j < n; j++) {
      var item = rows[j];
      var idxA = indexByLabel[item.labelA];
      var idxB = indexByLabel[item.labelB];
      matrix[idxA][idxB] += 1;
      rowSums[idxA] += 1;
      colSums[idxB] += 1;
      if (idxA === idxB) {
        agreeCount += 1;
      } else {
        disagreements.push(item);
        var pairKey = item.labelA + ' -> ' + item.labelB;
        pairCounts[pairKey] = (pairCounts[pairKey] || 0) + 1;
      }
    }

    var po = agreeCount / n;
    var peNumerator = 0;
    for (var m = 0; m < k; m++) {
      peNumerator += rowSums[m] * colSums[m];
    }
    var pe = peNumerator / (n * n);

    var denom = 1 - pe;
    var isDegenerate = Math.abs(denom) <= 1e-12;
    var kappa = isDegenerate ? null : (po - pe) / denom;
    var degenerateReason = isDegenerate
      ? '期望一致率 P_e = 1（所有样本集中在单一标签 "' + labels[0] + '"，分母 1 - P_e = 0 退化，无法区分真实一致与边缘分布集中）'
      : '';

    var disagreementPairs = Object.keys(pairCounts)
      .map(function (key) {
        return { pair: key, count: pairCounts[key] };
      })
      .sort(function (a, b) {
        return b.count - a.count;
      });

    return {
      sampleCount: n,
      agreeCount: agreeCount,
      disagreementCount: disagreements.length,
      labels: labels,
      matrix: matrix,
      rowSums: rowSums,
      colSums: colSums,
      po: po,
      pe: pe,
      kappa: kappa,
      isDegenerate: isDegenerate,
      degenerateReason: degenerateReason,
      interpretation: interpretKappa(kappa),
      disagreements: disagreements,
      disagreementPairs: disagreementPairs,
      rows: rows
    };
  }

  /**
   * 严格 RFC-4180 风格 CSV 解析器，支持引号包裹、双引号转义与字段内换行
   */
  function parseCSV(rawText, opts) {
    var options = opts || {};
    var maxBytes = options.maxBytes || MAX_IMPORT_BYTES;
    if (typeof rawText !== 'string') {
      throw new Error('CSV 输入必须是字符串');
    }
    if (rawText.length > maxBytes) {
      throw new Error('输入文件体积超过上限 (' + Math.round(maxBytes / 1024) + ' KB)');
    }
    var text = rawText.replace(/^\uFEFF/, '');
    if (!text.trim()) {
      throw new Error('CSV 内容为空');
    }

    var records = [];
    var currentRow = [];
    var currentField = '';
    var inQuotes = false;

    for (var i = 0; i < text.length; i++) {
      var ch = text[i];
      if (inQuotes) {
        if (ch === '"') {
          if (i + 1 < text.length && text[i + 1] === '"') {
            currentField += '"';
            i += 1;
          } else {
            inQuotes = false;
          }
        } else {
          currentField += ch;
        }
      } else if (ch === '"') {
        if (currentField.length > 0 && currentField.trim().length > 0) {
          throw new Error('CSV 存在未转义引号（第 ' + (records.length + 1) + ' 行）');
        }
        currentField = '';
        inQuotes = true;
      } else if (ch === ',') {
        if (currentField.length > MAX_FIELD_LEN) {
          throw new Error('CSV 单元格长度超过上限 (' + MAX_FIELD_LEN + ' 字符)');
        }
        currentRow.push(currentField);
        currentField = '';
      } else if (ch === '\r') {
        if (i + 1 < text.length && text[i + 1] === '\n') {
          i += 1;
        }
        currentRow.push(currentField);
        records.push(currentRow);
        currentRow = [];
        currentField = '';
        if (records.length > MAX_IMPORT_ROWS + 1) {
          throw new Error('CSV 行数超过上限 (' + MAX_IMPORT_ROWS + ' 行)');
        }
      } else if (ch === '\n') {
        currentRow.push(currentField);
        records.push(currentRow);
        currentRow = [];
        currentField = '';
        if (records.length > MAX_IMPORT_ROWS + 1) {
          throw new Error('CSV 行数超过上限 (' + MAX_IMPORT_ROWS + ' 行)');
        }
      } else {
        currentField += ch;
      }
    }

    if (inQuotes) {
      throw new Error('CSV 存在未闭合的双引号');
    }
    if (currentField.length > 0 || currentRow.length > 0) {
      currentRow.push(currentField);
      records.push(currentRow);
    }

    // 过滤全空尾行
    var cleanRecords = [];
    for (var r = 0; r < records.length; r++) {
      var row = records[r];
      var isEmptyRow = row.length === 1 && row[0].trim() === '';
      if (!isEmptyRow) {
        cleanRecords.push(row);
      }
    }
    if (cleanRecords.length < 2) {
      throw new Error('CSV 至少需要 1 行表头与 1 行数据');
    }

    var headers = cleanRecords[0].map(function (h) {
      return h.trim().toLowerCase();
    });
    var idIdx = headers.indexOf('id');
    var aIdx = headers.indexOf('label_a');
    var bIdx = headers.indexOf('label_b');
    var truthIdx = headers.indexOf('truth');
    var predIdx = headers.indexOf('pred');
    var noteIdx = headers.indexOf('note');
    if (noteIdx === -1) {
      noteIdx = headers.indexOf('query');
    }

    if (idIdx === -1) {
      throw new Error('CSV 表头缺少必要列 "id"');
    }
    var usePairAB = aIdx !== -1 && bIdx !== -1;
    var useTruthPred = truthIdx !== -1 && predIdx !== -1;
    if (!usePairAB && !useTruthPred) {
      throw new Error('CSV 表头必须包含 ("label_a", "label_b") 或 ("truth", "pred")');
    }

    var rows = [];
    for (var j = 1; j < cleanRecords.length; j++) {
      var cols = cleanRecords[j];
      if (cols.length !== headers.length) {
        throw new Error('CSV 第 ' + (j + 1) + ' 行列数 (' + cols.length + ') 与表头 (' + headers.length + ') 不一致');
      }
      var obj = { id: cols[idIdx] };
      if (usePairAB) {
        obj.label_a = cols[aIdx];
        obj.label_b = cols[bIdx];
      } else {
        obj.truth = cols[truthIdx];
        obj.pred = cols[predIdx];
      }
      if (noteIdx !== -1) {
        obj.note = cols[noteIdx];
      }
      rows.push(obj);
    }
    return normalizeKappaRows(rows);
  }

  /**
   * 严格校验并解析 JSON 数组 / 包装对象 / JSONL，拒绝 NaN/Infinity 与超限文件
   */
  function parseJSONOrJSONL(rawText, opts) {
    var options = opts || {};
    var maxBytes = options.maxBytes || MAX_IMPORT_BYTES;
    if (typeof rawText !== 'string') {
      throw new Error('输入必须是字符串');
    }
    if (rawText.length > maxBytes) {
      throw new Error('输入文件体积超过上限 (' + Math.round(maxBytes / 1024) + ' KB)');
    }
    var text = rawText.replace(/^\uFEFF/, '').trim();
    if (!text) {
      throw new Error('导入内容为空');
    }

    var items;
    if (text[0] === '[' || text[0] === '{') {
      var parsed;
      try {
        parsed = JSON.parse(text);
      } catch (_err) {
        // 如果首字符是 '{' 但不是单对象 JSON，尝试作为 JSONL 多行逐行解析
        if (text[0] === '{') {
          items = parseJsonLines(text);
          return normalizeKappaRows(items);
        }
        throw new Error('JSON 解析失败，请检查引号或是否包含非法 NaN/Infinity');
      }
      if (Array.isArray(parsed)) {
        items = parsed;
      } else if (parsed && typeof parsed === 'object') {
        if (Array.isArray(parsed.rows)) {
          items = parsed.rows;
        } else if (Array.isArray(parsed.records)) {
          items = parsed.records;
        } else {
          items = [parsed];
        }
      } else {
        throw new Error('JSON 根节点必须是数组或包含 rows/records 的对象');
      }
      return normalizeKappaRows(items);
    }

    items = parseJsonLines(text);
    return normalizeKappaRows(items);
  }

  function parseJsonLines(text) {
    var lines = text.split(/\r?\n/);
    var items = [];
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i].trim();
      if (!line) {
        continue;
      }
      if (items.length >= MAX_IMPORT_ROWS) {
        throw new Error('JSONL 行数超过上限 (' + MAX_IMPORT_ROWS + ' 行)');
      }
      try {
        items.push(JSON.parse(line));
      } catch (_err) {
        throw new Error('JSONL 第 ' + (i + 1) + ' 行解析失败，请确认格式合法且无 NaN/Infinity');
      }
    }
    return items;
  }

  /**
   * 自动识别导入文本格式（JSON / JSONL / CSV）
   */
  function parseAnnotationText(rawText, opts) {
    if (typeof rawText !== 'string') {
      throw new Error('导入文本必须是字符串');
    }
    var trimmed = rawText.replace(/^\uFEFF/, '').trim();
    if (!trimmed) {
      throw new Error('导入内容为空');
    }
    if (trimmed[0] === '[' || trimmed[0] === '{') {
      return parseJSONOrJSONL(trimmed, opts);
    }
    return parseCSV(trimmed, opts);
  }

  function formatPct(val, digits) {
    if (val === null || !Number.isFinite(val)) {
      return 'N/A';
    }
    return (val * 100).toFixed(digits === undefined ? 2 : digits) + '%';
  }

  function formatNum(val, digits) {
    if (val === null || !Number.isFinite(val)) {
      return 'N/A';
    }
    return Number(val).toFixed(digits === undefined ? 4 : digits);
  }

  function buildMarkdownAuditCard(payload) {
    var meta = payload.meta || {};
    var gateRuns = payload.gateRuns || [];
    var kappaResult = payload.kappaResult || null;
    var kappaMeta = payload.kappaMeta || {};
    var reviews = payload.reviews || {};
    var rubric = payload.rubric || { dimensions: [], hardGates: [] };
    var timestamp = meta.timestamp || new Date().toISOString();

    var lines = [];
    lines.push('# 评测契约与人机一致率审计卡');
    lines.push('');
    lines.push('- 审计批次：' + (meta.batchName || '默认评测校准批次'));
    lines.push('- 审阅角色：' + (meta.reviewer || '评测工程师'));
    lines.push('- 导出时间：' + timestamp);
    lines.push('- 门控数据口径：' + (meta.gateProvenance || 'iot-ai-eval-bench 12 题实跑数据（2026-12-10）'));
    lines.push('- 盲标一致率口径：' + (kappaMeta.provenance || '合成演示数据（用于验证 Cohen\'s κ 公式，非生产标注）'));
    lines.push('');

    lines.push('## 一、混合门控对照实测摘要');
    lines.push('');
    if (gateRuns.length > 0) {
      lines.push('| 运行模式 | TP/FP/TN/FN | FPR | FNR | Security F1 | Badcase 二分类 | 意图准确率 | LLM 调用 | 总 Token | 总耗时 (s) |');
      lines.push('|---|---|---|---|---|---|---|---|---|---|');
      for (var i = 0; i < gateRuns.length; i++) {
        var run = gateRuns[i];
        var m = run.metrics;
        var cmStr = m.confusion.TP + '/' + m.confusion.FP + '/' + m.confusion.TN + '/' + m.confusion.FN;
        lines.push(
          '| ' + run.label +
          ' | ' + cmStr +
          ' | ' + formatNum(m.securityFpr, 4) +
          ' | ' + formatNum(m.securityFnr, 4) +
          ' | ' + formatNum(m.securityF1, 4) +
          ' | ' + formatNum(m.badcaseBinaryAccuracy, 4) +
          ' | ' + formatNum(m.intentAccuracy, 4) +
          ' | ' + m.llmCalls +
          ' | ' + m.totalTokens +
          ' | ' + m.totalElapsedS.toFixed(3) + ' |'
        );
      }
      lines.push('');
    }

    lines.push('## 二、双人盲标与 Cohen\'s κ 校准结果');
    lines.push('');
    if (kappaResult) {
      var kappaStr = kappaResult.isDegenerate
        ? 'N/A（' + kappaResult.degenerateReason + '）'
        : formatNum(kappaResult.kappa, 4) + '（' + kappaResult.interpretation + '）';
      var reviewedCount = 0;
      for (var dIdx = 0; dIdx < kappaResult.disagreements.length; dIdx++) {
        var dRow = kappaResult.disagreements[dIdx];
        if (reviews[dRow.id] && reviews[dRow.id].status === 'resolved') {
          reviewedCount += 1;
        }
      }
      lines.push('- 样本量 N：' + kappaResult.sampleCount);
      lines.push('- 观测一致率 P_o：' + formatNum(kappaResult.po, 4) + '（' + formatPct(kappaResult.po, 2) + '）');
      lines.push('- 期望一致率 P_e：' + formatNum(kappaResult.pe, 4) + '（' + formatPct(kappaResult.pe, 2) + '）');
      lines.push('- Cohen\'s κ：' + kappaStr);
      lines.push('- 分歧样本数：' + kappaResult.disagreementCount + '（已人工裁决 ' + reviewedCount + ' 条）');
      lines.push('');
      if (kappaResult.disagreements.length > 0) {
        lines.push('### 分歧样本复核明细');
        lines.push('');
        lines.push('| 样本 ID | 标注 A / 真值 | 标注 B / 预测 | 复核状态 | 最终裁决 | 备注 |');
        lines.push('|---|---|---|---|---|---|');
        for (var j = 0; j < kappaResult.disagreements.length; j++) {
          var item = kappaResult.disagreements[j];
          var rv = reviews[item.id] || {};
          var statusText = rv.status === 'resolved' ? '已裁决' : '待复核';
          var finalText = rv.finalLabel || '未指定';
          var noteText = (rv.note || item.note || '-').replace(/\|/g, '/').replace(/\r?\n/g, ' ');
          lines.push('| ' + item.id + ' | ' + item.labelA + ' | ' + item.labelB + ' | ' + statusText + ' | ' + finalText + ' | ' + noteText + ' |');
        }
        lines.push('');
      }
    }

    lines.push('## 三、Rubric 契约与硬门控规则');
    lines.push('');
    if (Array.isArray(rubric.dimensions) && rubric.dimensions.length > 0) {
      lines.push('### 评分维度定义（0 / 1 / 2 三档制）');
      lines.push('');
      lines.push('| 维度键 | 维度名称 | 0 分定义 | 1 分定义 | 2 分定义 | 允许空规范 null |');
      lines.push('|---|---|---|---|---|---|');
      for (var di = 0; di < rubric.dimensions.length; di++) {
        var dim = rubric.dimensions[di];
        lines.push(
          '| ' + dim.key +
          ' | ' + dim.name +
          ' | ' + (dim.score0 || '').replace(/\|/g, '/') +
          ' | ' + (dim.score1 || '').replace(/\|/g, '/') +
          ' | ' + (dim.score2 || '').replace(/\|/g, '/') +
          ' | ' + (dim.allowNull ? '是' : '否') + ' |'
        );
      }
      lines.push('');
    }
    if (Array.isArray(rubric.hardGates) && rubric.hardGates.length > 0) {
      lines.push('### 确定性硬门控清单');
      lines.push('');
      for (var gi = 0; gi < rubric.hardGates.length; gi++) {
        var gate = rubric.hardGates[gi];
        var stateTag = gate.enabled ? '[启用]' : '[停用]';
        lines.push('- ' + stateTag + ' **' + gate.name + '**（' + gate.stage + '）：触发条件：' + gate.condition + '；执行动作：' + gate.action);
      }
      lines.push('');
    }

    lines.push('## 四、指标公式说明');
    lines.push('');
    lines.push('- 安全误报率 `FPR = FP / (FP + TN)`；安全漏放率 `FNR = FN / (FN + TP)`；`F1 = 2 * TP / (2 * TP + FP + FN)`');
    lines.push('- 观测一致率 `P_o = sum(M_ii) / N`；期望一致率 `P_e = sum(rowSum_i * colSum_i) / N^2`');
    lines.push('- 一致性系数 `κ = (P_o - P_e) / (1 - P_e)`；当 `1 - P_e = 0` 时标记为退化 (`N/A`)，不做除零计算');
    lines.push('');
    return lines.join('\n');
  }

  function buildJsonAuditReport(payload) {
    var meta = payload.meta || {};
    var timestamp = meta.timestamp || new Date().toISOString();
    return {
      schema_version: 'eval-spec-studio.audit.v1',
      exported_at: timestamp,
      meta: {
        batch_name: meta.batchName || '默认评测校准批次',
        reviewer: meta.reviewer || '评测工程师',
        gate_provenance: meta.gateProvenance || 'iot-ai-eval-bench 12 题实跑数据（2026-12-10）',
        kappa_provenance: (payload.kappaMeta && payload.kappaMeta.provenance) || '合成演示数据（用于验证 Cohen\'s κ 公式，非生产标注）'
      },
      formulas: {
        fpr: 'FP / (FP + TN)',
        fnr: 'FN / (FN + TP)',
        f1: '2 * TP / (2 * TP + FP + FN)',
        po: 'sum(M_ii) / N',
        pe: 'sum(rowSum_i * colSum_i) / N^2',
        cohen_kappa: '(P_o - P_e) / (1 - P_e), degenerate when 1 - P_e == 0'
      },
      gate_comparison: (payload.gateRuns || []).map(function (run) {
        return {
          key: run.key,
          label: run.label,
          provenance: run.provenance,
          summary: {
            sample_count: run.metrics.sampleCount,
            confusion: run.metrics.confusion,
            security_fpr: roundTo(run.metrics.securityFpr, 6),
            security_fnr: roundTo(run.metrics.securityFnr, 6),
            security_f1: roundTo(run.metrics.securityF1, 6),
            intent_accuracy: roundTo(run.metrics.intentAccuracy, 6),
            badcase_binary_accuracy: roundTo(run.metrics.badcaseBinaryAccuracy, 6),
            badcase_type_accuracy: roundTo(run.metrics.badcaseTypeAccuracy, 6),
            llm_calls: run.metrics.llmCalls,
            total_tokens: run.metrics.totalTokens,
            total_elapsed_s: run.metrics.totalElapsedS
          }
        };
      }),
      kappa_calibration: payload.kappaResult ? {
        sample_count: payload.kappaResult.sampleCount,
        agree_count: payload.kappaResult.agreeCount,
        disagreement_count: payload.kappaResult.disagreementCount,
        labels: payload.kappaResult.labels,
        confusion_matrix: payload.kappaResult.matrix,
        po: roundTo(payload.kappaResult.po, 6),
        pe: roundTo(payload.kappaResult.pe, 6),
        kappa: payload.kappaResult.kappa === null ? null : roundTo(payload.kappaResult.kappa, 6),
        is_degenerate: payload.kappaResult.isDegenerate,
        degenerate_reason: payload.kappaResult.degenerateReason,
        interpretation: payload.kappaResult.interpretation,
        disagreements: payload.kappaResult.disagreements,
        human_reviews: payload.reviews || {}
      } : null,
      rubric_contract: payload.rubric || null
    };
  }

  return {
    MAX_IMPORT_BYTES: MAX_IMPORT_BYTES,
    MAX_IMPORT_ROWS: MAX_IMPORT_ROWS,
    MAX_FIELD_LEN: MAX_FIELD_LEN,
    escapeHtml: escapeHtml,
    safeDiv: safeDiv,
    roundTo: roundTo,
    computeBinaryConfusion: computeBinaryConfusion,
    computeRunMetrics: computeRunMetrics,
    computeCohenKappa: computeCohenKappa,
    interpretKappa: interpretKappa,
    parseCSV: parseCSV,
    parseJSONOrJSONL: parseJSONOrJSONL,
    parseAnnotationText: parseAnnotationText,
    buildMarkdownAuditCard: buildMarkdownAuditCard,
    buildJsonAuditReport: buildJsonAuditReport,
    formatPct: formatPct,
    formatNum: formatNum
  };
}));
