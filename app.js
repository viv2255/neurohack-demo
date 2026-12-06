/* sparse-st-decoder demo
 * Data comes from data/trials.js (window.NH_TRIALS, window.NH_NOTEBOOK_TRIAL)
 * and data/training.js (window.NH_TRAINING).
 */
(function () {
  'use strict';

  const CH = 192;
  const BINS = 201;
  const LEVELS = ['#F4F4F2', '#F6C4A0', '#EE8E57', '#D9480F', '#9A2F07', '#5A1B04', '#2A0D02'];
  const TRACE_COLORS = ['#111213', '#D9480F', '#2B8A3E', '#9C6644', '#868E96'];
  const SVG_NS = 'http://www.w3.org/2000/svg';

  const STAGES = [
    ['Input', '192 × 100', '0', 'Threshold-crossing counts from 192 electrodes. The raw trial has 201 bins of 10 ms; bins 0–199 are summed in pairs to give 100 bins of 20 ms (2 s). Each channel is z-scored per session (ε = 0.01).', 'Normalization statistics come from training trials only, to avoid leakage.'],
    ['Sparse channel mask', '192 × 100', '192', 'One learnable gate per channel, g = σ(w), initialized at w = 3 (g ≈ 0.953). Every value on channel c is multiplied by g_c.', 'The loss adds λ · mean(g) with λ = 0.1. Channels that do not lower cross-entropy are pushed toward zero.'],
    ['Temporal convolutions', '128 × 100', '86,592', 'Conv1D 192→64 (kernel 5), then 64→128 (kernel 3). Each is followed by BatchNorm and GELU. Padding keeps 100 bins.', 'Shared weights detect a firing pattern at any time offset. Receptive field after two layers: 7 bins (140 ms).'],
    ['Max pool + dropout', '128 × 50', '0', 'MaxPool1D, kernel 2, stride 2. Dropout p = 0.1 during training.', 'Halves sequence length, so self-attention runs 2,500 comparisons instead of 10,000. Adds tolerance to 20 ms timing jitter.'],
    ['Positional encoding', '50 × 128', '0', 'Transpose to 50 tokens of 128 features, one token per 40 ms. Add a fixed sinusoidal encoding.', 'Self-attention is order-invariant without it.'],
    ['Transformer encoder ×2', '50 × 128', '264,960', '4 heads, d_k = 32, FFN 128→256→128, LayerNorm, residual connections, dropout 0.1.', 'Every 40 ms token attends to all 50 tokens, covering the full 2 s window.'],
    ['Attention pooling', '128', '129', 'Score each token with a learned linear layer, softmax over the 50 tokens, take the weighted sum.', 'Down-weights pre- and post-movement tokens instead of averaging them in.'],
    ['Classifier', '26', '9,946', 'Linear 128→64, GELU, dropout 0.3, Linear 64→26. Softmax at inference; argmax is the predicted letter.', 'Total trainable parameters: 361,819.']
  ];

  const $ = (id) => document.getElementById(id);
  const decode = (s) => { const a = new Uint8Array(s.length); for (let i = 0; i < s.length; i++) a[i] = s.charCodeAt(i) - 48; return a; };
  const svgEl = (name, attrs) => { const el = document.createElementNS(SVG_NS, name); for (const k in attrs) el.setAttribute(k, attrs[k]); return el; };

  // ---------- data ----------
  const trials = (window.NH_TRIALS || []).map((t) => Object.assign({}, t, { data: decode(t.grid) }));
  const nbTrial = window.NH_NOTEBOOK_TRIAL ? Object.assign({}, window.NH_NOTEBOOK_TRIAL, { data: decode(window.NH_NOTEBOOK_TRIAL.grid) }) : null;
  const runs = window.NH_RUNS;

  const state = { trial: 0, phase: 'idle', stage: 0, channels: [0, 1, 2, 3, 4], metric: 'acc', run: 'paper', timers: [] };
  const at = (t, ch, bin) => t.data[ch * BINS + bin];

  // ---------- heatmaps ----------
  function drawHeatmap(canvas, t) {
    const ctx = canvas.getContext('2d');
    const img = ctx.createImageData(BINS, CH);
    const rgb = LEVELS.map((h) => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]);
    for (let ch = 0; ch < CH; ch++) {
      for (let b = 0; b < BINS; b++) {
        const v = Math.min(at(t, ch, b), LEVELS.length - 1);
        const i = (ch * BINS + b) * 4;
        img.data[i] = rgb[v][0]; img.data[i + 1] = rgb[v][1]; img.data[i + 2] = rgb[v][2]; img.data[i + 3] = 255;
      }
    }
    ctx.putImageData(img, 0, 0);
  }

  function buildLegend() {
    const el = $('legend');
    el.innerHTML = '';
    const lo = document.createElement('span'); lo.className = 'lbl'; lo.textContent = 'crossings 0';
    el.appendChild(lo);
    LEVELS.forEach((c) => { const s = document.createElement('span'); s.className = 'cell'; s.style.background = c; el.appendChild(s); });
    const hi = document.createElement('span'); hi.className = 'lbl'; hi.textContent = '6';
    el.appendChild(hi);
  }

  function cellFromEvent(e, canvas) {
    const r = canvas.getBoundingClientRect();
    const b = Math.floor(((e.clientX - r.left) / r.width) * BINS);
    const ch = Math.floor(((e.clientY - r.top) / r.height) * CH);
    if (b < 0 || b >= BINS || ch < 0 || ch >= CH) return null;
    return { b, ch };
  }

  // ---------- channel trace ----------
  function drawTrace() {
    const t = trials[state.trial];
    const svg = $('trace');
    svg.innerHTML = '';
    const vmax = Math.max(1, ...state.channels.map((ch) => { let m = 0; for (let b = 0; b < BINS; b++) m = Math.max(m, at(t, ch, b)); return m; }));
    const H = 180, pad = 10;
    const y = (v) => H - pad - (v / vmax) * (H - 2 * pad);
    for (let v = 0; v <= vmax; v++) {
      svg.appendChild(svgEl('line', { x1: 0, x2: 1000, y1: y(v), y2: y(v), stroke: v === 0 ? '#D9D9D6' : '#EDEDEA', 'stroke-width': 1, 'vector-effect': 'non-scaling-stroke' }));
    }
    state.channels.forEach((ch, k) => {
      const pts = [];
      for (let b = 0; b < BINS; b++) pts.push((b * 5).toFixed(1) + ',' + y(at(t, ch, b)).toFixed(1));
      svg.appendChild(svgEl('polyline', { points: pts.join(' '), fill: 'none', stroke: TRACE_COLORS[k % TRACE_COLORS.length], 'stroke-width': 1.5, 'vector-effect': 'non-scaling-stroke', 'stroke-linejoin': 'round' }));
    });
    $('traceLabel').textContent = state.channels.length === 1 ? 'ch ' + state.channels[0] : 'ch ' + state.channels[0] + '–' + state.channels[state.channels.length - 1];
    $('traceKeys').innerHTML = state.channels.map((ch, k) => '<span><i class="key" style="background:' + TRACE_COLORS[k % TRACE_COLORS.length] + '"></i>ch ' + ch + '</span>').join('') + '<span>y max = ' + vmax + ' crossings</span>';
  }

  // ---------- output + stats ----------
  function renderStats() {
    const t = trials[state.trial];
    let total = 0, peak = 0, active = 0;
    const perCh = new Array(CH).fill(0);
    for (let ch = 0; ch < CH; ch++) for (let b = 0; b < BINS; b++) { const v = at(t, ch, b); total += v; perCh[ch] += v; if (v > peak) peak = v; if (v > 0) active++; }
    const top = perCh.map((v, ch) => [v, ch]).sort((a, b) => b[0] - a[0]).slice(0, 3).map((p) => p[1]);
    $('sTotal').textContent = total.toLocaleString('en-US');
    $('sMean').textContent = (total / (CH * BINS)).toFixed(4);
    $('sPeak').textContent = String(peak);
    $('sActive').textContent = ((active / (CH * BINS)) * 100).toFixed(1) + '%';
    $('sTop').textContent = top.join(', ');
    $('oSource').textContent = 'Held-out test trial · ' + t.source + '. Probabilities are the recorded top-1 outputs of each training run for this trial.';
  }

  function renderOutput() {
    const t = trials[state.trial];
    const done = state.phase === 'done';
    $('oStatus').textContent = state.phase === 'running' ? 'running · stage ' + (state.stage + 1) + '/8' : state.phase;
    $('oPred').textContent = done ? t.pred : '–';
    $('oPred').style.color = done ? '' : '#5C5F66';
    $('oP').textContent = done ? t.p_paper.toFixed(1) + '%' : '–';
    $('oPnb').textContent = done ? t.p_nb.toFixed(1) + '%' : '–';
    $('oLabel').textContent = t.label;
    const res = $('oResult');
    res.textContent = done ? (t.pred === t.label ? 'match' : 'miss') : '–';
    res.className = done && t.pred === t.label ? 'ok' : '';
  }

  // ---------- trial selection ----------
  function buildTrialButtons() {
    const wrap = $('trialButtons');
    const count = {};
    trials.forEach((t) => { count[t.label] = (count[t.label] || 0) + 1; });
    const seen = {};
    trials.forEach((t, i) => {
      seen[t.label] = (seen[t.label] || 0) + 1;
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'seg';
      b.textContent = count[t.label] > 1 ? t.label + ' #' + seen[t.label] : t.label;
      b.setAttribute('aria-label', 'Trial with label ' + t.label + (count[t.label] > 1 ? ', number ' + seen[t.label] : ''));
      b.addEventListener('click', () => selectTrial(i));
      wrap.appendChild(b);
    });
  }

  function selectTrial(i) {
    clearTimers();
    state.trial = i; state.phase = 'idle';
    [...$('trialButtons').children].forEach((b, k) => b.setAttribute('aria-pressed', String(k === i)));
    $('scan').hidden = true; $('runBtn').disabled = false;
    drawHeatmap($('heatmap'), trials[i]);
    drawTrace(); renderStats(); renderOutput(); renderStages();
  }

  // ---------- run ----------
  function clearTimers() { state.timers.forEach(clearTimeout); state.timers = []; }
  function run() {
    clearTimers();
    state.phase = 'running'; state.stage = 0;
    $('runBtn').disabled = true;
    const scan = $('scan');
    scan.hidden = false; scan.classList.remove('run'); void scan.offsetWidth; scan.classList.add('run');
    renderOutput(); renderStages();
    for (let s = 1; s < STAGES.length; s++) {
      state.timers.push(setTimeout(() => { state.stage = s; renderOutput(); renderStages(); }, s * 300));
    }
    state.timers.push(setTimeout(() => {
      state.phase = 'done'; $('runBtn').disabled = false; scan.hidden = true;
      renderOutput(); renderStages();
    }, 2500));
  }

  // ---------- stages ----------
  function buildStages() {
    const list = $('stageList');
    STAGES.forEach((s, i) => {
      const b = document.createElement('button');
      b.type = 'button'; b.className = 'stage';
      b.innerHTML = '<span class="n">' + String(i + 1).padStart(2, '0') + '</span><span>' + s[0] + '</span><span class="shape">' + s[1] + '</span>';
      b.addEventListener('click', () => { if (state.phase !== 'running') { state.stage = i; renderStages(); } });
      list.appendChild(b);
    });
    $('prevStage').addEventListener('click', () => { if (state.phase !== 'running') { state.stage = (state.stage + 7) % 8; renderStages(); } });
    $('nextStage').addEventListener('click', () => { if (state.phase !== 'running') { state.stage = (state.stage + 1) % 8; renderStages(); } });
  }
  function renderStages() {
    [...$('stageList').children].forEach((b, i) => {
      b.setAttribute('aria-pressed', String(i === state.stage));
      b.classList.toggle('passed', state.phase === 'running' && i < state.stage);
    });
    const s = STAGES[state.stage];
    $('dStep').textContent = 'stage ' + (state.stage + 1) + ' / 8';
    $('dName').textContent = s[0]; $('dShape').textContent = s[1]; $('dParams').textContent = s[2];
    $('dWhat').textContent = s[3]; $('dWhy').textContent = s[4];
  }

  // ---------- training chart ----------
  const CH_L = 56, CH_R = 990, CH_T = 14, CH_B = 286;
  function drawChart() {
    const svg = $('chart');
    svg.innerHTML = '';
    const acc = state.metric === 'acc';
    const training = runs[state.run];
    const tr = acc ? training.train_acc : training.train_loss;
    const va = acc ? training.val_acc : training.val_loss;
    const ck = training.checkpoint - 1;
    const ymax = acc ? 100 : Math.ceil(Math.max(...tr, ...va) * 2) / 2;
    const n = tr.length;
    const x = (i) => CH_L + (i / (n - 1)) * (CH_R - CH_L);
    const y = (v) => CH_B - (v / ymax) * (CH_B - CH_T);
    const ticks = acc ? [0, 25, 50, 75, 100] : [0, ymax / 4, ymax / 2, (3 * ymax) / 4, ymax];
    ticks.forEach((v) => {
      svg.appendChild(svgEl('line', { x1: CH_L, x2: CH_R, y1: y(v), y2: y(v), stroke: v === 0 ? '#D9D9D6' : '#EDEDEA' }));
      const tx = svgEl('text', { x: CH_L - 8, y: y(v) + 4, 'text-anchor': 'end', fill: '#5C5F66', 'font-size': 12, 'font-family': 'JetBrains Mono, monospace' });
      tx.textContent = acc ? v + '%' : v.toFixed(2);
      svg.appendChild(tx);
    });
    [1, 25, 50, 75, 100].forEach((e) => {
      const tx = svgEl('text', { x: x(e - 1), y: CH_B + 22, 'text-anchor': e === 100 ? 'end' : (e === 1 ? 'start' : 'middle'), fill: '#5C5F66', 'font-size': 12, 'font-family': 'JetBrains Mono, monospace' });
      tx.textContent = 'ep ' + e; svg.appendChild(tx);
    });
    svg.appendChild(svgEl('line', { x1: x(ck), x2: x(ck), y1: CH_T, y2: CH_B, stroke: '#5C5F66', 'stroke-dasharray': '3 3' }));
    const line = (arr, color) => svg.appendChild(svgEl('polyline', { points: arr.map((v, i) => x(i).toFixed(1) + ',' + y(v).toFixed(1)).join(' '), fill: 'none', stroke: color, 'stroke-width': 2, 'stroke-linejoin': 'round' }));
    line(tr, '#111213'); line(va, '#D9480F');
    const cursor = svgEl('line', { x1: 0, x2: 0, y1: CH_T, y2: CH_B, stroke: '#111213', 'stroke-width': 1, visibility: 'hidden' });
    svg.appendChild(cursor);
    const hit = svgEl('rect', { x: CH_L, y: CH_T, width: CH_R - CH_L, height: CH_B - CH_T, fill: 'transparent' });
    svg.appendChild(hit);
    const readout = $('epochReadout');
    hit.addEventListener('mousemove', (e) => {
      const r = svg.getBoundingClientRect();
      const sx = ((e.clientX - r.left) / r.width) * 1000;
      const i = Math.max(0, Math.min(n - 1, Math.round(((sx - CH_L) / (CH_R - CH_L)) * (n - 1))));
      cursor.setAttribute('x1', x(i)); cursor.setAttribute('x2', x(i)); cursor.setAttribute('visibility', 'visible');
      readout.textContent = 'epoch ' + (i + 1) + ' · train acc ' + training.train_acc[i].toFixed(2) + '% · val acc ' + training.val_acc[i].toFixed(2) + '% · train loss ' + training.train_loss[i].toFixed(4) + ' · val loss ' + training.val_loss[i].toFixed(4);
    });
    hit.addEventListener('mouseleave', () => { cursor.setAttribute('visibility', 'hidden'); readout.textContent = 'hover the chart for per-epoch values'; });
  }

  function renderRunTable() {
    const r = runs[state.run], ck = r.checkpoint - 1;
    const peak = Math.max(...r.val_acc), peakEp = r.val_acc.indexOf(peak) + 1;
    const first100 = r.train_acc.findIndex((v) => v >= 100) + 1;
    const rows = [
      ['Run', r.name],
      ['Checkpoint epoch', String(r.checkpoint)],
      ['Val acc at checkpoint', r.val_acc[ck].toFixed(2) + '%'],
      ['Val loss at checkpoint', r.val_loss[ck].toFixed(4)],
      ['Peak val acc', peak.toFixed(2) + '% (ep ' + peakEp + ')'],
      ['First 100% train acc', 'epoch ' + first100],
      ['Test accuracy', state.run === 'paper' ? '86.54%' : '86.01%'],
      ['Test loss', state.run === 'paper' ? '0.5896' : '0.6095']
    ];
    $('runTable').innerHTML = rows.map((p) => '<tr><th>' + p[0] + '</th><td>' + p[1] + '</td></tr>').join('');
    $('ckptKey').lastChild.textContent = 'checkpoint (epoch ' + r.checkpoint + ', lowest val loss)';
  }

  // ---------- init ----------
  function init() {
    if (!trials.length || !runs) { $('oStatus').textContent = 'data files missing'; return; }
    buildLegend(); buildTrialButtons(); buildStages();
    const hm = $('heatmap');
    hm.addEventListener('mousemove', (e) => {
      const c = cellFromEvent(e, hm); if (!c) return;
      $('hoverReadout').textContent = 'ch ' + c.ch + ' · bin ' + c.b + ' · ' + at(trials[state.trial], c.ch, c.b) + ' crossings';
    });
    hm.addEventListener('mouseleave', () => { $('hoverReadout').textContent = 'hover a cell · click a row to plot that channel'; });
    hm.addEventListener('click', (e) => { const c = cellFromEvent(e, hm); if (!c) return; state.channels = [c.ch]; drawTrace(); });
    $('traceReset').addEventListener('click', () => { state.channels = [0, 1, 2, 3, 4]; drawTrace(); });
    $('runBtn').addEventListener('click', run);
    document.querySelectorAll('[data-metric]').forEach((b) => b.addEventListener('click', () => {
      state.metric = b.dataset.metric;
      document.querySelectorAll('[data-metric]').forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
      drawChart();
    }));
    document.querySelectorAll('[data-run]').forEach((b) => b.addEventListener('click', () => {
      state.run = b.dataset.run;
      document.querySelectorAll('[data-run]').forEach((o) => o.setAttribute('aria-pressed', String(o === b)));
      drawChart(); renderRunTable();
    }));
    renderRunTable();
    if (nbTrial) drawHeatmap($('nbHeatmap'), nbTrial);
    drawChart();
    selectTrial(0);
  }
  init();
})();
