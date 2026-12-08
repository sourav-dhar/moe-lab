/* One Becomes Many — every chart reads window.MOELAB (docs/data.js, exported from the training logs).
   Narrative sentences live in findings.js (window.MOELAB_TEXT) and are filled with numbers computed here. */
(function () {
'use strict';
const D = window.MOELAB || { runs: {}, frames: {}, ana: {}, bench: {} };
const T = window.MOELAB_TEXT || {};
const RUNS = D.runs, FR = D.frames, ANA = D.ana;
const $ = s => document.querySelector(s);
const SVGNS = 'http://www.w3.org/2000/svg';
const css = v => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const reduce = window.matchMedia && matchMedia('(prefers-reduced-motion: reduce)').matches;

const SLOTS = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948'];
const COLOR = {
  'dense': '#57606a', 'dense-cont': '#57606a', 'dense-full': '#9aa3ab', 'dense-wide': '#008300', 'bal-dense': '#57606a',
  'up-copy': '#eb6834', 'up-copy-switch': '#c2410c', 'up-slice': '#1baf7a', 'up-slice-noscale': '#7fd8b5',
  'up-partition': '#eda100', 'up-drop': '#e87ba4', 'up-shared': '#6250d6', 'moe-scratch': '#e34948',
  'stageA': '#2a78d6', 'stageA-cont': '#2a78d6', 'grow-clone': '#e34948', 'grow-clone-prob': '#1baf7a',
  'grow-drop': '#e87ba4', 'grow-drop-prob': '#6250d6', 'grow-noise': '#eda100', 'grow-clone-nobal': '#8f1d1c',
  'grow-clone-prob-nobal': '#0e6b4a', 'grow-clone-k32': '#eb6834',
  'bal-none': '#e34948', 'bal-none-sigmoid': '#f19c9b', 'bal-aux': '#2a78d6', 'bal-aux-1e-3': '#7fb2ec', 'bal-aux-1e-1': '#16457f',
  'bal-aux-seq': '#eda100', 'bal-aux-g4': '#eb6834', 'bal-bias': '#f0a6c4', 'bal-bias-seq': '#e87ba4', 'bal-bias-fast': '#9c1f5a',
  'bal-bias-softmax': '#6250d6', 'bal-cf1': '#c2410c', 'bal-cf125': '#eb6834', 'bal-zloss': '#1baf7a', 'bal-bf16-router': '#008300',
  'bal-init-big': '#0e6b4a',
};
const LABEL = {
  'dense': 'dense', 'dense-cont': 'dense, continued', 'dense-full': 'dense, no restart', 'dense-wide': 'dense 8× wide',
  'up-copy': 'copy · top-1', 'up-copy-switch': 'copy · Switch gate', 'up-slice': 'slice · exact', 'up-slice-noscale': 'slice, no scale factor',
  'up-partition': 'random partition', 'up-drop': 'drop-upcycling', 'up-shared': 'shared + routed', 'moe-scratch': 'MoE from scratch',
  'bal-none': 'none (softmax)', 'bal-none-sigmoid': 'none (sigmoid)', 'bal-aux': 'aux α=0.01', 'bal-aux-1e-3': 'aux α=0.001',
  'bal-aux-1e-1': 'aux α=0.1', 'bal-aux-seq': 'aux, per sequence', 'bal-aux-g4': 'aux, per 4 seqs', 'bal-bias': 'bias γ=1e-3',
  'bal-bias-seq': 'bias + seq loss', 'bal-bias-fast': 'bias γ=1e-2', 'bal-bias-softmax': 'bias, softmax', 'bal-cf1': 'capacity 1.0',
  'bal-cf125': 'capacity 1.25', 'bal-zloss': 'z-loss', 'bal-bf16-router': 'bf16 router', 'bal-init-big': 'router init ×10',
};
const col = n => COLOR[n] || '#8b86a0';
const lab = n => LABEL[n] || n;
const f4 = v => v == null || isNaN(v) ? '—' : (+v).toFixed(4);
const f2 = v => v == null || isNaN(v) ? '—' : (+v).toFixed(2);
const sgn = (v, d = 4) => v == null || isNaN(v) ? '—' : (v >= 0 ? '+' : '−') + Math.abs(v).toFixed(d);
const Mt = t => (t / 1e6).toFixed(t % 1e6 ? 1 : 0) + 'M';
const mean = a => a.reduce((s, v) => s + v, 0) / Math.max(1, a.length);
const has = n => !!RUNS[n];

function shade(hex, k, n) {
  const v = parseInt(hex.slice(1), 16), r = v >> 16, g = (v >> 8) & 255, b = v & 255, t = 0.62 * k / Math.max(1, n - 1);
  return `rgb(${Math.round(r + (255 - r) * t)},${Math.round(g + (255 - g) * t)},${Math.round(b + (255 - b) * t)})`;
}
function el(tag, attrs, parent) {
  const e = document.createElementNS(SVGNS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (parent) parent.appendChild(e);
  return e;
}
function fill(id, html) { const e = document.getElementById(id); if (e && html != null) e.innerHTML = html; }

/* ------------------------------------------------------------------ theme + brand */
(function () {
  const b = $('#theme'), root = document.documentElement;
  b.addEventListener('click', () => {
    const dark = root.getAttribute('data-theme') ? root.getAttribute('data-theme') === 'dark' : matchMedia('(prefers-color-scheme: dark)').matches;
    root.setAttribute('data-theme', dark ? 'light' : 'dark');
    redrawAll();
  });
  const m = $('#brandmark');
  for (let i = 0; i < 8; i++) { const s = document.createElement('span'); s.style.background = shade(SLOTS[i % 4], i >> 2, 2); m.appendChild(s); }
})();

/* ------------------------------------------------------------------ scales + ticks */
function nice(lo, hi, n = 5) {
  const span = hi - lo || 1, step0 = span / n, p = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * p).find(s => span / s <= n + 0.5) || 10 * p;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) out.push(+v.toFixed(10));
  return out;
}
function logTicks(lo, hi) {
  const out = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++)
    for (const m of [1, 2, 5]) { const v = m * Math.pow(10, e); if (v >= lo * 0.999 && v <= hi * 1.001) out.push(v); }
  return out;
}

/* ------------------------------------------------------------------ line chart */
const CHARTS = [];
function lineChart(host, series, o = {}) {
  host = typeof host === 'string' ? $(host) : host;
  if (!host) return null;
  const st = { series, o, hidden: new Set(o.hidden || []) };
  const W = o.w || 640, H = o.h || 300, m = Object.assign({ l: 50, r: 14, t: 12, b: 34 }, o.m || {});
  function draw(progress = 1) {
    host.innerHTML = '';
    const vis = st.series.filter(s => !st.hidden.has(s.name) && s.x.length);
    const all = st.series.filter(s => s.x.length);
    const xs = all.flatMap(s => s.x), ys = (vis.length ? vis : all).flatMap(s => s.y).filter(v => v != null && isFinite(v));
    let x0 = o.xmin ?? Math.min(...xs), x1 = o.xmax ?? Math.max(...xs);
    let y0 = o.ymin ?? Math.min(...ys), y1 = o.ymax ?? Math.max(...ys);
    if (o.ypad !== 0 && o.ymin == null) { const p = (y1 - y0) * 0.06 || 0.1; y0 -= p; y1 += p; }
    if (o.yclip) { y1 = Math.min(y1, y0 + o.yclip); }
    const lx = o.xlog, ly = o.ylog;
    const X = v => m.l + (W - m.l - m.r) * (lx ? (Math.log(v) - Math.log(x0)) / (Math.log(x1) - Math.log(x0)) : (v - x0) / (x1 - x0 || 1));
    const Y = v => H - m.b - (H - m.t - m.b) * (ly ? (Math.log(v) - Math.log(y0)) / (Math.log(y1) - Math.log(y0)) : (v - y0) / (y1 - y0 || 1));
    const svg = el('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': o.aria || 'chart' }, host);
    (o.bands || []).forEach(([a, b, t]) => {
      el('rect', { x: X(Math.max(a, x0)), y: m.t, width: Math.max(0, X(Math.min(b, x1)) - X(Math.max(a, x0))), height: H - m.t - m.b, fill: css('--rule-2') }, svg);
      if (t) { const tx = el('text', { x: X(Math.max(a, x0)) + 4, y: m.t + 12 }, svg); tx.textContent = t; }
    });
    const yt = ly ? logTicks(y0, y1) : nice(y0, y1, o.yn || 5);
    yt.forEach(v => { el('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'gl' }, svg); const t = el('text', { x: m.l - 6, y: Y(v) + 3.5, 'text-anchor': 'end' }, svg); t.textContent = (o.yfmt || (v => +v.toPrecision(4)))(v); });
    const xt = lx ? logTicks(x0, x1) : nice(x0, x1, o.xn || 6);
    xt.forEach(v => { const t = el('text', { x: X(v), y: H - m.b + 16, 'text-anchor': 'middle' }, svg); t.textContent = (o.xfmt || Mt)(v); });
    el('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, class: 'ax' }, svg);
    if (o.xlabel) { const t = el('text', { x: (m.l + W - m.r) / 2, y: H - 3, 'text-anchor': 'middle' }, svg); t.textContent = o.xlabel; }
    if (o.ylabel) { const t = el('text', { x: 12, y: (m.t + H - m.b) / 2, 'text-anchor': 'middle', transform: `rotate(-90 12 ${(m.t + H - m.b) / 2})` }, svg); t.textContent = o.ylabel; }
    (o.hlines || []).forEach(h => {
      if (h.y < y0 || h.y > y1) return;
      el('line', { x1: m.l, x2: W - m.r, y1: Y(h.y), y2: Y(h.y), stroke: h.color || css('--ink-2'), 'stroke-dasharray': '3 4', 'stroke-width': 1 }, svg);
      if (h.label) { const t = el('text', { x: W - m.r - 4, y: Y(h.y) - 5, 'text-anchor': 'end' }, svg); t.textContent = h.label; }
    });
    const clip = el('clipPath', { id: 'c' + Math.random().toString(36).slice(2) }, el('defs', {}, svg));
    el('rect', { x: m.l, y: m.t - 2, width: W - m.l - m.r, height: H - m.t - m.b + 4 }, clip);
    const g = el('g', { 'clip-path': `url(#${clip.id})` }, svg);
    const paths = [];
    st.series.forEach(s => {
      if (!s.x.length) return;
      let d = '', pen = false;
      s.x.forEach((x, i) => {
        const y = s.y[i];
        if (y == null || !isFinite(y) || (lx && x <= 0) || (ly && y <= 0)) { pen = false; return; }
        d += (pen ? 'L' : 'M') + X(x).toFixed(1) + ',' + Y(Math.max(Math.min(y, y1 * 10), ly ? y0 / 10 : -1e9)).toFixed(1); pen = true;
      });
      const p = el('path', { d, class: 'ln' + (st.hidden.has(s.name) ? ' dim' : ''), stroke: s.color, 'stroke-width': s.width || 1.8 }, g);
      if (s.dash) p.setAttribute('stroke-dasharray', s.dash);
      if (s.dots) s.x.forEach((x, i) => { if (s.y[i] != null && !st.hidden.has(s.name)) el('circle', { cx: X(x), cy: Y(s.y[i]), r: 2.6, fill: s.color }, g); });
      paths.push(p);
    });
    if (progress < 1 && !reduce) {
      paths.forEach(p => { const L = p.getTotalLength(); p.style.strokeDasharray = L; p.style.strokeDashoffset = L; p.getBoundingClientRect();
        p.style.transition = 'stroke-dashoffset 2.6s cubic-bezier(.3,.1,.2,1)'; p.style.strokeDashoffset = 0; });
    }
    // hover
    const tip = document.createElement('div'); tip.className = 'tip'; host.appendChild(tip);
    const cur = el('line', { y1: m.t, y2: H - m.b, stroke: css('--muted'), 'stroke-width': 1, opacity: 0 }, svg);
    svg.addEventListener('mousemove', ev => {
      const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
      const xv = lx ? Math.exp(Math.log(x0) + (px - m.l) / (W - m.l - m.r) * (Math.log(x1) - Math.log(x0))) : x0 + (px - m.l) / (W - m.l - m.r) * (x1 - x0);
      const rows = [];
      let xs_ = null;
      st.series.forEach(s => {
        if (st.hidden.has(s.name) || !s.x.length || s.notip) return;
        let bi = 0, bd = Infinity;
        s.x.forEach((x, i) => { const dd = Math.abs((lx ? Math.log(x) : x) - (lx ? Math.log(xv) : xv)); if (dd < bd && s.y[i] != null) { bd = dd; bi = i; } });
        if (s.x[bi] < x0 || s.x[bi] > x1) return;
        xs_ = xs_ ?? s.x[bi];
        rows.push(`<i style="background:${s.color}"></i>${s.label || s.name}: <b>${(o.tfmt || f4)(s.y[bi])}</b>`);
      });
      if (!rows.length) { tip.classList.remove('on'); return; }
      cur.setAttribute('x1', X(xv)); cur.setAttribute('x2', X(xv)); cur.setAttribute('opacity', .5);
      tip.innerHTML = `<div style="opacity:.7">${(o.xfmtTip || o.xfmt || Mt)(xs_ ?? xv)}</div>` + rows.slice(0, 12).join('<br>');
      tip.style.left = Math.min(Math.max(70, (ev.clientX - r.left)), r.width - 70) + 'px'; tip.style.top = (ev.clientY - r.top) + 'px'; tip.classList.add('on');
    });
    svg.addEventListener('mouseleave', () => { tip.classList.remove('on'); cur.setAttribute('opacity', 0); });
  }
  st.draw = draw;
  st.toggle = name => { st.hidden.has(name) ? st.hidden.delete(name) : st.hidden.add(name); draw(); };
  draw();
  CHARTS.push(st);
  return st;
}
function legend(host, chart, items) {
  host = $(host); if (!host || !chart) return;
  host.innerHTML = '';
  items.forEach(s => {
    const b = document.createElement('button');
    b.setAttribute('aria-pressed', !chart.hidden.has(s.name));
    b.innerHTML = `<i style="background:${s.color}"></i>${s.label || s.name}`;
    b.addEventListener('click', ev => {
      if (ev.altKey || ev.shiftKey) { items.forEach(o => chart.hidden.add(o.name)); chart.hidden.delete(s.name); }
      else chart.toggle(s.name);
      [...host.children].forEach((c, i) => c.setAttribute('aria-pressed', !chart.hidden.has(items[i].name)));
      chart.draw();
    });
    host.appendChild(b);
  });
}

/* ------------------------------------------------------------------ horizontal bars + scatter */
function barsH(host, items, o = {}) {
  host = $(host); if (!host || !items.length) return;
  host.innerHTML = '';
  const W = o.w || 560, rh = o.rh || 26, m = { l: o.l || 150, r: 70, t: 6, b: 22 }, H = m.t + m.b + rh * items.length;
  const vs = items.map(i => i.v), lo = Math.min(0, ...vs), hi = Math.max(0, ...vs);
  const X = v => m.l + (W - m.l - m.r) * (v - lo) / (hi - lo || 1);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}` }, host);
  nice(lo, hi, 4).forEach(v => { el('line', { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: 'gl' }, svg); const t = el('text', { x: X(v), y: H - 6, 'text-anchor': 'middle' }, svg); t.textContent = (o.fmt || (x => +x.toPrecision(3)))(v); });
  items.forEach((it, i) => {
    const y = m.t + i * rh;
    const t = el('text', { x: m.l - 8, y: y + rh / 2 + 4, 'text-anchor': 'end' }, svg); t.textContent = it.label; t.style.fill = css('--ink-2');
    const r = el('rect', { x: Math.min(X(0), X(it.v)), y: y + 5, height: rh - 10, width: 0, rx: 3, fill: it.color }, svg);
    requestAnimationFrame(() => { r.style.transition = reduce ? '' : `width .9s ${i * 0.05}s cubic-bezier(.3,.1,.2,1)`; r.setAttribute('width', Math.abs(X(it.v) - X(0))); });
    const v = el('text', { x: Math.max(X(0), X(it.v)) + 6, y: y + rh / 2 + 4 }, svg); v.textContent = (o.vfmt || sgn)(it.v); v.style.fill = css('--ink');
  });
  el('line', { x1: X(0), x2: X(0), y1: m.t, y2: H - m.b, stroke: css('--ink-2'), 'stroke-width': 1 }, svg);
}
function scatter(host, pts, o = {}) {
  host = $(host); if (!host || !pts.length) return;
  host.innerHTML = '';
  const W = 560, H = 330, m = { l: 52, r: 18, t: 12, b: 38 };
  const xs = pts.map(p => p.x), ys = pts.map(p => p.y);
  const x0 = Math.min(...xs) / 1.6, x1 = Math.max(...xs) * 1.6, yp = (Math.max(...ys) - Math.min(...ys)) * 0.12 || .05;
  const y0 = Math.min(...ys) - yp, y1 = Math.max(...ys) + yp;
  const X = v => m.l + (W - m.l - m.r) * (Math.log(v) - Math.log(x0)) / (Math.log(x1) - Math.log(x0));
  const Y = v => H - m.b - (H - m.t - m.b) * (v - y0) / (y1 - y0);
  const svg = el('svg', { viewBox: `0 0 ${W} ${H}` }, host);
  logTicks(x0, x1).forEach(v => { el('line', { x1: X(v), x2: X(v), y1: m.t, y2: H - m.b, class: 'gl' }, svg); const t = el('text', { x: X(v), y: H - m.b + 15, 'text-anchor': 'middle' }, svg); t.textContent = v; });
  nice(y0, y1, 5).forEach(v => { el('line', { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v), class: 'gl' }, svg); const t = el('text', { x: m.l - 6, y: Y(v) + 3.5, 'text-anchor': 'end' }, svg); t.textContent = v.toFixed(2); });
  const xl = el('text', { x: (W + m.l) / 2, y: H - 4, 'text-anchor': 'middle' }, svg); xl.textContent = o.xlabel || '';
  const yl = el('text', { x: 12, y: H / 2, 'text-anchor': 'middle', transform: `rotate(-90 12 ${H / 2})` }, svg); yl.textContent = o.ylabel || '';
  pts.forEach((p, i) => {
    const c = el('circle', { cx: X(p.x), cy: Y(p.y), r: 0, fill: p.color, stroke: css('--panel'), 'stroke-width': 1.5 }, svg);
    setTimeout(() => { c.style.transition = 'r .5s'; c.setAttribute('r', 7); }, reduce ? 0 : 80 * i);
    const t = el('text', { x: X(p.x) + 10, y: Y(p.y) + 4 }, svg); t.textContent = p.label; t.style.fill = css('--ink-2');
    const tt = el('title', {}, c); tt.textContent = `${p.label}: MaxVio ${f2(p.x)}, val ${f4(p.y)}`;
  });
}

/* ------------------------------------------------------------------ helpers over runs */
function valSeries(n, withSeam = true) {
  const r = RUNS[n]; if (!r) return { name: n, x: [], y: [] };
  let x = r.evals.tokens.slice(), y = r.evals.val.slice();
  if (withSeam && r.seam && r.seam.val && r.seam.val.length) { x.unshift(r.t0); y.unshift(r.seam.val[0]); }
  return { name: n, label: lab(n), color: col(n), x, y };
}
function curveSeries(n, key, ema = 0) {
  const r = RUNS[n]; if (!r) return { name: n, x: [], y: [] };
  let y = r.curve[key].slice();
  if (ema) { let mm = null; y = y.map(v => v == null ? null : (mm = mm == null ? v : ema * mm + (1 - ema) * v)); }
  return { name: n, label: lab(n), color: col(n), x: r.curve.tokens.slice(), y };
}
const tail = (n, key, frac = 0.1) => { const v = RUNS[n].curve[key].filter(x => x != null); return mean(v.slice(-Math.max(1, Math.floor(v.length * frac)))); };

const SEAM = ['dense-cont', 'up-copy', 'up-copy-switch', 'up-slice', 'up-slice-noscale', 'up-partition', 'up-drop', 'up-shared'].filter(has);
const CONV = SEAM.filter(n => n !== 'dense-cont');
const best = CONV.length ? CONV.reduce((a, b) => RUNS[a].final_val < RUNS[b].final_val ? a : b) : null;
const dense50 = has('dense') ? RUNS.dense.final_val : null;
const ctx = {};          // numbers handed to findings.js templates
if (best) Object.assign(ctx, { best, bestLabel: lab(best), bestVal: RUNS[best].final_val, contVal: has('dense-cont') ? RUNS['dense-cont'].final_val : null });

/* ------------------------------------------------------------------ KPIs */
function kpis() {
  const k = [];
  if (best && has('dense-cont')) k.push([f4(RUNS[best].final_val), 'val', `${lab(best)} at 100M tokens, against <b>${f4(RUNS['dense-cont'].final_val)}</b> for the dense model trained on the same tokens (${sgn(RUNS[best].final_val - RUNS['dense-cont'].final_val, 3)})`]);
  if (has('up-slice') && dense50) k.push([sgn(RUNS['up-slice'].seam.val[0] - dense50, 4), '', 'loss jump when the dense model became 64 experts by slicing: the conversion is exact']);
  if (has('up-drop') && has('dense-cont')) { const c = RUNS['up-drop'].counts; k.push([(c.total / 1e6).toFixed(0), 'M', `parameters stored, <b>${(c.active / 1e6).toFixed(1)}M</b> used per token: the dense model's compute, 3.4× its weights`]); }
  if (has('bal-none') && has('bal-bias-seq')) k.push([Math.round(tail('bal-none', 'dead')), 'dead', `experts of 768 with no balancing, against <b>${Math.round(tail('bal-bias-seq', 'dead'))}</b> with the bias method (end of training)`]);
  fill('kpis', k.map(([v, u, l]) => `<div class="kpi"><div class="v">${v}<small>${u}</small></div><div class="l">${l}</div></div>`).join(''));
}

/* ------------------------------------------------------------------ hero animation */
function hero() {
  const cv = $('#hero'); if (!cv) return;
  const g = cv.getContext('2d'), W = cv.width, H = cv.height;
  let method = 'slice', t0 = performance.now();
  const rnd = (s => () => (s = (s * 16807) % 2147483647) / 2147483647)(7);
  const parts = {};                        // per method, which slices each of the 64 experts holds
  function build() {
    const P = (k) => { const a = [0, 1, 2, 3, 4, 5, 6, 7]; for (let i = 7; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; } return a.slice(0, k); };
    parts.copy = Array.from({ length: 8 }, () => [0, 1, 2, 3, 4, 5, 6, 7]);
    parts.slice = Array.from({ length: 64 }, (_, e) => [e % 8]);
    parts.partition = Array.from({ length: 64 }, () => P(1));
    parts.drop = Array.from({ length: 64 }, (_, e) => [e % 8]);
    parts.shared = Array.from({ length: 60 }, () => P(1).map(v => 4 + (v % 4)));
  }
  build();
  const CAP = {
    copy: 'copy · 8 experts, each the whole dense network; every token uses 1 → exactly the dense function',
    slice: 'slice · the 1,024 neurons cut into 8 slices of 128, each cloned 8 times; a token uses one clone of each slice → exact',
    partition: 'partition · every expert a random 128 of the 1,024 neurons; right only on average',
    drop: 'drop-upcycling · slices again, but half of every expert\'s neurons redrawn (hatched): different from the start',
    shared: 'shared · half the neurons always on (left), the other half cut into 60 routed experts; a token uses 4 of them',
  };
  const tokens = [];
  const ease = x => x < 0 ? 0 : x > 1 ? 1 : x * x * (3 - 2 * x);
  function layout() {
    const n = method === 'copy' ? 8 : method === 'shared' ? 60 : 64;
    const cols = method === 'copy' ? 4 : method === 'shared' ? 10 : 8, rows = Math.ceil(n / cols);
    const gx = method === 'shared' ? 300 : 120, gw = W - gx - 40, gy = 230, gh = H - gy - 40;
    const cw = gw / cols, ch = gh / rows;
    return Array.from({ length: n }, (_, e) => ({ x: gx + (e % cols) * cw + 4, y: gy + Math.floor(e / cols) * ch + 4, w: cw - 8, h: ch - 8 }));
  }
  function frame(now) {
    const ink = css('--ink'), muted = css('--muted'), panel = css('--panel'), rule = css('--rule');
    const t = ((now - t0) / 1000) % 11;
    g.clearRect(0, 0, W, H);
    g.fillStyle = panel; g.fillRect(0, 0, W, H);
    // the dense layer
    const dx = 120, dw = W - 160, dy = 60, dh = 60;
    g.font = '500 30px Geist, sans-serif'; g.fillStyle = muted; g.fillText('dense FFN: 1,024 neurons = 8 slices of 128', dx, dy - 14);
    const split = ease((t - 0.8) / 1.2);
    for (let s = 0; s < 8; s++) {
      const x = dx + s * dw / 8 + split * (s - 3.5) * 6;
      g.fillStyle = SLOTS[s]; g.globalAlpha = 0.95; g.fillRect(x + 1, dy, dw / 8 - 2, dh); g.globalAlpha = 1;
    }
    const L = layout(), P = parts[method], grow = ease((t - 2) / 1.8);
    g.fillStyle = muted; g.font = '500 30px Geist, sans-serif';
    g.fillText(method === 'copy' ? '8 experts × 1,024' : method === 'shared' ? 'shared 512   +   60 routed experts × 128' : '64 experts × 128', method === 'shared' ? 300 : 120, 214);
    if (method === 'shared') {     // the shared expert
      const a = grow; g.globalAlpha = a;
      for (let s = 0; s < 4; s++) { g.fillStyle = SLOTS[s]; g.fillRect(40 + s * 58, 236, 54, H - 290); }
      g.fillStyle = muted; g.fillText('shared', 40, H - 22); g.globalAlpha = 1;
    }
    // experts, flying out of the dense layer
    const route = ease((t - 4) / 0.6), lit = new Map();
    tokens.forEach(k => k.pick.forEach(e => lit.set(e, Math.max(lit.get(e) || 0, k.glow))));
    L.forEach((b, e) => {
      const src = P[e][0], sx = dx + src * dw / 8, sy = dy;
      const x = sx + (b.x - sx) * grow, y = sy + (b.y - sy) * grow, w = dw / 8 + (b.w - dw / 8) * grow, h = dh + (b.h - dh) * grow;
      g.globalAlpha = 0.18 + 0.82 * Math.min(1, grow * 2);
      if (P[e].length > 1) { P[e].forEach((s, i) => { g.fillStyle = SLOTS[s]; g.fillRect(x + i * w / P[e].length, y, w / P[e].length + .5, h); }); }
      else {
        const clone = method === 'slice' || method === 'drop' ? Math.floor(e / 8) : 0;
        g.fillStyle = shade(SLOTS[P[e][0]], clone, 8); g.fillRect(x, y, w, h);
      }
      if (method === 'drop' && grow > 0.9) {            // hatched redrawn half
        g.save(); g.beginPath(); g.rect(x + w / 2, y, w / 2, h); g.clip(); g.strokeStyle = panel; g.lineWidth = 2;
        for (let q = -h; q < w; q += 7) { g.beginPath(); g.moveTo(x + w / 2 + q, y + h); g.lineTo(x + w / 2 + q + h, y); g.stroke(); }
        g.restore();
      }
      const l = lit.get(e) || 0;
      if (l > 0) { g.globalAlpha = l; g.strokeStyle = ink; g.lineWidth = 3; g.strokeRect(x - 2, y - 2, w + 4, h + 4); }
      g.globalAlpha = 1;
    });
    // tokens
    if (t > 4.2 && t < 10.4 && Math.random() < 0.09 && tokens.length < 3) {
      const k = method === 'copy' ? 1 : method === 'shared' ? 4 : 8, n = L.length, pick = new Set();
      if (method === 'slice' || method === 'drop') for (let s = 0; s < 8; s++) pick.add(s + 8 * Math.floor(Math.random() * 8));
      while (pick.size < k) pick.add(Math.floor(Math.random() * n));
      tokens.push({ born: now, pick: [...pick], glow: 0 });
    }
    for (let i = tokens.length - 1; i >= 0; i--) {
      const k = tokens[i], a = (now - k.born) / 1500;
      if (a > 1.5 || t < 4) { tokens.splice(i, 1); continue; }
      k.glow = a < 0.6 ? 0 : Math.max(0, 1 - (a - 0.6) / 0.9);
      k.pick.forEach(e => {
        const b = L[e]; const p = ease(a / 0.6);
        const x = 40 + (b.x + b.w / 2 - 40) * p, y = 150 + (b.y + b.h / 2 - 150) * p;
        g.beginPath(); g.arc(x, y, 7, 0, 7); g.fillStyle = css('--accent'); g.globalAlpha = a < 0.6 ? 1 : k.glow; g.fill(); g.globalAlpha = 1;
      });
    }
    if (route > 0) { g.beginPath(); g.arc(40, 150, 10, 0, 7); g.fillStyle = css('--accent'); g.fill(); g.fillStyle = muted; g.fillText('token', 22, 130); }
    $('#hero-step').textContent = t < 0.8 ? 'dense' : t < 2 ? 'split into slices' : t < 4 ? (method === 'copy' ? 'copy' : 'build experts') : 'route: a token picks its experts';
    if (!reduce) requestAnimationFrame(frame);
  }
  $('#hero-cap').textContent = CAP[method];
  document.querySelectorAll('#hero-method button').forEach(b => b.addEventListener('click', () => {
    method = b.dataset.m; t0 = performance.now(); tokens.length = 0;
    document.querySelectorAll('#hero-method button').forEach(x => x.setAttribute('aria-pressed', x === b));
    $('#hero-cap').textContent = CAP[method];
    if (reduce) frame(t0 + 6000);
  }));
  if (reduce) frame(t0 + 6000); else requestAnimationFrame(frame);
}

/* ------------------------------------------------------------------ 01 seam */
function seam() {
  if (!SEAM.length) return;
  fill('seam-lede', T.seam && T.seam(ctx, RUNS));
  // method cards
  const cards = [['up-copy', 'copy', '8 full copies, top-1'], ['up-slice', 'slice', '8 clones × 8 slices, top-8, exact'], ['up-partition', 'partition', 'random 128 of 1,024 neurons'],
    ['up-drop', 'drop', 'slice, half the neurons redrawn'], ['up-shared', 'shared', 'shared 512 + 60 routed, top-4'], ['up-copy-switch', 'Switch gate', 'copy, un-normalised top-1'],
    ['up-slice-noscale', 'no scale factor', 'slice without the ×8'], ['moe-scratch', 'from scratch', 'same MoE, random start']].filter(c => has(c[0]));
  fill('methods', cards.map(([n, t, d]) => `<button class="method" data-n="${n}" aria-pressed="false"><span class="t"><span class="sw" style="background:${col(n)}"></span>${t}</span><span class="d">${d}</span>
    <span class="v">${f4(RUNS[n].final_val)} <span class="${RUNS[n].final_val < (ctx.contVal || 0) ? 'neg' : 'pos'}">${has('dense-cont') ? sgn(RUNS[n].final_val - RUNS['dense-cont'].final_val, 3) : ''}</span></span></button>`).join(''));
  const extra = ['moe-scratch', 'dense-wide', 'dense-full'].filter(has);
  const ser = [Object.assign(valSeries('dense', false), { width: 2.6, label: 'dense (0 → 50M)' }), ...SEAM.map(n => valSeries(n)), ...extra.map(n => Object.assign(valSeries(n), { dash: '5 4' }))];
  let zoom = true;
  const lo = Math.min(...SEAM.concat(extra).map(n => Math.min(...RUNS[n].evals.val)));
  const ch = lineChart('#clock-chart', ser, { w: 1080, h: 380, ylabel: 'validation loss', xmin: 50e6, xmax: 100e6, ymin: lo - 0.03, ymax: lo + 0.62, bands: [[85e6, 100e6, 'LR decay']], hlines: [{ y: dense50, label: 'dense at 50M' }] });
  legend('#clock-legend', ch, ser);
  document.querySelectorAll('#clock-range button').forEach(b => b.addEventListener('click', () => {
    zoom = b.dataset.r === 'zoom';
    document.querySelectorAll('#clock-range button').forEach(x => x.setAttribute('aria-pressed', x === b));
    Object.assign(ch.o, zoom ? { xmin: 50e6, ymin: lo - 0.03, ymax: lo + 0.62 } : { xmin: 0, ymin: null, ymax: 7.5 });
    ch.draw(0);
  }));
  $('#clock-play').addEventListener('click', () => ch.draw(0));
  document.querySelectorAll('#methods .method').forEach(b => b.addEventListener('click', () => {
    const n = b.dataset.n, on = b.getAttribute('aria-pressed') === 'true';
    document.querySelectorAll('#methods .method').forEach(x => x.setAttribute('aria-pressed', 'false'));
    ch.hidden.clear();
    if (!on) { ser.forEach(s => { if (![n, 'dense', 'dense-cont'].includes(s.name)) ch.hidden.add(s.name); }); b.setAttribute('aria-pressed', 'true'); }
    legend('#clock-legend', ch, ser); ch.draw(0);
  }));
  // seam zoom
  const sz = SEAM.filter(n => n !== 'dense-cont').map(n => { const s = RUNS[n].seam; return { name: n, label: lab(n), color: col(n), x: s.step.map(v => Math.max(v, 0.5)), y: s.val, dots: true }; });
  lineChart('#seam-chart', sz, { w: 560, h: 300, xlog: true, xfmt: v => v < 1 ? '0' : String(v), xfmtTip: v => (v < 1 ? 0 : v) + ' steps', xlabel: 'steps after the conversion', hlines: [{ y: dense50, label: 'dense' }], yclip: 2.2 });
  barsH('#jump-chart', CONV.map(n => ({ label: lab(n), v: RUNS[n].seam.val[0] - dense50, color: col(n) })), { l: 160 });
  const rg = ['up-copy', 'up-copy-switch', 'up-slice', 'up-drop'].filter(has).map(n => curveSeries(n, 'rgnorm', 0.95));
  lineChart('#rg-chart', rg, { w: 560, h: 280, ylog: true, tfmt: v => (+v).toExponential(2), yfmt: v => v.toExponential(0) });
  const fs = ['up-copy', 'up-slice', 'up-drop', 'up-copy-switch', 'up-slice-noscale'].filter(has).map(n => {
    const e = RUNS[n].evals; return { name: n, label: lab(n), color: col(n), x: e.tokens, y: e.family_sim.map(f => f ? mean(f.filter(v => v != null)) : null), dots: true };
  });
  lineChart('#fam-chart', fs, { w: 560, h: 280, ymin: 0, ymax: 1.02 });
  // table
  const rows = SEAM.concat(extra).map(n => { const r = RUNS[n], s = r.seam && r.seam.val.length ? r.seam.val[0] : null;
    return `<tr><td><span class="sw" style="background:${col(n)}"></span>${lab(n)}</td><td>${s == null ? '—' : f4(s)}</td><td>${s == null ? '—' : sgn(s - dense50)}</td>
    <td><b>${f4(r.final_val)}</b></td><td class="${r.final_val - ctx.contVal < 0 ? 'neg' : 'pos'}">${n === 'dense-cont' ? '—' : sgn(r.final_val - ctx.contVal)}</td>
    <td>${(r.counts.total / 1e6).toFixed(1)}M</td><td>${(r.counts.active / 1e6).toFixed(1)}M</td><td>${Math.round(r.tok_per_s).toLocaleString()}</td><td>$${r.cost_usd.toFixed(2)}</td></tr>`; }).join('');
  fill('seam-table', `<table><thead><tr><th>arm</th><th>val at the seam</th><th>jump</th><th>val @ 100M</th><th>vs dense-cont</th><th>total</th><th>active</th><th>tok/s</th><th>cost</th></tr></thead><tbody>${rows}</tbody></table>`);
}

/* ------------------------------------------------------------------ heatmap player */
const CMAP = ['#14121a', '#3b3550', '#f4f2f8', '#f0a6c4', '#e87ba4', '#9c1f5a'].map(h => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16)]);
function cmap(v) {           // v = log2(share) in [-6, 4]; dead handled by caller
  const x = Math.min(1, Math.max(0, (v + 6) / 10)) * (CMAP.length - 1), i = Math.min(CMAP.length - 2, Math.floor(x)), f = x - i;
  return CMAP[i].map((c, j) => Math.round(c + (CMAP[i + 1][j] - c) * f));
}
function player(opts) {
  const { names, segHost, scrub, playBtn, draw } = opts;
  const avail = names.filter(n => FR[n]);
  if (!avail.length) return;
  let cur = avail[0], i = 0, timer = null;
  fill(segHost.slice(1), avail.map((n, j) => `<button data-n="${n}" aria-pressed="${j === 0}">${lab(n)}</button>`).join(''));
  const sc = $(scrub);
  function show() { sc.max = FR[cur].tokens.length - 1; sc.value = i; draw(cur, i); }
  function stop() { clearInterval(timer); timer = null; $(playBtn).dataset.on = 0; }
  $(playBtn).addEventListener('click', () => {
    if (timer) return stop();
    $(playBtn).dataset.on = 1;
    if (i >= FR[cur].tokens.length - 1) i = 0;
    timer = setInterval(() => { i++; show(); if (i >= FR[cur].tokens.length - 1) stop(); }, reduce ? 0 : 140);
  });
  sc.addEventListener('input', () => { stop(); i = +sc.value; show(); });
  document.querySelectorAll(segHost + ' button').forEach(b => b.addEventListener('click', () => {
    cur = b.dataset.n; i = Math.min(i, FR[cur].tokens.length - 1);
    document.querySelectorAll(segHost + ' button').forEach(x => x.setAttribute('aria-pressed', x === b)); show();
  }));
  i = 0; show();
  const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting && !timer && i === 0 && !reduce) $(playBtn).click(); }), { threshold: 0.5 });
  io.observe($(scrub));
  return { redraw: show };
}

/* ------------------------------------------------------------------ 02 balance */
function balance() {
  const B = Object.keys(RUNS).filter(n => n.startsWith('bal-') && n !== 'bal-dense');
  if (!B.length) return;
  fill('bal-lede', T.balance && T.balance(ctx, RUNS));
  const cv = $('#heat'), g = cv.getContext('2d');
  player({ names: ['bal-none', 'bal-none-sigmoid', 'bal-aux', 'bal-aux-1e-3', 'bal-bias', 'bal-bias-seq', 'bal-bias-fast', 'bal-cf1'], segHost: '#heat-run', scrub: '#heat-scrub', playBtn: '#heat-play',
    draw(n, i) {
      const S = FR[n].share[i], L = S.length, E = S[0].length, cw = cv.width / E, chh = cv.height / L;
      const img = g.createImageData(cv.width, cv.height);
      for (let l = 0; l < L; l++) for (let e = 0; e < E; e++) {
        const v = S[l][e], c = v <= 0 ? [5, 4, 10] : cmap(Math.log2(v));
        for (let y = Math.floor(l * chh) + 1; y < Math.floor((l + 1) * chh); y++) for (let x = Math.floor(e * cw) + 1; x < Math.floor((e + 1) * cw); x++) {
          const p = (y * cv.width + x) * 4; img.data[p] = c[0]; img.data[p + 1] = c[1]; img.data[p + 2] = c[2]; img.data[p + 3] = 255; }
      }
      g.putImageData(img, 0, 0);
      const F = FR[n];
      fill('heat-meta', `<span>${lab(n)}</span><span>tokens <b>${Mt(F.tokens[i])}</b></span><span>loss <b>${f2(F.loss[i])}</b></span><span>MaxVio <b>${f2(F.maxvio[i])}</b></span><span>dead <b>${F.dead[i]}</b> / ${L * E}</span>`);
    } });
  const pts = ['bal-none', 'bal-aux-1e-3', 'bal-aux', 'bal-aux-1e-1', 'bal-bias', 'bal-bias-seq', 'bal-bias-fast', 'bal-bias-softmax', 'bal-zloss', 'bal-bf16-router', 'bal-init-big'].filter(has)
    .map(n => ({ x: Math.max(0.02, tail(n, 'maxvio')), y: RUNS[n].final_val, label: lab(n), color: col(n) }));
  scatter('#trade-chart', pts, { xlabel: 'MaxVio (log)', ylabel: 'validation loss at 30M' });
  const ds = ['bal-none', 'bal-none-sigmoid', 'bal-aux', 'bal-bias', 'bal-bias-seq', 'bal-bias-fast'].filter(has).map(n => curveSeries(n, 'dead', 0.8));
  const dc = lineChart('#dead-chart', ds, { w: 560, h: 280, ymin: 0, tfmt: v => Math.round(v) });
  legend('#dead-legend', dc, ds);
  const sc = ANA.scope || null;
  if (sc) lineChart('#scope-chart', Object.keys(sc).map((n, i) => ({ name: n, label: lab(n), color: col(n), x: sc[n].map((_, j) => j + 1), y: sc[n], dots: true })),
    { w: 560, h: 280, xfmt: v => 'L' + v, xfmtTip: v => 'layer ' + v, ymin: null });
  const cap = ['bal-aux', 'bal-cf125', 'bal-cf1'].filter(has).map(n => curveSeries(n, 'dropped', 0.9));
  lineChart('#cap-chart', cap, { w: 560, h: 280, ymin: 0, yfmt: v => (v * 100).toFixed(0) + '%', tfmt: v => (v * 100).toFixed(1) + '%' });
  const rows = B.concat(has('bal-dense') ? ['bal-dense'] : []).sort((a, b) => RUNS[a].final_val - RUNS[b].final_val).map(n => {
    const r = RUNS[n], moe = n !== 'bal-dense';
    return `<tr><td><span class="sw" style="background:${col(n)}"></span>${n === 'bal-dense' ? 'dense (reference)' : lab(n)}</td><td><b>${f4(r.final_val)}</b></td><td>${moe ? f2(tail(n, 'maxvio')) : '—'}</td><td>${moe ? Math.round(tail(n, 'dead')) : '—'}</td>
    <td>${moe ? f2(tail(n, 'entropy')) : '—'}</td><td>${moe ? (tail(n, 'dropped') * 100).toFixed(1) + '%' : '—'}</td><td>${moe ? f2(tail(n, 'z')) : '—'}</td></tr>`; }).join('');
  fill('bal-table', `<table><thead><tr><th>run (30M tokens)</th><th>val</th><th>MaxVio</th><th>dead</th><th>router entropy</th><th>dropped</th><th>z</th></tr></thead><tbody>${rows}</tbody></table>`);
}

/* ------------------------------------------------------------------ 03 grow */
function grow() {
  const G = Object.keys(RUNS).filter(n => n.startsWith('grow-'));
  if (!G.length) return;
  fill('grow-lede', T.grow && T.grow(ctx, RUNS));
  const host = $('#fam-bars');
  player({ names: ['grow-clone', 'grow-clone-prob', 'grow-drop', 'grow-clone-nobal', 'grow-clone-prob-nobal', 'grow-clone-k32'], segHost: '#fam-run', scrub: '#fam-scrub', playBtn: '#fam-play',
    draw(n, i) {
      const S = FR[n].share[i], E = S[0].length, m = S[0].map((_, e) => mean(S.map(r => r[e])));
      const W = 1080, H = 250, mb = 26, max = Math.max(4, ...m);
      host.innerHTML = '';
      const svg = el('svg', { viewBox: `0 0 ${W} ${H}` }, host), bw = (W - 20) / E;
      m.forEach((v, e) => { const h = (H - mb - 10) * Math.min(v, max) / max;
        el('rect', { x: 10 + e * bw + 1, y: H - mb - h, width: bw - 2, height: Math.max(h, v === 0 ? 0 : 1), rx: 2, fill: shade(SLOTS[Math.floor(e / 4) % 8], e % 4, 4), opacity: Math.floor(e / 4) >= 8 ? 0.75 : 1 }, svg);
        if (v === 0) { const t = el('text', { x: 10 + e * bw + bw / 2, y: H - mb - 4, 'text-anchor': 'middle' }, svg); t.textContent = '×'; t.style.fill = css('--bad'); } });
      const y1 = H - mb - (H - mb - 10) / max; el('line', { x1: 10, x2: W - 10, y1, y2: y1, stroke: css('--ink-2'), 'stroke-dasharray': '3 4' }, svg);
      for (let f = 0; f < 16; f++) { const t = el('text', { x: 10 + (f * 4 + 2) * bw, y: H - 8, 'text-anchor': 'middle' }, svg); t.textContent = 'F' + f; }
      const F = FR[n];
      fill('fam-meta', `<span>${lab(n)}</span><span>tokens <b>${Mt(F.tokens[i])}</b></span><span>loss <b>${f2(F.loss[i])}</b></span><span>dead <b>${F.dead[i]}</b> / 768</span><span>MaxVio <b>${f2(F.maxvio[i])}</b></span>`);
    } });
  const ser = ['stageA-cont'].concat(G).filter(has).map(n => valSeries(n)).concat(['up-slice', 'up-drop'].filter(has).map(n => Object.assign(valSeries(n), { dash: '5 4', label: lab(n) + ' (direct)' })));
  if (has('stageA')) ser.unshift(Object.assign(valSeries('stageA'), { width: 2.6, label: 'stage A (16 experts)' }));
  const lo = Math.min(...ser.map(s => Math.min(...s.y.filter(v => v != null))));
  const gc = lineChart('#grow-chart', ser, { w: 560, h: 320, xmin: 50e6, xmax: 100e6, ymin: lo - 0.02, ymax: lo + 0.5 });
  legend('#grow-legend', gc, ser);
  lineChart('#grow-div', G.filter(has).map(n => { const e = RUNS[n].evals; return { name: n, label: n, color: col(n), x: e.tokens, y: e.family_sim.map(f => f ? mean(f.filter(v => v != null)) : null), dots: true }; }),
    { w: 560, h: 320, ymin: 0, ymax: 1.02 });
  const ref = has('stageA-cont') ? RUNS['stageA-cont'].final_val : null, sa = has('stageA') ? RUNS.stageA.final_val : null;
  const rows = ['stageA-cont'].concat(G).filter(has).map(n => { const r = RUNS[n], s = r.seam.val[0];
    return `<tr><td><span class="sw" style="background:${col(n)}"></span>${n}</td><td>${f4(s)}</td><td>${sgn(s - sa)}</td><td><b>${f4(r.final_val)}</b></td><td class="${r.final_val - ref < 0 ? 'neg' : 'pos'}">${n === 'stageA-cont' ? '—' : sgn(r.final_val - ref)}</td><td>${Math.round(mean(r.curve.dead.slice(-20)))}</td></tr>`; }).join('');
  fill('grow-table', `<table><thead><tr><th>run (75M → 100M)</th><th>val at growth</th><th>jump</th><th>val @ 100M</th><th>vs stage A continued</th><th>dead at end</th></tr></thead><tbody>${rows}</tbody></table>`);
}

/* ------------------------------------------------------------------ 04 inside */
function inside() {
  const key = Object.keys(ANA).find(k => k === 'model_' + (best || 'up-drop')) || Object.keys(ANA).find(k => k.startsWith('model_up'));
  if (!key) return;
  const A = ANA[key], scr = ANA['model_moe-scratch'];
  fill('inside-lede', T.inside && T.inside(ctx, ANA, A));
  // token explorer
  const toks = A.example_text || [], cv = $('#tokgrid'), g = cv.getContext('2d');
  const fam = A.family || [];
  fill('tokens', toks.map((t, i) => `<span data-i="${i}">${t.replace(/&/g, '&amp;').replace(/</g, '&lt;')}</span>`).join(''));
  function showTok(i) {
    const L = A.L, E = A.E, cw = cv.width / E, ch = cv.height / L;
    g.fillStyle = css('--heat-lo'); g.fillRect(0, 0, cv.width, cv.height);
    for (let l = 0; l < L; l++) for (let e = 0; e < E; e++) { g.fillStyle = 'rgba(255,255,255,0.05)'; g.fillRect(e * cw + 1, l * ch + 1, cw - 2, ch - 2); }
    for (let l = 0; l < L; l++) A.example_idx[l][i].forEach((e, j) => {
      const w = A.example_w[l][i][j], f = fam[l] ? fam[l][e] : -1;
      g.globalAlpha = 0.35 + 0.65 * Math.min(1, w * (A.k || 8) / 8 * 1.2);
      g.fillStyle = f >= 0 ? shade(SLOTS[f % 8], Math.floor(e / 8), 8) : css('--accent'); g.fillRect(e * cw + 1, l * ch + 1, cw - 2, ch - 2); g.globalAlpha = 1;
    });
    fill('tok-title', `“${toks[i].replace(/</g, '&lt;')}” → its ${A.k} experts in each layer`);
    document.querySelectorAll('#tokens span').forEach(s => s.classList.toggle('on', +s.dataset.i === i));
  }
  document.querySelectorAll('#tokens span').forEach(s => { s.addEventListener('mouseenter', () => showTok(+s.dataset.i)); s.addEventListener('click', () => showTok(+s.dataset.i)); });
  if (toks.length) showTok(Math.min(5, toks.length - 1));
  const L = A.L, layers = Array.from({ length: L }, (_, i) => i + 1);
  const mi = [{ name: 'class', label: 'token class', color: '#e87ba4', x: layers, y: A.mi_class, dots: true }, { name: 'topic', label: 'document topic', color: '#2a78d6', x: layers, y: A.mi_topic, dots: true },
    { name: 'shuf', label: 'token class, shuffled', color: '#8b86a0', x: layers, y: A.mi_class_shuffled, dash: '3 4' }];
  if (scr) mi.push({ name: 'sclass', label: 'token class (MoE from scratch)', color: '#e34948', x: layers, y: scr.mi_class, dash: '5 3' });
  lineChart('#mi-chart', mi, { w: 560, h: 280, xfmt: v => 'L' + v, xfmtTip: v => 'layer ' + v, ymin: 0, ymax: null });
  const p = A.prune, px = p.fracs.map(f => f * 100);
  lineChart('#prune-chart', [['frequency', '#2a78d6'], ['reap', '#e87ba4'], ['random', '#8b86a0']].map(([c, cc]) => ({ name: c, label: c, color: cc, x: px.map(v => Math.max(v, 0.0001)), y: p[c].map(v => v - A.base_loss), dots: true })),
    { w: 560, h: 280, xfmt: v => v.toFixed(0) + '%', xfmtTip: v => v.toFixed(1) + '% removed', xmin: 0, tfmt: v => sgn(v, 3) });
  const W = ANA['wins_' + key.slice(6)];
  if (W) barsH('#wins-chart', Object.entries(W.by_class).map(([k, v]) => ({ label: k, v: v[0], color: v[0] < 0 ? '#e87ba4' : '#8b86a0' })), { l: 120, vfmt: v => sgn(v, 3) });
  const S = ANA.settle;
  if (S) lineChart('#settle-chart', Object.entries(S).map(([n, d]) => { const t = d.tokens, t0 = t[0], t1 = t[t.length - 1]; return { name: n, label: n, color: col(n), x: t.map(v => Math.max(0.3, 100 * (v - t0) / Math.max(1, t1 - t0))), y: d.settled, dots: true }; }),
    { w: 560, h: 280, xlog: true, xmin: 0.3, xmax: 100, xfmt: v => v + '%', xfmtTip: v => v.toFixed(1) + '% of the run', ymin: -0.05, ymax: 1.02, hlines: [{ y: 0.6, label: 'OLMoE: 60% after 1%' }] });
}

/* ------------------------------------------------------------------ 05 place */
function place() {
  const key = Object.keys(ANA).find(k => k.startsWith('ep_'));
  if (!key) return;
  const P = ANA[key], cv = $('#ep'), g = cv.getContext('2d'), W = cv.width, H = cv.height;
  fill('place-lede', T.place && T.place(ctx, P));
  let mode = 'contiguous';
  const dots = [];
  const gx = i => 60 + i * (W - 120) / 8, gw = (W - 120) / 8 - 16, gy = 70, gh = 170;
  function tick() {
    const d = P[mode], layer = 6, load = d.gpu_load[layer], mx = Math.max(...load), mean_ = mean(load);
    g.clearRect(0, 0, W, H);
    for (let i = 0; i < 8; i++) {
      g.fillStyle = css('--rule-2'); g.fillRect(gx(i), gy, gw, gh);
      g.fillStyle = css('--muted'); g.font = '500 24px Geist, sans-serif'; g.fillText('GPU ' + i, gx(i) + 8, gy - 12);
      for (let e = 0; e < 8; e++) { g.fillStyle = shade(SLOTS[i], e, 8); g.fillRect(gx(i) + 8 + (e % 4) * (gw - 16) / 4, gy + 14 + Math.floor(e / 4) * 36, (gw - 16) / 4 - 4, 30); }
      const bh = 120 * load[i] / mx;
      g.fillStyle = load[i] > mean_ * 1.15 ? css('--bad') : css('--accent'); g.fillRect(gx(i) + 10, H - 30 - bh, gw - 20, bh);
      g.fillStyle = css('--ink-2'); g.fillText((load[i] / mean_).toFixed(2) + '×', gx(i) + 10, H - 36 - bh);
    }
    g.strokeStyle = css('--ink-2'); g.setLineDash([4, 5]); g.beginPath(); const ym = H - 30 - 120 * mean_ / mx; g.moveTo(40, ym); g.lineTo(W - 40, ym); g.stroke(); g.setLineDash([]);
    if (!reduce && dots.length < 60 && Math.random() < 0.6) {
      const home = Math.floor(Math.random() * 8), exp = Math.floor(Math.random() * 64);
      const tgt = mode === 'contiguous' ? Math.floor(exp / 8) : (P.place_balanced ? P.place_balanced[layer][exp] : Math.floor(Math.random() * 8));
      dots.push({ home, tgt, t: 0 });
    }
    for (let i = dots.length - 1; i >= 0; i--) {
      const q = dots[i]; q.t += 0.018; if (q.t > 2) { dots.splice(i, 1); continue; }
      const a = q.t < 1 ? q.t : 2 - q.t, x0 = gx(q.home) + gw / 2, x1 = gx(q.tgt) + gw / 2;
      const x = x0 + (x1 - x0) * a, y = gy + gh - 20 - Math.sin(Math.PI * a) * 60;
      g.beginPath(); g.arc(x, y, 5, 0, 7); g.fillStyle = q.home === q.tgt ? css('--good') : SLOTS[q.tgt]; g.fill();
    }
    fill('ep-meta', `<span>${mode === 'contiguous' ? 'experts 0–7 on GPU 0, 8–15 on GPU 1, …' : 'experts placed heaviest-first on the lightest GPU'}</span><span>tokens per GPU, layer 7: MaxVio <b>${f2((mx - mean_) / mean_)}</b></span><span>mean over layers <b>${f2(mean(d.maxvio))}</b></span><span>stay home <b>${(100 * mean(d.stay_home)).toFixed(1)}%</b></span>`);
    if (!reduce) requestAnimationFrame(tick);
  }
  document.querySelectorAll('#ep-place button').forEach(b => b.addEventListener('click', () => { mode = b.dataset.p; document.querySelectorAll('#ep-place button').forEach(x => x.setAttribute('aria-pressed', x === b)); if (reduce) tick(); }));
  tick();
}

/* ------------------------------------------------------------------ 06 claims + cost */
function claims() {
  if (T.claims) {
    const rows = T.claims(ctx, RUNS, ANA).map(([sec, claim, got, s]) => `<tr><td class="mono">${sec}</td><td style="white-space:normal; text-align:left; max-width:340px">${claim}</td><td style="white-space:normal; text-align:left">${got}</td><td><span class="pill ${s}">${{ ok: 'holds', warn: 'depends', no: 'did not hold' }[s]}</span></td></tr>`).join('');
    fill('claims-table', `<table><thead><tr><th>source</th><th style="text-align:left">the literature says</th><th style="text-align:left">what I measured</th><th></th></tr></thead><tbody>${rows}</tbody></table>`);
  }
  const b = Object.values(D.bench)[0];
  if (b) {
    fill('bench-sub', `${b.gpu}, torch ${b.torch}, batch 32 × 1,024. Bars: tokens per second (training step).`);
    barsH('#bench-chart', Object.entries(b.configs).filter(([, v]) => !v.oom).map(([k, v]) => ({ label: k.replace('moe ', ''), v: v.tok_per_s, color: k.startsWith('dense') ? '#57606a' : '#e87ba4' })),
      { l: 230, vfmt: v => Math.round(v / 1000) + 'k', fmt: v => Math.round(v / 1000) + 'k' });
  }
  const all = Object.entries(RUNS).sort((a, b) => b[1].cost_usd - a[1].cost_usd);
  const tot = all.reduce((s, [, r]) => s + r.cost_usd, 0), hrs = all.reduce((s, [, r]) => s + r.wall_s, 0) / 3600;
  fill('cost', `<div class="kpi" style="padding:0 0 10px"><div class="v">$${tot.toFixed(2)}<small>for ${all.length} runs</small></div><div class="l">${hrs.toFixed(1)} GPU-hours. The most expensive: ${all.slice(0, 3).map(([n, r]) => `${n} ($${r.cost_usd.toFixed(2)})`).join(', ')}.</div></div>`);
}

function redrawAll() { CHARTS.forEach(c => c.draw()); }
kpis(); hero(); seam(); balance(); grow(); inside(); place(); claims();
})();
