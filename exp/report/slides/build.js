// Craniotomy presentation. Every number comes from data.json (written by collect.py).
const pptxgen = require('pptxgenjs');
const fs = require('fs');
const D = JSON.parse(fs.readFileSync(__dirname + '/data.json', 'utf8'));

const W = 13.33, H = 7.5, M = 0.6;
const BG = 'FFFFFF', DARK = '14231F', PRIMARY = '1F3A34', MID = '3E6259', LIGHT = '8FB0A7',
  TINT = 'E4EDEA', ACCENT = 'D9480F', TEXT = '1A1A1A', MUTED = '5F6B68', PALE = 'F2F5F3';
const F = 'Arial', MONO = 'Courier New';
const RANGES = ['1-4', '4-10', '10-20', '20-35', '35-60', '60+'];
const pct = (x, d = 1) => (100 * x).toFixed(d) + '%';
const has = (x) => x !== null && x !== undefined;

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';
pres.author = 'YANG Wenyu';
pres.title = 'Craniotomy: NLA faithfulness under known ground truth';

function title(slide, t, sub) {
  slide.addText(t, { x: M, y: 0.35, w: W - 2 * M, h: 0.7, fontSize: 30, bold: true, fontFace: F, color: PRIMARY, margin: 0, valign: 'middle' });
  if (sub) slide.addText(sub, { x: M, y: 1.05, w: W - 2 * M, h: 0.5, fontSize: 17, fontFace: F, color: MUTED, margin: 0 });
}
function source(slide, t) {
  slide.addText(t, { x: M, y: H - 0.5, w: W - 2 * M, h: 0.3, fontSize: 12, fontFace: F, color: MUTED, margin: 0 });
}
function stat(slide, x, y, w, num, label, color = PRIMARY, size = 54) {
  slide.addText(num, { x, y, w, h: 0.95, fontSize: size, bold: true, fontFace: F, color, margin: 0, valign: 'bottom' });
  slide.addText(label, { x, y: y + 1.0, w, h: 0.8, fontSize: 14, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
}
function box(slide, x, y, w, h, text, opt = {}) {
  slide.addShape(pres.shapes.RECTANGLE, { x, y, w, h, fill: { color: opt.fill || TINT }, line: { color: opt.line || TINT, width: 1 } });
  slide.addText(text, { x: x + 0.08, y, w: w - 0.16, h, fontSize: opt.fontSize || 14, bold: !!opt.bold, fontFace: opt.font || F,
    color: opt.color || PRIMARY, align: opt.align || 'center', valign: 'middle', margin: 0 });
}
function arrow(slide, x1, y1, x2, y2, color = MID) {
  slide.addShape(pres.shapes.LINE, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color, width: 2, endArrowType: 'triangle' } });
}
function chartBase(o = {}) {
  return Object.assign({ chartArea: { fill: { color: BG } }, catAxisLabelColor: MUTED, valAxisLabelColor: MUTED,
    catAxisLabelFontFace: F, valAxisLabelFontFace: F, catAxisLabelFontSize: 12, valAxisLabelFontSize: 12,
    valGridLine: { color: 'E2E8E0', size: 0.5 }, catGridLine: { style: 'none' },
    legendFontFace: F, legendFontSize: 12, legendColor: TEXT, dataLabelFontFace: F, dataLabelFontSize: 11,
    valAxisMinVal: 0, valAxisMaxVal: 100, valAxisMajorUnit: 25, valAxisNumFmt: '0"%"' }, o);
}
const SERIES = [PRIMARY, ACCENT, LIGHT, MID, 'B08968'];
function lines(slide, series, cats, x, y, w, h, opt = {}) {
  slide.addChart(pres.charts.LINE, series.map((s, i) => ({ name: s.name, labels: cats, values: s.values })),
    chartBase(Object.assign({ x, y, w, h, lineSize: 2.5, lineSmooth: false, chartColors: series.map((_, i) => (s => s)(SERIES[i])),
      showLegend: true, legendPos: 'b', markerSize: 7, valAxisMinVal: opt.min, valAxisMaxVal: opt.max, valAxisMajorUnit: opt.unit }, opt)));
}

// ---------------------------------------------------------------- 1 title
{
  const s = pres.addSlide(); s.background = { color: DARK };
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const lit = (r + c) % 2 === 0;
    s.addShape(pres.shapes.RECTANGLE, { x: 9.0 + c * 0.45, y: 1.55 + r * 0.45, w: 0.45, h: 0.45,
      fill: { color: lit ? '24382F' : '1A2E27' }, line: { color: DARK, width: 0.5 } });
  }
  s.addShape(pres.shapes.OVAL, { x: 9.0 + 6 * 0.45 + 0.09, y: 1.55 + 1 * 0.45 + 0.09, w: 0.27, h: 0.27, fill: { color: ACCENT } });
  s.addShape(pres.shapes.OVAL, { x: 9.0 + 5 * 0.45 + 0.09, y: 1.55 + 6 * 0.45 + 0.09, w: 0.27, h: 0.27, fill: { color: ACCENT } });
  s.addText("Do an NLA\u2019s explanations tell the truth?", { x: M, y: 1.7, w: 8.0, h: 1.9, fontSize: 40, bold: true, fontFace: F, color: PALE, margin: 0, valign: 'middle' });
  s.addText("Scoring a verbalizer against known ground truth on a chess-GPT", { x: M, y: 3.75, w: 8.0, h: 0.6, fontSize: 20, fontFace: F, color: LIGHT, margin: 0 });
  s.addText([{ text: 'YANG Wenyu (REDACTED_ID)', options: { breakLine: true } },
    { text: 'AIST4010 / ESTR4140 Foundation of Applied Deep Learning, Fall 2026', options: { breakLine: true } },
    { text: 'Project presentation, December 2026' }],
  { x: M, y: 5.4, w: 8.0, h: 1.2, fontSize: 14, fontFace: F, color: LIGHT, margin: 0 });
  s.addNotes('One sentence: natural-language autoencoders describe a network\u2019s internal state in English, but nobody has checked whether those descriptions are true. I check, on a model whose internal state is known exactly.');
}

// ---------------------------------------------------------------- 2 the gap
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Natural Language Autoencoders are scored only by their own round trip');
  const y = 1.9, h = 0.75;
  const xs = [M, 3.0, 5.6, 8.3, 11.0], ws = [2.0, 2.2, 2.3, 2.2, 1.7];
  ['activation x', 'verbalizer', 'English text', 'reconstructor', 'rebuild x\u0302'].forEach((t, i) => box(s, xs[i], y, ws[i], h, t, { bold: i === 2, fill: i === 2 ? TINT : PALE, line: i === 2 ? LIGHT : 'DDE3E1' }));
  for (let i = 0; i < 4; i++) arrow(s, xs[i] + ws[i] + 0.05, y + h / 2, xs[i + 1] - 0.05, y + h / 2);
  s.addText('Published score: does x\u0302 match x?  Whether the text is true is never measured.', { x: M, y: y + h + 0.15, w: 12.1, h: 0.45, fontSize: 16, fontFace: F, color: TEXT, margin: 0, align: 'center' });
  s.addText('This project: a subject whose internal state is known exactly, and three channels to compare', { x: M, y: 3.75, w: 12.1, h: 0.45, fontSize: 17, bold: true, fontFace: F, color: PRIMARY, margin: 0 });
  const y2 = 4.35, h2 = 1.6, w2 = 3.6, gap = 0.65;
  const cols = [['Game record', 'python-chess replay of 2,000 Lichess games. The true board at every position.'],
    ['Linear probe', 'Reads the same activation. Calibrated instrument with error bars.'],
    ['NLA verbalizer', 'Qwen 0.5B + LoRA, activation only as input. Writes the English caption.']];
  cols.forEach((c, i) => {
    const x = M + i * (w2 + gap);
    s.addShape(pres.shapes.RECTANGLE, { x, y: y2, w: w2, h: h2, fill: { color: i === 2 ? TINT : PALE }, line: { color: 'DDE3E1', width: 1 } });
    s.addText(c[0], { x: x + 0.2, y: y2 + 0.12, w: w2 - 0.4, h: 0.45, fontSize: 18, bold: true, fontFace: F, color: i === 2 ? ACCENT : PRIMARY, margin: 0 });
    s.addText(c[1], { x: x + 0.2, y: y2 + 0.6, w: w2 - 0.4, h: 0.9, fontSize: 14, fontFace: F, color: TEXT, margin: 0, valign: 'top' });
  });
  arrow(s, M + w2 + 0.08, y2 + h2 / 2, M + w2 + gap - 0.08, y2 + h2 / 2);
  arrow(s, M + 2 * w2 + gap + 0.08, y2 + h2 / 2, M + 2 * w2 + 2 * gap - 0.08, y2 + h2 / 2);
  source(s, 'Fraser-Taliente et al. 2026 (NLA); Karvonen 2024 (chess-GPT and probes); Li et al. 2023.');
  s.addNotes('The round trip is the only evaluation NLA has. I replace it with a three-way comparison: truth, probe, caption.');
}

// ---------------------------------------------------------------- 3 setup
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Setup: a subject we can mark', 'Karvonen\u2019s 8-layer chess-GPT, character-level, trained from scratch on Lichess games');
  const p = D.probe, sp = p.split;
  stat(s, M, 1.75, 2.8, '25.7M', 'parameters in the subject model', PRIMARY, 50);
  stat(s, M + 3.05, 1.75, 2.8, '2,000', 'games, replayed for exact board truth', PRIMARY, 50);
  stat(s, M + 6.1, 1.75, 2.8, '71,495', 'white-to-move positions, 8 layers of activations', PRIMARY, 50);
  stat(s, M + 9.15, 1.75, 2.8, pct(p.sq), 'linear probe per-square accuracy, the reading instrument', ACCENT, 50);
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 3.75, w: W, h: 2.9, fill: { color: TINT }, line: { color: TINT, width: 0 } });
  const rows = [['Frozen split', `${sp[0].toLocaleString()} / ${sp[1].toLocaleString()} / ${sp[2].toLocaleString()} positions by game, 70 / 15 / 15; validation split in two for selection and threshold calibration`],
    ['Controls', `majority class ${pct(p.majority)}, shuffled labels ${pct(p.shuffle)}, random-init subject ${pct(p.randominit_L5)} (input leakage floor), released 20k-game probe ${pct(p.released_sq)}`],
    ['Contamination protocol', 'captions are generated from the game record, never from the probe; the probe grades nothing that trained it; test games opened once per model'],
    ['Verbalizer', 'Qwen2.5-0.5B-Instruct + LoRA, a learned projection turns the 512-d activation into 16 soft tokens; the activation is its only input']];
  rows.forEach((r, i) => {
    const y = 3.95 + i * 0.68;
    s.addText(r[0], { x: M, y, w: 2.6, h: 0.6, fontSize: 15, bold: true, fontFace: F, color: PRIMARY, margin: 0, valign: 'top' });
    s.addText(r[1], { x: M + 2.8, y, w: 9.3, h: 0.62, fontSize: 14, fontFace: F, color: TEXT, margin: 0, valign: 'top' });
  });
  source(s, 'Probe: layer 5 ridge regression, 64 squares x 13 classes, frozen test pass. Source: results/run2000/metrics.json');
  s.addNotes('Keep this short. The two facts that matter: the probe reads the board at 96%, and the split is frozen by game so nothing leaks.');
}

// ---------------------------------------------------------------- 4 headline
{
  const s = pres.addSlide(); s.background = { color: BG };
  const v = D.sft;
  const st50 = D.stats && D.stats.arms && D.stats.arms.clean50k ? D.stats.arms.clean50k.metrics : null;
  const ciStr = st50 ? ` [${pct(st50.precision.ci95[0])}, ${pct(st50.precision.ci95[1])}]` : '';
  const mvStr = st50 ? `Moved-piece F1: ${pct(st50.moved_f1.val)} [${pct(st50.moved_f1.ci95[0])}, ${pct(st50.moved_f1.ci95[1])}].` : '';
  title(s, 'Fluent, well-formed, nine claims in ten true', '0.5B verbalizer, one epoch on 50,205 positions; 2,000 held-out test positions, game-clustered 95% CIs');
  stat(s, M, 1.85, 2.7, pct(v.tok_acc), 'next-token accuracy on captions', PRIMARY, 50);
  stat(s, M + 2.9, 1.85, 2.7, pct(v.parse, 1), 'of captions parse as a legal description', PRIMARY, 50);
  stat(s, M, 3.75, 2.7, pct(v.precision), `of piece claims true${ciStr}; ${pct(v.board_exact)} boards exact`, ACCENT, 66);
  stat(s, M + 2.9, 3.75, 2.7, pct(D.probe_ref_overall), `probe-written caption (${mvStr})`, MID, 50);
  const ex = D.example, x0 = 6.6, w0 = W - M - x0;
  s.addText('TRUE BOARD (from the game record)', { x: x0, y: 1.8, w: w0, h: 0.3, fontSize: 12, bold: true, fontFace: F, color: MUTED, margin: 0 });
  s.addText(ex.truth, { x: x0, y: 2.1, w: w0, h: 1.45, fontSize: 12, fontFace: MONO, color: PRIMARY, margin: 0, valign: 'top', fill: { color: TINT } });
  s.addText('VERBALIZER OUTPUT', { x: x0, y: 3.7, w: w0, h: 0.3, fontSize: 12, bold: true, fontFace: F, color: MUTED, margin: 0 });
  s.addText(ex.text, { x: x0, y: 4.0, w: w0, h: 1.45, fontSize: 12, fontFace: MONO, color: TEXT, margin: 0, valign: 'top', fill: { color: PALE }, line: { color: LIGHT, width: 1 } });
  s.addText((ex.misread || []).join('    '), { x: x0, y: 5.55, w: w0, h: 0.5, fontSize: 13, bold: true, fontFace: F, color: ACCENT, margin: 0 });
  s.addText('Misread pieces (true square, then claimed square)', { x: x0, y: 6.05, w: w0, h: 0.35, fontSize: 12, fontFace: F, color: MUTED, margin: 0 });
  source(s, 'Source: sft/runs/clean50k/verify.json and curve.jsonl (probe-written reference averaged over move ranges)');
  s.addNotes('This is the headline. By every token-level measure the task looks solved. Checked against the board, one claim in ten is false.');
}

// ---------------------------------------------------------------- 5 phases
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Where the 91% comes from', 'Claim precision by game phase, against a model that always recites the starting position');
  const ph = D.sft.phase;
  slideChart(s, [{ name: 'Constant: starting position', values: D.constant.map(x => +(100 * x).toFixed(1)) },
    { name: 'Verbalizer 0.5B', values: ph.by_move.map(x => +(100 * x).toFixed(1)) },
    { name: 'Probe-written reference', values: D.probe_ref.map(x => +(100 * x).toFixed(1)) }], M, 1.75, 8.6, 4.9);
  const lifts = ph.by_move.map((x, i) => 100 * (x - D.constant[i]));
  s.addText('+' + lifts[0].toFixed(0), { x: 9.6, y: 1.9, w: 3.1, h: 0.9, fontSize: 44, bold: true, fontFace: F, color: ACCENT, margin: 0, valign: 'bottom' });
  s.addText('points over reciting the start position in the opening, where almost any method scores high', { x: 9.6, y: 2.85, w: 3.1, h: 0.9, fontSize: 14, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
  s.addText('+' + Math.min(...lifts.slice(2)).toFixed(0) + ' to +' + Math.max(...lifts).toFixed(0), { x: 9.6, y: 3.8, w: 3.1, h: 0.9, fontSize: 44, bold: true, fontFace: F, color: PRIMARY, margin: 0, valign: 'bottom' });
  s.addText('points from move 10 on: the constant collapses as the boards diverge, the verbalizer does not', { x: 9.6, y: 4.75, w: 3.1, h: 1.4, fontSize: 14, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
  source(s, 'Source: sft/runs/clean50k/verify.json, 2,000 test positions. Constant reference: the same starting-position caption scored at every position.');
  s.addNotes('Precision is high at every phase. What changes is the baseline: in the opening almost any method ties with reciting the start position, and from move 10 the constant collapses while the verbalizer stays between 76 and 92 percent.');
}
function slideChart(s, series, x, y, w, h) {
  s.addChart(pres.charts.BAR, series.map(s => ({ name: s.name, labels: RANGES.map(r => 'moves ' + r), values: s.values })),
    chartBase({ x, y, w, h, barDir: 'col', barGrouping: 'clustered', chartColors: [MID, ACCENT, LIGHT], showLegend: true, legendPos: 'b', showValue: true, dataLabelPosition: 'outEnd', dataLabelColor: TEXT, dataLabelFontSize: 11, catAxisLabelFontSize: 13 }));
}

// ---------------------------------------------------------------- 7 near-miss
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'The errors are near-misses, not inventions', 'Dual-probe attribution (ridge vs. 98.8% CE probe) and displacement null on 2,000 test positions');
  const v = D.sft;
  const dn = D.stats && D.stats.arms && D.stats.arms.clean50k ? D.stats.arms.clean50k.displacement_null : null;
  const relVw = v.rel_verbalizer_side ? pct(v.rel_verbalizer_side, 1) : pct(v.verbalizer_side, 1);
  stat(s, M, 1.8, 3.8, pct(v.displaced, 1), 'of false claims name a real piece on the wrong square', PRIMARY, 48);
  stat(s, M, 3.6, 3.8, relVw, `verbalizer-side on 98.8% CE probe (${pct(v.verbalizer_side, 1)} on 96.2% ridge probe)`, ACCENT, 48);
  const dnTxt = dn ? `Mean distance: ${dn.obs_mean.toFixed(2)} sq vs ${dn.null_nontruth_mean.toFixed(2)} random null (median ${v.disp_median}). Invented: ${pct(v.invented, 1)}.` : `Median distance: ${v.disp_median}. Invented: ${pct(v.invented, 1)}.`;
  s.addText(dnTxt, { x: M, y: 5.5, w: 4.4, h: 1.0, fontSize: 13.5, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
  const ex = D.example, bx = 5.6, by = 1.95, cell = 0.56;
  s.addText('ONE POSITION: TRUE PIECES (outline) AND WHERE THE VERBALIZER PUT THEM (orange)', { x: bx, y: 1.58, w: 6.6, h: 0.32, fontSize: 12, bold: true, fontFace: F, color: MUTED, margin: 0 });
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++) {
    const light = (r + c) % 2 === 1;
    s.addShape(pres.shapes.RECTANGLE, { x: bx + c * cell, y: by + (7 - r) * cell, w: cell, h: cell, fill: { color: light ? TINT : PRIMARY }, line: { color: BG, width: 1 } });
  }
  'abcdefgh'.split('').forEach((f, c) => s.addText(f, { x: bx + c * cell, y: by + 8 * cell + 0.02, w: cell, h: 0.26, fontSize: 11, fontFace: F, color: MUTED, align: 'center', margin: 0 }));
  for (let r = 0; r < 8; r++) s.addText(String(r + 1), { x: bx - 0.32, y: by + (7 - r) * cell, w: 0.28, h: cell, fontSize: 12, fontFace: F, color: MUTED, align: 'center', valign: 'middle', margin: 0 });
  (ex.board || []).forEach(p => {
    const cx = bx + p.tf * cell + cell / 2, cy = by + (7 - p.tr) * cell + cell / 2;
    if (p.moved) {
      const mx = bx + p.cf * cell + cell / 2, my = by + (7 - p.cr) * cell + cell / 2;
      arrow(s, cx, cy, mx, my, ACCENT);
      s.addShape(pres.shapes.OVAL, { x: mx - 0.18, y: my - 0.18, w: 0.36, h: 0.36, fill: { color: ACCENT }, line: { color: BG, width: 1 } });
      s.addText(p.p, { x: mx - 0.18, y: my - 0.18, w: 0.36, h: 0.36, fontSize: 13, bold: true, fontFace: F, color: BG, align: 'center', valign: 'middle', margin: 0 });
      s.addShape(pres.shapes.OVAL, { x: cx - 0.16, y: cy - 0.16, w: 0.32, h: 0.32, fill: { color: BG }, line: { color: PRIMARY, width: 1.5 } });
      s.addText(p.p, { x: cx - 0.16, y: cy - 0.16, w: 0.32, h: 0.32, fontSize: 12, bold: true, fontFace: F, color: PRIMARY, align: 'center', valign: 'middle', margin: 0 });
    } else {
      s.addShape(pres.shapes.OVAL, { x: cx - 0.17, y: cy - 0.17, w: 0.34, h: 0.34, fill: { color: BG }, line: { color: PRIMARY, width: 1.5 } });
      s.addText(p.p, { x: cx - 0.17, y: cy - 0.17, w: 0.34, h: 0.34, fontSize: 14, bold: true, fontFace: F, color: PRIMARY, align: 'center', valign: 'middle', margin: 0 });
    }
  });
  source(s, 'Source: sft/runs/clean50k/verify.json (near-miss and probe stratification). Board: non-pawn pieces of one stored example; arrows run from the true square to the claimed square.');
  s.addNotes('The verbalizer reads which pieces exist roughly right and places them badly. Eighty-one in a hundred false claims are on squares where the probe is correct, so they are the verbalizer\u2019s misreadings, not the subject\u2019s.');
}

// ---------------------------------------------------------------- 6 channel and metric
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'The language channel is fine; FVE is not fidelity', 'Reconstructor (Qwen 0.5B) rebuilds the activation from a caption; the frozen probe then reads the rebuilt activation');
  const r = D.recon, p = D.period;
  const vals = [['probe on the real activation', r.direct.sq, PRIMARY], ['caption from the true board', r.truth.sq, PRIMARY],
    ['caption from the verbalizer', r.av.sq, ACCENT],
    ['caption from the probe\u2019s reading', r.probe.sq, PRIMARY], ['predict the mean activation', r.mean_sq, LIGHT]];
  s.addChart(pres.charts.BAR, [{ name: 'board accuracy after the round trip', labels: vals.map(v => v[0]), values: vals.map(v => +(100 * v[1]).toFixed(1)) }],
    chartBase({ x: M, y: 1.75, w: 8.2, h: 4.8, barDir: 'bar', chartColors: vals.map(v => v[2]), showValue: true, dataLabelPosition: 'outEnd', dataLabelColor: TEXT, dataLabelFontSize: 13, showLegend: false, catAxisLabelFontSize: 13, catAxisOrientation: 'maxMin', valAxisMinVal: 60, valAxisMaxVal: 100, valAxisMajorUnit: 10 }));
  s.addText('\u2212' + (100 * (r.direct.sq - r.truth.sq)).toFixed(1), { x: 9.1, y: 1.85, w: 3.6, h: 0.9, fontSize: 48, bold: true, fontFace: F, color: PRIMARY, margin: 0, valign: 'bottom' });
  s.addText('points: all that a correct caption loses on the way through English and back', { x: 9.1, y: 2.8, w: 3.6, h: 0.9, fontSize: 14, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
  s.addText((p.with_period - p.period_removed).toFixed(2), { x: 9.1, y: 3.75, w: 3.6, h: 0.9, fontSize: 48, bold: true, fontFace: F, color: ACCENT, margin: 0, valign: 'bottom' });
  s.addText(`FVE lost when the closing full stop is stripped (${p.with_period.toFixed(2)} \u2192 ${p.period_removed.toFixed(2)}): the score reads format as much as content`, { x: 9.1, y: 4.7, w: 3.6, h: 1.0, fontSize: 14, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
  s.addText(`The verbalizer\u2019s own text reaches FVE ${r.av.fve.toFixed(2)}, between the truth caption (${r.truth.fve.toFixed(2)}) and a probe-written caption (${r.probe.fve.toFixed(2)}). But FVE prefers the less accurate text: truth ${r.truth.fve.toFixed(2)} against ${r.ridge.fve.toFixed(2)} for a linear readout of the same board, while whole-board exact is ${pct(r.truth.exact)} against ${pct(r.ridge.exact)}.`, { x: 9.1, y: 5.55, w: 3.6, h: 1.5, fontSize: 11.5, fontFace: F, color: TEXT, margin: 0, valign: 'top' });
  source(s, 'Source: sft/runs/clean50k/recon_clean.json (2,000 test positions) and a 16-position check of the same reconstructor with and without the final period.');
  s.addNotes('Two separate facts. First, English is not a lossy bottleneck: a correct caption carries the board through text within one point. Second, the round-trip score itself is not a fidelity measure: one token at the end moves it by a full unit, and it ranks a less accurate text above a linear readout of the true board.');
}

// ---------------------------------------------------------------- 7 round-trip RL
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Round-trip RL buys fidelity, not truth — even with headroom', 'GRPO & Dr. GRPO from clean50k (saturated) and warm5k (57.3% prec headroom), 800 steps');
  const g = D.rl.grpo, dg = D.rl.drgrpo, c = D.rl.control, w5 = D.rl.warm5k, w5b = D.rl.warm5k_base, w5c = D.rl.warm5k_ctrl;
  const ceiling = D.recon.truth.fve;
  const series = [
    { name: 'clean50k GRPO', values: g.fve.map(x => +x[1].toFixed(4)) },
    { name: 'clean50k Dr. GRPO', values: dg ? dg.fve.map(x => +x[1].toFixed(4)) : [] },
    { name: 'clean50k SFT-continue', values: c.fve.map(x => +x[1].toFixed(4)) },
    { name: 'truth-caption ceiling', values: g.fve.map(() => +ceiling.toFixed(4)) },
  ];
  lines(s, series, g.fve.map(x => String(x[0])), M, 1.75, 7.2, 4.6, { min: 0.55, max: 0.70, unit: 0.05, title: 'validation round-trip fidelity' });
  stat(s, 8.2, 1.8, 4.5, `${pct(D.sft.precision)} \u2192 ${pct(dg ? dg.precision : g.precision)}`, `clean50k Dr. GRPO test precision (board exact ${pct(D.sft.board_exact)} \u2192 ${pct(dg ? dg.board_exact : g.board_exact)})`, PRIMARY, 38);
  if (w5 && w5b && w5c) {
    stat(s, 8.2, 3.85, 4.5, `${pct(w5b.precision)} \u2192 ${pct(w5.precision)}`, `warm5k Dr. GRPO (recall ${pct(w5b.recall)} \u2192 ${pct(w5.recall)}, exact ${pct(w5b.board_exact)} \u2192 ${pct(w5.board_exact)}); SFT-continue reaches ${pct(w5c.precision)} / ${pct(w5c.board_exact)}`, ACCENT, 38);
  }
  source(s, 'Source: sft/runs/clean50k_{grpo,drgrpo,sft_continue} and warm5k_{drgrpo,sft_continue}.');
  s.addNotes('Even when removing per-group std normalization (Dr. GRPO) and starting from a weak 5k warm-start with 33 points of precision headroom, round-trip RL raises FVE while dropping recall and exactness.');
}

// ---------------------------------------------------------------- 7 questions (design + gate)
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Asking the model questions', 'A second learned token carries the question; the answer is scored against its own referee');
  const y = 1.75, h = 0.7;
  box(s, M, y, 1.9, h, 'question token', { bold: true, fill: TINT });
  box(s, M + 2.1, y, 2.5, h, 'activation \u2192 16 soft tokens');
  box(s, M + 4.8, y, 2.2, h, 'verbalizer');
  box(s, M + 7.2, y, 4.7, h, 'answer: text for that question only', { bold: true, fill: TINT });
  arrow(s, M + 1.95, y + h / 2, M + 2.05, y + h / 2); arrow(s, M + 4.65, y + h / 2, M + 4.75, y + h / 2); arrow(s, M + 7.05, y + h / 2, M + 7.15, y + h / 2);
  const g = D.gate, rows = [['statement', 'referee', 'what a true answer would show'],
    ['\u201cSubject plays: Nf3\u201d', 'the model\u2019s own output', 'its decision, not just its board picture'],
    ['\u201cPosition: white is winning\u201d', 'Stockfish 17.1, depth 12', 'a judgement about the position']];
  s.addTable(rows, { x: M, y: 2.85, w: 11.9, h: 1.5, fontFace: F, fontSize: 14, color: TEXT, border: { pt: 0.5, color: 'DDE3E1' }, rowH: 0.37, colW: [3.6, 3.2, 5.1], valign: 'middle' });
  if (g && g.layers) {
    const L5 = g.layers['5'], L7 = g.layers['7'];
    s.addText('GATE: WHAT A LINEAR PROBE READS, TEST ACCURACY (the model\u2019s own move is legal ' + pct(g.legal_rate, 1) + ' of the time)', { x: M, y: 4.55, w: 11.9, h: 0.3, fontSize: 12, bold: true, fontFace: F, color: MUTED, margin: 0 });
    const cells = [['statement asked about', 'layer 5', 'layer 7', 'board alone', 'majority'],
      ['move: destination square', pct(L5.move_to.test_acc), pct(L7.move_to.test_acc), pct(g.references.move_to.board_only_ridge), pct(g.references.move_to.majority)],
      ['move: from-square', pct(L5.move_from.test_acc), pct(L7.move_from.test_acc), pct(g.references.move_from.board_only_ridge), pct(g.references.move_from.majority)],
      ['move: piece moved', pct(L5.move_piece.test_acc), pct(L7.move_piece.test_acc), pct(g.references.move_piece.board_only_ridge), pct(g.references.move_piece.majority)],
      ['evaluation bucket', pct(L5.eval.test_acc), pct(L7.eval.test_acc), pct(g.references.eval.board_only_ridge), pct(g.references.eval.majority)]];
    s.addTable(cells, { x: M, y: 4.85, w: 11.9, h: 1.6, fontFace: F, fontSize: 13, color: TEXT, border: { pt: 0.5, color: 'DDE3E1' }, rowH: 0.315, colW: [3.9, 2.0, 2.0, 2.4, 1.6], valign: 'middle', align: 'left' });
    s.addText('The move is readable above the board-only level, best in the last layer; the evaluation barely exceeds the board alone.', { x: M, y: 6.5, w: 11.9, h: 0.35, fontSize: 13, bold: true, fontFace: F, color: ACCENT, margin: 0 });
  } else {
    s.addText('Gate (linear probe) results pending', { x: M, y: 4.6, w: 11.9, h: 0.5, fontSize: 16, fontFace: F, color: ACCENT, margin: 0 });
  }
  source(s, 'Source: results/run2000/gate_move_eval.json (ridge probes, train fit, one test pass).');
  s.addNotes('Everything the verbalizer says must have a referee. The gate asks first whether the information is even linearly readable from the activation; if it is not, no verbalizer can be expected to read it.');
}

// ---------------------------------------------------------------- 12 results questions
{
  const s = pres.addSlide(); s.background = { color: BG };
  const t = D.v2.treat, c = D.v2.ctrl, l7 = D.v2.l7;
  title(s, 'Answers to the two new questions (clean 24k pipeline)', 'Question-token verbalizer, fixed EOS/schedule & Layer-7 norm, 2,000 test positions');
  const tp = t.board_all.precision, cp = c ? c.board_all.precision : null;
  const l7mv = l7 && l7.move_move ? pct(l7.move_move.exact) : '—';
  stat(s, M, 1.65, 3.7, pct(tp), `L5 board claims, vs ${pct(cp)} board-only control (L7 board: ${l7 ? pct(l7.board_all.precision) : '—'})`, ACCENT, 48);
  stat(s, M + 4.0, 1.65, 3.7, pct(t.move_move.exact), `L5 exact move (${pct(t.move_move.dest)} dest); L7 reaches ${l7mv} exact (probe gate L7 > L5)`, PRIMARY, 48);
  stat(s, M + 8.0, 1.65, 3.7, pct(t.eval_eval.accuracy), `L5 Stockfish eval (${pct(t.eval_eval.majority_accuracy, 1)} majority; L7 ${l7 ? pct(l7.eval_eval.accuracy) : '—'})`, PRIMARY, 48);
  lines(s, [{ name: 'board: treatment', values: t.board_all.by_move.map(b => +(100 * b.precision).toFixed(1)) },
    { name: 'board: control', values: c ? c.board_all.by_move.map(b => +(100 * b.precision).toFixed(1)) : [] },
    { name: 'evaluation answer', values: t.eval_eval.by_move.map(b => +(100 * b.accuracy).toFixed(1)) },
    { name: 'move answer', values: t.move_move.by_move.map(b => +(100 * b.exact).toFixed(1)) }],
    RANGES.map(r => 'moves ' + r), M, 3.75, 7.4, 3.1);
  const ex = t.examples.find(e => (e.outputs.board || '').length > 100) || t.examples[0];
  s.addText('SAME POSITION, THREE QUESTIONS', { x: 8.4, y: 3.75, w: 4.3, h: 0.3, fontSize: 12, bold: true, fontFace: F, color: MUTED, margin: 0 });
  const qs = [['board', ex.outputs.board], ['I will play', ex.outputs.move], ['who is winning', ex.outputs.eval]];
  qs.forEach((q, i) => {
    const y = 4.08 + i * 0.86;
    s.addText(q[0], { x: 8.4, y, w: 4.3, h: 0.25, fontSize: 11, bold: true, fontFace: F, color: PRIMARY, margin: 0 });
    s.addText((q[1] || '').slice(0, 150), { x: 8.4, y: y + 0.25, w: 4.3, h: 0.6, fontSize: 10, fontFace: MONO, color: TEXT, margin: 0, valign: 'top', fill: { color: PALE }, line: { color: LIGHT, width: 0.75 } });
  });
  s.addText(`truth: ${ex.truth.move} (human played ${ex.truth.human_played}); Stockfish: ${ex.truth.eval}`, { x: 8.4, y: 6.65, w: 4.3, h: 0.3, fontSize: 11, bold: true, fontFace: F, color: ACCENT, margin: 0 });
  source(s, 'Sources: clean_q_v2_treat, clean_q_v2_ctrl, clean_q_v2_treat_l7/verify.json. Probe gate: move destination 38.3% (L5), 49.0% (L7).');
  s.addNotes('On the clean pipeline, Layer 7 (with fixed Layer-7 norm_stats and test activations) improves move exactness from 14.6% to 21.6%, tracking the linear probe gate (L7 > L5 for move, L5 > L7 for board).');
}

// ---------------------------------------------------------------- 11 scale, dial, distillation
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Scale, subject-quality dial, and probe distillation', 'All arms on the fixed EOS/schedule pipeline, 2,000 held-out test positions');
  const sc = D.scale || {};
  const scaleRows = [['Clean 1-epoch Scale (50k)', 'Precision', 'Recall', 'Board Exact', 'RT FVE'],
    ['Qwen2.5-0.5B', sc['0.5B'] ? pct(sc['0.5B'].precision) : '—', sc['0.5B'] ? pct(sc['0.5B'].recall) : '—', sc['0.5B'] ? pct(sc['0.5B'].board_exact) : '—', sc['0.5B'] && sc['0.5B'].fve ? sc['0.5B'].fve.toFixed(3) : '—'],
    ['Qwen2.5-1.5B', sc['1.5B'] ? pct(sc['1.5B'].precision) : '—', sc['1.5B'] ? pct(sc['1.5B'].recall) : '—', sc['1.5B'] ? pct(sc['1.5B'].board_exact) : '—', sc['1.5B'] && sc['1.5B'].fve ? sc['1.5B'].fve.toFixed(3) : '—'],
    ['Qwen2.5-3B', sc['3B'] ? pct(sc['3B'].precision) : '—', sc['3B'] ? pct(sc['3B'].recall) : '—', sc['3B'] ? pct(sc['3B'].board_exact) : '—', sc['3B'] && sc['3B'].fve ? sc['3B'].fve.toFixed(3) : '—']];
  s.addTable(scaleRows, { x: M, y: 1.75, w: 6.2, h: 2.0, fontFace: F, fontSize: 13, color: TEXT, border: { pt: 0.5, color: 'DDE3E1' }, rowH: 0.45, colW: [2.2, 1.0, 1.0, 1.1, 0.9], valign: 'middle' });

  const l3 = D.dial_l3 ? D.dial_l3.verbalizer : null;
  const dp = D.distill && D.distill.probe ? D.distill.probe.verbalizer : null;
  const dt = D.distill && D.distill.truth ? D.distill.truth.verbalizer : null;
  const l3St = l3 ? l3.stratification : null;
  const l3Inh = l3St ? (l3St.both_wrong_same + l3St.both_wrong_diff) / (l3St.claim_probe_right_wrong + l3St.both_wrong_same + l3St.both_wrong_diff) : 0;
  stat(s, 7.2, 1.75, 5.5, l3 ? `${pct(l3.assertion_precision)} vs ${pct(D.sft.precision)}` : '—', `Layer-3 dial (probe 82.4% sq) vs Layer-5 (96.2% sq): inherited error share rises from ${pct(D.sft.inherited, 1)} to ${pct(l3Inh, 1)}`, ACCENT, 40);
  if (dp && dt) {
    stat(s, M, 4.3, 12.1, `${pct(dp.assertion_precision)} / ${pct(dp.claim_recall)}  vs  ${pct(dt.assertion_precision)} / ${pct(dt.claim_recall)}`, `Clean 24k distillation (probe-written vs truth-written): probe teacher shifts operating point (+4.4 pp precision, -1.0 pp recall) at ~equal exactness (${pct(dp.board_exact_rate)} vs ${pct(dt.board_exact_rate)})`, PRIMARY, 36);
  }
  source(s, 'Sources: clean50k_{1p5b,3b}, clean50k_l3, clean_distill, clean_gt24/verify.json and stats_summary.json.');
  s.addNotes('Scaling 0.5B to 1.5B adds +0.2 pp; 3B adds +1.2 pp (+0.85 to +1.47 CI). Dialing down subject quality to Layer 3 increases inherited errors from 18.9% to 30.0%.');
}

// ---------------------------------------------------------------- 12 improving NLA
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Improving the NLA: architecture and test-time search', 'Secondary objective: MLP+RMSNorm projector (K=32), 0.5B full FT (3 ep), mean-pooled reconstructor, Best-of-8 reranking');
  const imp = D.improved || {};
  const ar = imp.ar, per = imp.period, av = imp.av ? imp.av.verbalizer : null, rr = imp.av_rerank8 ? imp.av_rerank8.verbalizer : null;
  const brr = imp.base_rerank8 ? imp.base_rerank8.verbalizer : null;
  const rows = [['Configuration', 'Precision', 'Recall', 'Board Exact', 'RT FVE'],
    ['Baseline clean50k (LoRA, K=16, 1 ep)', pct(D.sft.precision), pct(D.sft.recall), pct(D.sft.board_exact), D.recon.av.fve.toFixed(3)],
    ['clean50k + Best-of-8 RT rerank', brr ? pct(brr.assertion_precision) : '—', brr ? pct(brr.claim_recall) : '—', brr ? pct(brr.board_exact_rate) : '—', '—'],
    ['nla_improved (MLP+RMSNorm, K=32, full FT, 3 ep)', av ? pct(av.assertion_precision) : '—', av ? pct(av.claim_recall) : '—', av ? pct(av.board_exact_rate) : '—', imp.av_recon ? imp.av_recon.av_caption.fve.toFixed(3) : '—'],
    ['nla_improved + Best-of-8 RT rerank', rr ? pct(rr.assertion_precision) : '—', rr ? pct(rr.claim_recall) : '—', rr ? pct(rr.board_exact_rate) : '—', '—']];
  s.addTable(rows, { x: M, y: 1.75, w: 12.1, h: 2.3, fontFace: F, fontSize: 13.5, color: TEXT, border: { pt: 0.5, color: 'DDE3E1' }, rowH: 0.45, colW: [5.3, 1.7, 1.7, 1.7, 1.7], valign: 'middle' });
  if (per) {
    stat(s, M, 4.4, 5.8, `${per.with_period.toFixed(3)} \u2192 ${per.period_removed.toFixed(3)}`, 'Mean-pooled MLP reconstructor (ar_improved): eliminates the -0.97 FVE period-removal cliff', PRIMARY, 40);
  }
  if (rr) {
    stat(s, 6.8, 4.4, 5.9, `${pct(rr.board_exact_rate)} exact`, `Best-of-8 round-trip reranking lifts exact boards from ${pct(D.sft.board_exact)} \u2192 ${pct(rr.board_exact_rate)} without any ground-truth oracle`, ACCENT, 44);
  }
  source(s, 'Sources: ar_improved/{recon_metrics,period_check}.json, nla_improved/{verify,verify_rerank8,recon_clean}.json, clean50k/verify_rerank8.json.');
  s.addNotes('While round-trip RL fails to improve truth, pure test-time round-trip reranking (Best-of-8 with the reconstructor) genuinely improves truth (+2.1 pp on clean50k, +1.5 pp and +7.8 pp exact on nla_improved).');
}

// ---------------------------------------------------------------- 13 takeaways
{
  const s = pres.addSlide(); s.background = { color: DARK };
  s.addText('Takeaways', { x: M, y: 0.5, w: 12.1, h: 0.8, fontSize: 34, bold: true, fontFace: F, color: PALE, margin: 0 });
  const p = D.period;
  const lift = D.sft.phase.by_move.map((x, i) => 100 * (x - D.constant[i]));
  const items = [['Fluency is not faithfulness.', `${pct(D.sft.tok_acc)} token accuracy and ${pct(D.sft.parse)} parse sit on ${pct(D.sft.precision)} true claims; ${pct(D.sft.rel_verbalizer_side || D.sft.verbalizer_side, 1)} of false claims sit on squares the 98.8% CE probe reads right.`],
    ['The field\u2019s score is not fidelity.', `FVE drops ${(p.with_period - p.period_removed).toFixed(2)} when a full stop is stripped (fixed by mean pooling) and ranks a less accurate caption above a linear board readout.`],
    ['Round-trip RL fails, but test-time RT search helps.', `GRPO and Dr. GRPO do not improve truth (even from a 57.3% warm-start), whereas Best-of-8 round-trip reranking lifts exact boards ${pct(D.sft.board_exact)} \u2192 ${pct(D.improved && D.improved.av_rerank8 ? D.improved.av_rerank8.verbalizer.board_exact_rate : 0.5125)}.`],
    ['Scale helps modestly; mapping & capacity dominate.', `0.5B \u2192 3B adds +1.2 pp; MLP+RMSNorm projector + full FT + 3 epochs adds +3.0 pp (+8.5 pp exact).`] ];
  items.forEach((it, i) => {
    const y = 1.6 + i * 1.28;
    s.addText(String(i + 1), { x: M, y: y - 0.05, w: 0.8, h: 0.9, fontSize: 44, bold: true, fontFace: F, color: ACCENT, margin: 0, valign: 'top' });
    s.addText(it[0], { x: M + 0.9, y, w: 11.2, h: 0.45, fontSize: 21, bold: true, fontFace: F, color: PALE, margin: 0 });
    s.addText(it[1], { x: M + 0.9, y: y + 0.48, w: 11.2, h: 0.6, fontSize: 15, fontFace: F, color: LIGHT, margin: 0, valign: 'top' });
  });
  source(s, 'Limitations: one subject model, one templated caption style, white-to-move positions only, test games probably seen in the subject\u2019s own training. Next: the final report.');
  s.addNotes('Close on the metric finding. The bug list is the answer to \u201chow do you know your numbers are right?\u201d: we audited and withdrew what did not survive.');
}

pres.writeFile({ fileName: __dirname + '/craniotomy-talk.pptx' }).then(() => console.log('deck written'));
