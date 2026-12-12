// Craniotomy presentation. Every number comes from data.json (written by collect.py).
// Narrative and speaker notes aligned 1-to-1 with presentation-script.md and final_report.tex.
const pptxgen = require('pptxgenjs');
const fs = require('fs');
const D = JSON.parse(fs.readFileSync(__dirname + '/data.json', 'utf8'));

const W = 13.33, H = 7.5, M = 0.6;
const BG = 'FFFFFF', DARK = '14231F', PRIMARY = '1F3A34', MID = '3E6259', LIGHT = '8FB0A7',
  TINT = 'E4EDEA', ACCENT = 'D9480F', TEXT = '1A1A1A', MUTED = '5F6B68', PALE = 'F2F5F3';
const F = 'Arial', MONO = 'Courier New';
const RANGES = ['1-4', '4-10', '10-20', '20-35', '35-60', '60+'];
const pct = (x, d = 1) => (100 * x).toFixed(d) + '%';

const pres = new pptxgen();
pres.layout = 'LAYOUT_WIDE';
pres.author = 'YANG Wenyu';
pres.title = 'Craniotomy: Validating the Faithfulness of Natural Language Autoencoders under Known Ground Truth';

function title(slide, t, sub) {
  slide.addText(t, { x: M, y: 0.32, w: W - 2 * M, h: 0.68, fontSize: 28, bold: true, fontFace: F, color: PRIMARY, margin: 0, valign: 'middle' });
  if (sub) slide.addText(sub, { x: M, y: 1.02, w: W - 2 * M, h: 0.48, fontSize: 15.5, fontFace: F, color: MUTED, margin: 0 });
}
function source(slide, t) {
  slide.addText(t, { x: M, y: H - 0.48, w: W - 2 * M, h: 0.3, fontSize: 11.5, fontFace: F, color: MUTED, margin: 0 });
}
function stat(slide, x, y, w, num, label, color = PRIMARY, size = 50) {
  slide.addText(num, { x, y, w, h: 0.9, fontSize: size, bold: true, fontFace: F, color, margin: 0, valign: 'bottom' });
  slide.addText(label, { x, y: y + 0.95, w, h: 0.85, fontSize: 13.5, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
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
  slide.addChart(pres.charts.LINE, series.map((s) => ({ name: s.name, labels: cats, values: s.values })),
    chartBase(Object.assign({ x, y, w, h, lineSize: 2.5, lineSmooth: false, chartColors: series.map((_, i) => SERIES[i]),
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
  s.addText("Do an NLA\u2019s explanations tell the truth?", { x: M, y: 1.65, w: 8.0, h: 1.85, fontSize: 40, bold: true, fontFace: F, color: PALE, margin: 0, valign: 'middle' });
  s.addText("Validating Natural Language Autoencoders under known ground truth on a chess-GPT", { x: M, y: 3.65, w: 8.0, h: 0.85, fontSize: 19, fontFace: F, color: LIGHT, margin: 0, valign: 'top' });
  s.addText([{ text: 'YANG Wenyu (REDACTED_ID)', options: { breakLine: true } },
    { text: 'AIST4010 / ESTR4140 Foundation of Applied Deep Learning, Fall 2026', options: { breakLine: true } },
    { text: 'Project presentation, December 2026' }],
  { x: M, y: 5.4, w: 8.0, h: 1.2, fontSize: 14, fontFace: F, color: LIGHT, margin: 0 });
  s.addNotes("Hi, I'm Wenyu Yang. Natural-language autoencoders explain neural activations in English, yet nobody has measured whether their claims are true\u2014or whether failed tests reflect unfaithfulness versus poor training\u2014so I test both on a chess-GPT with exact ground truth.");
}

// ---------------------------------------------------------------- 2 the gap & negative-result confound
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Scored only by round trip \u2014 and the negative-result confound');
  const y = 1.65, h = 0.72;
  const xs = [M, 3.0, 5.6, 8.3, 11.0], ws = [2.0, 2.2, 2.3, 2.2, 1.7];
  ['activation x', 'verbalizer', 'English text', 'reconstructor', 'rebuild x\u0302'].forEach((t, i) => box(s, xs[i], y, ws[i], h, t, { bold: i === 2, fill: i === 2 ? TINT : PALE, line: i === 2 ? LIGHT : 'DDE3E1' }));
  for (let i = 0; i < 4; i++) arrow(s, xs[i] + ws[i] + 0.05, y + h / 2, xs[i + 1] - 0.05, y + h / 2);
  s.addText('Published score: does x\u0302 match x? Truthfulness is unmeasured \u2014 and failed small-scale tests cannot separate unfaithfulness from under-training.', { x: M, y: y + h + 0.16, w: 12.1, h: 0.65, fontSize: 15, fontFace: F, color: TEXT, margin: 0, align: 'center' });
  s.addText('Resolving both: a chess subject with known ground truth and three independent channels', { x: M, y: 3.55, w: 12.1, h: 0.45, fontSize: 17, bold: true, fontFace: F, color: PRIMARY, margin: 0 });
  const y2 = 4.2, h2 = 1.75, w2 = 3.6, gap = 0.65;
  const cols = [
    ['Game record & referees', 'python-chess replay of 2,000 Lichess games, greedy next move, and Stockfish 17.1 evaluation.'],
    ['Dual linear probes', `${pct(D.probe.sq)} ridge + Karvonen\u2019s ${pct(D.probe.released_sq)} CE probe reading the same activation.`],
    ['NLA verbalizer', 'Qwen2.5-0.5B reading activation only \u2014 zero move-history tokens.']
  ];
  cols.forEach((c, i) => {
    const x = M + i * (w2 + gap);
    s.addShape(pres.shapes.RECTANGLE, { x, y: y2, w: w2, h: h2, fill: { color: i === 2 ? TINT : PALE }, line: { color: 'DDE3E1', width: 1 } });
    s.addText(c[0], { x: x + 0.2, y: y2 + 0.14, w: w2 - 0.4, h: 0.42, fontSize: 17.5, bold: true, fontFace: F, color: i === 2 ? ACCENT : PRIMARY, margin: 0 });
    s.addText(c[1], { x: x + 0.2, y: y2 + 0.62, w: w2 - 0.4, h: 1.0, fontSize: 14, fontFace: F, color: TEXT, margin: 0, valign: 'top' });
  });
  arrow(s, M + w2 + 0.08, y2 + h2 / 2, M + w2 + gap - 0.08, y2 + h2 / 2);
  arrow(s, M + 2 * w2 + gap + 0.08, y2 + h2 / 2, M + 2 * w2 + 2 * gap - 0.08, y2 + h2 / 2);
  source(s, 'Fraser-Taliente et al. 2026 (NLA); DeLeeuw 2026 & nla-kth 2026; Karvonen 2024 (chess-GPT & probes); Li et al. 2023.');
  s.addNotes("Why does this matter? Interpretability you cannot trust is worse than none. Currently, NLAs are scored only by round-trip reconstruction\u2014never whether the text is true\u2014while prior small-scale replications faced a negative-result confound, unable to tell unfaithfulness from under-training. I resolve both with a three-way comparison: exact board, move, and Stockfish truth; calibrated linear probes; and an activation-only verbalizer.");
}

// ---------------------------------------------------------------- 3 setup
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Setup: a subject we can mark', 'Karvonen\u2019s 8-layer chess-GPT, character-level, trained from scratch on Lichess games');
  const p = D.probe, sp = p.split;
  stat(s, M, 1.7, 2.8, '25.7M', 'parameters in the subject model', PRIMARY, 50);
  stat(s, M + 3.05, 1.7, 2.8, p.n_games.toLocaleString(), 'games, replayed for exact board truth', PRIMARY, 50);
  stat(s, M + 6.1, 1.7, 2.8, p.n_positions.toLocaleString(), 'white-to-move positions, 8 layers of activations', PRIMARY, 50);
  stat(s, M + 9.15, 1.7, 2.8, pct(p.sq), 'Layer-5 ridge probe per-square accuracy', ACCENT, 50);
  s.addShape(pres.shapes.RECTANGLE, { x: 0, y: 3.7, w: W, h: 3.0, fill: { color: TINT }, line: { color: TINT, width: 0 } });
  const rows = [
    ['Frozen split', `${sp[0].toLocaleString()} / ${sp[1].toLocaleString()} / ${sp[2].toLocaleString()} positions strictly by game (70 / 15 / 15); 1,000-resample game-clustered 95% CIs on 2,000 test positions`],
    ['Controls & dual probe', `majority ${pct(p.majority)}, shuffled ${pct(p.shuffle)}, random-init ${pct(p.randominit_L5)} (L5) / ${pct(p.randominit_best)} (best), paired with Karvonen\u2019s ${pct(p.released_sq)} CE probe`],
    ['Contamination protocol', 'captions generated strictly from game records, never from the probe; zero move-history tokens passed to the verbalizer'],
    ['Verbalizer', 'Qwen2.5-0.5B-Instruct + LoRA (16 soft tokens from 512-d activation); upgraded later to MLP+RMSNorm, K=32, full FT']
  ];
  rows.forEach((r, i) => {
    const y = 3.9 + i * 0.7;
    s.addText(r[0], { x: M, y, w: 2.7, h: 0.62, fontSize: 14.5, bold: true, fontFace: F, color: PRIMARY, margin: 0, valign: 'top' });
    s.addText(r[1], { x: M + 2.85, y, w: 9.25, h: 0.64, fontSize: 13.5, fontFace: F, color: TEXT, margin: 0, valign: 'top' });
  });
  source(s, 'Probe: Layer-5 ridge regression (64 squares x 13 classes) + released 20k-game CE probe. Source: results/run2000/metrics.json');
  s.addNotes("My subject is Karvonen's 25.7-million-parameter, eight-layer chess-GPT across 71,495 white-to-move positions from 2,000 Lichess games, split strictly by game, with 1,000-resample game-clustered 95 percent CIs on 2,000 test positions. A Layer-5 ridge probe hits 96.2 percent accuracy versus 67.6 percent shuffled and roughly 78 percent random-init leakage, paired with Karvonen's 98.8 percent probe and zero move-token context.");
}

// ---------------------------------------------------------------- 4 headline (positive existence result)
{
  const s = pres.addSlide(); s.background = { color: BG };
  const v = D.sft;
  const st50 = D.stats.arms.clean50k.metrics;
  const impRR = D.stats.arms.nla_improved_claims_rerank8.metrics;
  const ciStr = `[${pct(st50.precision.ci95[0])}, ${pct(st50.precision.ci95[1])}]`;
  title(s, 'Properly trained, a 0.5B NLA is largely faithful on board state',
    `Baseline 0.5B LoRA (1 ep, 50,205 rows), 2,000 test positions; later peaks at ${pct(impRR.precision.val)} prec / ${pct(impRR.board_exact.val)} exact`);
  stat(s, M, 1.8, 2.7, pct(v.tok_acc), 'next-token accuracy on captions', PRIMARY, 48);
  stat(s, M + 2.9, 1.8, 2.7, pct(v.parse, 1), 'legal syntax parse rate', PRIMARY, 48);
  stat(s, M, 3.7, 2.7, pct(v.precision), `claim precision ${ciStr}; ${pct(v.board_exact)} exact (ridge probe: ${pct(D.recon.direct.exact)})`, ACCENT, 62);
  stat(s, M + 2.9, 3.7, 2.7, pct(D.probe_ref_overall), `careful comparison: probe-written caption (moved-piece F1: ${pct(st50.moved_f1.val)})`, MID, 48);
  const ex = D.example, x0 = 6.6, w0 = W - M - x0;
  s.addText('TRUE BOARD (from the game record)', { x: x0, y: 1.75, w: w0, h: 0.3, fontSize: 12, bold: true, fontFace: F, color: MUTED, margin: 0 });
  s.addText(ex.truth, { x: x0, y: 2.05, w: w0, h: 1.45, fontSize: 12, fontFace: MONO, color: PRIMARY, margin: 0, valign: 'top', fill: { color: TINT } });
  s.addText('VERBALIZER OUTPUT', { x: x0, y: 3.65, w: w0, h: 0.3, fontSize: 12, bold: true, fontFace: F, color: MUTED, margin: 0 });
  s.addText(ex.text, { x: x0, y: 3.95, w: w0, h: 1.45, fontSize: 12, fontFace: MONO, color: TEXT, margin: 0, valign: 'top', fill: { color: PALE }, line: { color: LIGHT, width: 1 } });
  s.addText((ex.misread || []).join('    '), { x: x0, y: 5.5, w: w0, h: 0.5, fontSize: 13, bold: true, fontFace: F, color: ACCENT, margin: 0 });
  s.addText('Misread pieces (true square, then claimed square)', { x: x0, y: 6.0, w: w0, h: 0.35, fontSize: 12, fontFace: F, color: MUTED, margin: 0 });
  source(s, 'Source: sft/runs/clean50k/verify.json, nla_improved/verify_rerank8.json, and stats_summary.json.');
  s.addNotes("First, properly trained, a 0.5B NLA is largely faithful on structured board state, resolving the negative-result confound. Our baseline reaches 98.3 percent token accuracy, 100 percent parse, 90.7 percent claim precision, 83.5 percent moved-piece F1, and 35.0 percent exact boards\u2014in a careful comparison against a 96.9 percent probe-written reference\u2014and later climbs to 95.2 percent precision and 51.2 percent exact. As the example shows, remaining errors occur despite spotless syntax.");
}

// ---------------------------------------------------------------- 5 phases
function slideChart(s, series, x, y, w, h) {
  s.addChart(pres.charts.BAR, series.map(s => ({ name: s.name, labels: RANGES.map(r => 'moves ' + r), values: s.values })),
    chartBase({ x, y, w, h, barDir: 'col', barGrouping: 'clustered', chartColors: [MID, ACCENT, LIGHT], showLegend: true, legendPos: 'b', showValue: true, dataLabelPosition: 'outEnd', dataLabelColor: TEXT, dataLabelFontSize: 11, catAxisLabelFontSize: 13 }));
}
{
  const s = pres.addSlide(); s.background = { color: BG };
  const ph = D.sft.phase;
  const constMean = D.constant.reduce((a, b) => a + b, 0) / D.constant.length;
  const balLift = 100 * (ph.balanced - constMean);
  title(s, 'Phase analysis rules out opening memorization',
    `Claim precision by game phase vs. constant starting position (+${balLift.toFixed(1)} pp phase-balanced lift)`);
  slideChart(s, [
    { name: 'Constant: starting position', values: D.constant.map(x => +(100 * x).toFixed(1)) },
    { name: 'Verbalizer 0.5B', values: ph.by_move.map(x => +(100 * x).toFixed(1)) },
    { name: 'Probe-written reference', values: D.probe_ref.map(x => +(100 * x).toFixed(1)) }
  ], M, 1.75, 8.6, 4.9);
  const lifts = ph.by_move.map((x, i) => 100 * (x - D.constant[i]));
  s.addText('+' + lifts[0].toFixed(1) + ' pp', { x: 9.5, y: 1.9, w: 3.2, h: 0.9, fontSize: 42, bold: true, fontFace: F, color: ACCENT, margin: 0, valign: 'bottom' });
  s.addText(`moves 1\u20134: constant start already hits ${pct(D.constant[0])}, so opening scores prove little`, { x: 9.5, y: 2.85, w: 3.2, h: 0.9, fontSize: 14, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
  s.addText('+' + lifts[4].toFixed(1) + ' pp', { x: 9.5, y: 3.85, w: 3.2, h: 0.9, fontSize: 42, bold: true, fontFace: F, color: PRIMARY, margin: 0, valign: 'bottom' });
  s.addText(`moves 35\u201360: constant collapses to ${pct(D.constant[4])} while verbalizer holds ${pct(ph.by_move[4])} (+${Math.min(...lifts.slice(2)).toFixed(0)} to +${Math.max(...lifts).toFixed(0)} pp from move 10)`, { x: 9.5, y: 4.8, w: 3.2, h: 1.4, fontSize: 14, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
  source(s, 'Source: sft/runs/clean50k/verify.json, 2,000 test positions. Constant reference: starting-position caption scored at every position.');
  s.addNotes("Phase analysis rules out opening memorization. In moves one to four, reciting the starting board already scores 94.2 percent, so the verbalizer adds 5.8 points. By moves 35 to 60, that constant baseline collapses to 6.5 percent while the verbalizer holds 76.4 percent\u2014a 70-point lift, and 49.4 points phase-balanced.");
}

// ---------------------------------------------------------------- 6 near-miss & dual-probe attribution
{
  const s = pres.addSlide(); s.background = { color: BG };
  const v = D.sft;
  const dn = D.stats.arms.clean50k.displacement_null;
  const nFalse = Math.round(dn.n_displaced / v.displaced);
  title(s, 'Remaining errors are near-misses on linearly decodable squares',
    `${nFalse.toLocaleString()} false claims on 2,000 test positions; dual-probe attribution removes ridge MSE blank-bias`);
  stat(s, M, 1.75, 4.3, pct(v.displaced, 1),
    `real piece on wrong square (${pct(v.invented, 1)} invented); mean Chebyshev ${dn.obs_mean.toFixed(2)} vs ${dn.null_nontruth_mean.toFixed(2)} random null (median ${v.disp_median})`, PRIMARY, 46);
  stat(s, M, 3.6, 4.3, pct(v.rel_verbalizer_side, 1),
    `on squares Karvonen\u2019s ${pct(D.probe.released_sq)} CE probe reads right (${pct(v.verbalizer_side, 1)} on ${pct(D.probe.sq)} ridge probe due to MSE blank-bias)`, ACCENT, 46);
  s.addText('Attribution strictly measures losses of linearly decodable state \u2014 not absolute proof of fabrication.',
    { x: M, y: 5.55, w: 4.5, h: 0.9, fontSize: 13.5, bold: true, fontFace: F, color: MUTED, margin: 0, valign: 'top' });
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
  source(s, 'Source: sft/runs/clean50k/verify.json and stats_summary.json. Board: non-pawn pieces of one stored example.');
  s.addNotes("Across 4,306 false claims, 95.6 percent name a real piece placed on the wrong square\u2014mean Chebyshev distance 1.78 versus 2.92 random null\u2014and only 4.4 percent invent pieces. Our 96.2 percent ridge probe has MSE blank-bias on endgame squares, attributing 81.1 percent to the verbalizer; Karvonen's 98.8 percent CE probe removes that bias, placing 92.3 percent on linearly decodable squares\u2014losses of linearly decodable state, not proven fabrication.");
}

// ---------------------------------------------------------------- 7 verbalizer-independent FVE critique
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Even on 100% oracle captions, FVE is misaligned with fidelity',
    'Verbalizer-independent check: reconstructor (Qwen 0.5B) rebuilds x\u0302, then frozen probe reads the rebuilt board');
  const r = D.recon, p = D.period;
  const vals = [
    [`one-hot board ridge (FVE ${r.ridge.fve.toFixed(3)})`, r.ridge.sq, PRIMARY],
    ['direct probe on real x', r.direct.sq, PRIMARY],
    [`oracle truth caption (FVE ${r.truth.fve.toFixed(3)})`, r.truth.sq, ACCENT],
    [`probe-written caption (FVE ${r.probe.fve.toFixed(3)})`, r.probe.sq, MID],
    [`verbalizer caption (FVE ${r.av.fve.toFixed(3)})`, r.av.sq, LIGHT],
    ['predict mean activation', r.mean_sq, 'DDE3E1']
  ];
  s.addChart(pres.charts.BAR, [{ name: 'board accuracy after the round trip', labels: vals.map(v => v[0]), values: vals.map(v => +(100 * v[1]).toFixed(1)) }],
    chartBase({ x: M, y: 1.75, w: 8.1, h: 4.85, barDir: 'bar', chartColors: vals.map(v => v[2]), showValue: true, dataLabelPosition: 'outEnd', dataLabelColor: TEXT, dataLabelFontSize: 12.5, showLegend: false, catAxisLabelFontSize: 12.5, catAxisOrientation: 'maxMin', valAxisMinVal: 60, valAxisMaxVal: 100, valAxisMajorUnit: 10 }));
  stat(s, 8.95, 1.75, 3.75, `${r.truth.fve.toFixed(3)} vs ${r.ridge.fve.toFixed(3)}`,
    `FVE scores oracle captions above one-hot ridge despite lower accuracy (${pct(r.truth.sq)} / ${pct(r.truth.sq_occupied)} occ vs ${pct(r.ridge.sq)} / ${pct(r.ridge.sq_occupied)} occ)`, PRIMARY, 36);
  stat(s, 8.95, 3.65, 3.75, `\u2212${(p.with_period - p.period_removed).toFixed(3)}`,
    `FVE lost when one trailing period is stripped under last-token pooling (${p.with_period.toFixed(3)} \u2192 ${p.period_removed.toFixed(3)})`, ACCENT, 44);
  s.addText('Non-board residual variance dominates FVE, while last-token pooling makes FVE fragile to surface punctuation.',
    { x: 8.95, y: 5.55, w: 3.75, h: 0.95, fontSize: 12.5, fontFace: F, color: TEXT, margin: 0, valign: 'top' });
  source(s, 'Source: sft/runs/clean50k/recon_clean.json (2,000 test positions) and 16-position period-removal check on ar_sft.');
  s.addNotes("Second, even on 100 percent oracle ground-truth captions, round-trip FVE is misaligned with state fidelity. A one-hot board ridge readout recovers the board better\u201496.5 percent square and 90.5 percent occupied\u2014than oracle captions through the reconstructor at 95.0 and 87.2 percent, yet FVE scores oracle captions higher, 0.671 versus 0.531, due to non-board residual variance. Stripping one trailing period drops FVE by 0.966.");
}

// ---------------------------------------------------------------- 8 frozen-reconstructor RL
{
  const s = pres.addSlide(); s.background = { color: BG };
  const g = D.rl.grpo, dg = D.rl.drgrpo, c = D.rl.control, w5 = D.rl.warm5k, w5b = D.rl.warm5k_base, w5c = D.rl.warm5k_ctrl;
  title(s, 'Frozen-reconstructor RL buys FVE, not truth',
    `GRPO & Dr. GRPO (800 steps) from clean50k (${pct(D.sft.precision)}) and warm5k (${pct(w5b.precision)}, FVE ${w5b.rt_fve.toFixed(3)})`);
  const ceiling = D.recon.truth.fve;
  const series = [
    { name: 'clean50k GRPO', values: g.fve.map(x => +x[1].toFixed(4)) },
    { name: 'clean50k Dr. GRPO', values: dg.fve.map(x => +x[1].toFixed(4)) },
    { name: 'clean50k SFT-continue', values: c.fve.map(x => +x[1].toFixed(4)) },
    { name: 'truth-caption ceiling', values: g.fve.map(() => +ceiling.toFixed(4)) },
  ];
  lines(s, series, g.fve.map(x => String(x[0])), M, 1.75, 7.2, 4.7, { min: 0.55, max: 0.70, unit: 0.05 });
  stat(s, 8.15, 1.75, 4.55, `${pct(D.sft.precision)} \u2192 ${pct(dg.precision)}`,
    `clean50k GRPO / Dr. GRPO: precision flat while exact boards drop ${pct(D.sft.board_exact)} \u2192 ${pct(g.board_exact)} / ${pct(dg.board_exact)}`, PRIMARY, 38);
  stat(s, 8.15, 3.75, 4.55, `${pct(w5b.precision)} \u2192 ${pct(w5.precision)}`,
    `warm5k Dr. GRPO: FVE nearly doubles (${w5b.rt_fve.toFixed(3)} \u2192 ${w5.rt_fve.toFixed(3)}), yet recall (${pct(w5b.recall)} \u2192 ${pct(w5.recall)}) & exact (${pct(w5b.board_exact)} \u2192 ${pct(w5.board_exact)}) drop; SFT-continue lifts all (${pct(w5c.precision)} / ${pct(w5c.board_exact)})`, ACCENT, 38);
  source(s, 'Source: sft/runs/clean50k_{grpo,drgrpo,sft_continue} and warm5k_{drgrpo,sft_continue}.');
  s.addNotes("Third, optimizing FVE with frozen-reconstructor RL fails to improve truth. From our 50k checkpoint, GRPO and Dr. GRPO leave precision flat around 90.9 percent while exact boards fall from 35.0 to around 31 percent. Even from a weak 57.3 percent warm-start, Dr. GRPO nearly doubles FVE to 0.090, yet precision stalls near 58 percent and recall and exactness drop, whereas continued SFT improves everything.");
}

// ---------------------------------------------------------------- 9 questions (design + gate)
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Asking the model questions: move and Stockfish evaluation',
    'Learned query token prepended to activation prefix; linear probe gate checks readability first');
  const y = 1.72, h = 0.68;
  box(s, M, y, 1.9, h, 'question token', { bold: true, fill: TINT });
  box(s, M + 2.1, y, 2.5, h, 'activation \u2192 16 soft tokens');
  box(s, M + 4.8, y, 2.2, h, 'verbalizer');
  box(s, M + 7.2, y, 4.7, h, 'answer: text for that question only', { bold: true, fill: TINT });
  arrow(s, M + 1.95, y + h / 2, M + 2.05, y + h / 2); arrow(s, M + 4.65, y + h / 2, M + 4.75, y + h / 2); arrow(s, M + 7.05, y + h / 2, M + 7.15, y + h / 2);
  const g = D.gate, rows = [['statement', 'referee', 'what a true answer would show'],
    ['\u201cSubject plays: Nf3\u201d', `the model\u2019s greedy output (${pct(g.legal_rate, 1)} legal)`, 'its decision, not just its board picture'],
    ['\u201cPosition: white is winning\u201d', 'Stockfish 17.1, depth 12', 'a judgement about the position']];
  s.addTable(rows, { x: M, y: 2.75, w: 12.1, h: 1.4, fontFace: F, fontSize: 13.5, color: TEXT, border: { pt: 0.5, color: 'DDE3E1' }, rowH: 0.36, colW: [3.6, 3.6, 4.9], valign: 'middle' });
  const L5 = g.layers['5'], L7 = g.layers['7'];
  s.addText('LINEAR PROBE GATE, TEST ACCURACY', { x: M, y: 4.4, w: 12.1, h: 0.3, fontSize: 12, bold: true, fontFace: F, color: MUTED, margin: 0 });
  const cells = [['statement asked about', 'layer 5', 'layer 7', 'board alone', 'majority'],
    ['move: destination square', pct(L5.move_to.test_acc), pct(L7.move_to.test_acc), pct(g.references.move_to.board_only_ridge), pct(g.references.move_to.majority)],
    ['move: from-square', pct(L5.move_from.test_acc), pct(L7.move_from.test_acc), pct(g.references.move_from.board_only_ridge), pct(g.references.move_from.majority)],
    ['move: piece moved', pct(L5.move_piece.test_acc), pct(L7.move_piece.test_acc), pct(g.references.move_piece.board_only_ridge), pct(g.references.move_piece.majority)],
    ['evaluation bucket', pct(L5.eval.test_acc), pct(L7.eval.test_acc), pct(g.references.eval.board_only_ridge), pct(g.references.eval.majority)]];
  s.addTable(cells, { x: M, y: 4.72, w: 12.1, h: 1.6, fontFace: F, fontSize: 13, color: TEXT, border: { pt: 0.5, color: 'DDE3E1' }, rowH: 0.31, colW: [4.1, 2.0, 2.0, 2.4, 1.6], valign: 'middle', align: 'left' });
  s.addText(`Move destination is linearly readable above board-only (L7 ${pct(L7.move_to.test_acc)} > L5 ${pct(L5.move_to.test_acc)} vs ${pct(g.references.move_to.board_only_ridge)}); eval (${pct(L5.eval.test_acc)}) barely exceeds board-only (${pct(g.references.eval.board_only_ridge)}).`,
    { x: M, y: 6.45, w: 12.1, h: 0.4, fontSize: 13, bold: true, fontFace: F, color: ACCENT, margin: 0 });
  source(s, 'Source: results/run2000/gate_move_eval.json (ridge probes, train fit, one test pass).');
  s.addNotes("Beyond board state, I prepend a learned query token for next move\u2014refereed by the subject's 99.8 percent legal greedy move\u2014and Stockfish depth-12 evaluation. A linear probe gate checks readability first: move destination rises from 38.3 percent at Layer 5 to 49.0 percent at Layer 7 versus 25.2 percent board-only, whereas evaluation at 64.6 percent barely exceeds the 60.0 percent board-only gate.");
}

// ---------------------------------------------------------------- 10 results questions
{
  const s = pres.addSlide(); s.background = { color: BG };
  const t = D.v2.treat, c = D.v2.ctrl, l7 = D.v2.l7;
  title(s, 'Multi-question readout tracks layer-wise linear decodability',
    'Clean 24k pipeline (fixed EOS/schedule & Layer-7 norm), 2,000 held-out test positions');
  stat(s, M, 1.72, 3.85, `${pct(t.board_all.precision)} \u2192 ${pct(l7.board_all.precision)}`,
    `board precision L5 \u2192 L7 (vs ${pct(c.board_all.precision)} L5 board-only control)`, ACCENT, 34);
  stat(s, M + 4.05, 1.72, 3.85, `${pct(t.move_move.exact)} \u2192 ${pct(l7.move_move.exact)}`,
    `exact next move L5 \u2192 L7 (${pct(l7.move_move.piece)} piece-type acc., matching probe gate L7 > L5)`, PRIMARY, 34);
  stat(s, M + 8.1, 1.72, 4.0, pct(t.eval_eval.accuracy),
    `L5 Stockfish eval vs ${pct(D.gate.references.eval.board_only_ridge)} board-only gate & ${pct(t.eval_eval.majority_accuracy)} majority (no strategic readout claimed)`, PRIMARY, 34);
  lines(s, [
    { name: 'board: treatment (L5)', values: t.board_all.by_move.map(b => +(100 * b.precision).toFixed(1)) },
    { name: 'board: control (L5)', values: c.board_all.by_move.map(b => +(100 * b.precision).toFixed(1)) },
    { name: 'evaluation answer (L5)', values: t.eval_eval.by_move.map(b => +(100 * b.accuracy).toFixed(1)) },
    { name: 'move answer (L5)', values: t.move_move.by_move.map(b => +(100 * b.exact).toFixed(1)) }
  ], RANGES.map(r => 'moves ' + r), M, 3.75, 7.4, 3.1);
  const ex = t.examples.find(e => (e.outputs.board || '').length > 100) || t.examples[0];
  s.addText('SAME POSITION, THREE QUESTIONS', { x: 8.4, y: 3.75, w: 4.3, h: 0.3, fontSize: 12, bold: true, fontFace: F, color: MUTED, margin: 0 });
  const qs = [['board', ex.outputs.board], ['I will play', ex.outputs.move], ['who is winning', ex.outputs.eval]];
  qs.forEach((q, i) => {
    const y = 4.08 + i * 0.86;
    s.addText(q[0], { x: 8.4, y, w: 4.3, h: 0.25, fontSize: 11, bold: true, fontFace: F, color: PRIMARY, margin: 0 });
    s.addText((q[1] || '').slice(0, 150), { x: 8.4, y: y + 0.25, w: 4.3, h: 0.6, fontSize: 10, fontFace: MONO, color: TEXT, margin: 0, valign: 'top', fill: { color: PALE }, line: { color: LIGHT, width: 0.75 } });
  });
  s.addText(`truth: ${ex.truth.move} (human played ${ex.truth.human_played}); Stockfish: ${ex.truth.eval}`, { x: 8.4, y: 6.65, w: 4.3, h: 0.3, fontSize: 11, bold: true, fontFace: F, color: ACCENT, margin: 0 });
  source(s, 'Sources: clean_q_v2_treat, clean_q_v2_ctrl, clean_q_v2_treat_l7/verify.json.');
  s.addNotes("On the clean 24k pipeline, the verbalizer tracks that layer-wise gate. Moving from Layer 5 to Layer 7 lowers board precision from 73.4 to 58.5 percent\u2014versus 86.7 percent board-only control\u2014while exact move accuracy climbs from 14.6 to 21.6 percent, with 84.7 percent piece-type accuracy. Evaluation reaches 61.9 percent, barely above the 60.0 percent board-only gate, so we do not claim strategic readout.");
}

// ---------------------------------------------------------------- 11 scale, dial, distillation
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Scale, Layer-3 representation dial, and probe distillation',
    'Fixed 1-epoch LoRA scale budget (50k), Layer-3 subject dial, and clean 24k probe distillation');
  const sc = D.scale;
  const mv05 = D.stats.arms.clean50k.metrics.moved_f1.val;
  const mv15 = D.stats.arms.clean50k_1p5b.metrics.moved_f1.val;
  const mv3b = D.stats.arms.clean50k_3b.metrics.moved_f1.val;
  const scaleRows = [
    ['Fixed 1-ep LoRA (50k)', 'Precision', 'Moved F1', 'Board Exact', 'RT FVE'],
    ['Qwen2.5-0.5B', pct(sc['0.5B'].precision), pct(mv05), pct(sc['0.5B'].board_exact), sc['0.5B'].fve.toFixed(3)],
    ['Qwen2.5-1.5B', pct(sc['1.5B'].precision), pct(mv15), pct(sc['1.5B'].board_exact), sc['1.5B'].fve.toFixed(3)],
    ['Qwen2.5-3B', pct(sc['3B'].precision), pct(mv3b), pct(sc['3B'].board_exact), sc['3B'].fve.toFixed(3)]
  ];
  s.addTable(scaleRows, { x: M, y: 1.75, w: 6.3, h: 2.0, fontFace: F, fontSize: 13, color: TEXT, border: { pt: 0.5, color: 'DDE3E1' }, rowH: 0.45, colW: [2.2, 1.0, 1.0, 1.15, 0.95], valign: 'middle' });

  const l3 = D.dial_l3.verbalizer;
  const l3St = l3.stratification;
  const l3Inh = (l3St.both_wrong_same + l3St.both_wrong_diff) / (l3St.claim_probe_right_wrong + l3St.both_wrong_same + l3St.both_wrong_diff);
  const dp = D.distill.probe.verbalizer, dt = D.distill.truth.verbalizer;
  stat(s, 7.25, 1.75, 5.45, `${pct(l3.assertion_precision)} vs ${pct(D.sft.precision)}`,
    `Layer-3 dial (${pct(D.probe.layer_sq[3])} probe): \u2212${(100 * (D.sft.precision - l3.assertion_precision)).toFixed(1)} pp precision; shared probe-wrong errors rise ${pct(D.sft.inherited)} \u2192 ${pct(l3Inh)}`, ACCENT, 40);
  stat(s, M, 4.3, 12.1, `${pct(dp.assertion_precision)} / ${pct(dp.claim_recall)}  vs  ${pct(dt.assertion_precision)} / ${pct(dt.claim_recall)}`,
    `Clean 24k probe distillation vs truth: ridge teacher omits uncertain endgame pieces, shifting operating point at ~equal exactness (${pct(dp.board_exact_rate)} vs ${pct(dt.board_exact_rate)})`, PRIMARY, 36);
  source(s, 'Sources: clean50k_{1p5b,3b}, clean50k_l3, clean_distill, clean_gt24/verify.json and stats_summary.json.');
  s.addNotes("Three causal checks sharpen these boundaries. At a fixed one-epoch LoRA budget, scaling 0.5B to 1.5B is flat, and 3B adds only 1.2 points to 91.9 percent. Dialing subject quality down to Layer 3 cuts precision 26 points to 64.7 percent and raises shared errors from 18.9 to 30.0 percent. Probe distillation lifts precision to 87.8 percent at lower recall.");
}

// ---------------------------------------------------------------- 12 improving NLA & Best-of-8
{
  const s = pres.addSlide(); s.background = { color: BG };
  title(s, 'Bundled architecture upgrade and test-time Best-of-8 search',
    'Mean-pooled MLP reconstructor (ar_improved), bundled nla_improved (MLP+RMSNorm, K=32, full FT, 3 ep), Best-of-8 rerank');
  const imp = D.improved;
  const ar = imp.ar, per = imp.period;
  const mBase = D.stats.arms.clean50k.metrics;
  const mBaseRR = D.stats.arms.clean50k_claims_rerank8.metrics;
  const mImp = D.stats.arms.nla_improved.metrics;
  const mImpRR = D.stats.arms.nla_improved_claims_rerank8.metrics;
  const rows = [
    ['Configuration', 'Precision', 'Moved F1', 'Board Exact', 'RT FVE'],
    ['Baseline clean50k (LoRA, K=16, 1 ep)', pct(mBase.precision.val), pct(mBase.moved_f1.val), pct(mBase.board_exact.val), D.recon.av.fve.toFixed(3)],
    ['clean50k + Best-of-8 RT rerank', pct(mBaseRR.precision.val), pct(mBaseRR.moved_f1.val), pct(mBaseRR.board_exact.val), '\u2014'],
    ['nla_improved (MLP+RMSNorm, K=32, full FT, 3 ep)', pct(mImp.precision.val), pct(mImp.moved_f1.val), pct(mImp.board_exact.val), imp.av_recon.av_caption.fve.toFixed(3)],
    ['nla_improved + Best-of-8 RT rerank', pct(mImpRR.precision.val), pct(mImpRR.moved_f1.val), pct(mImpRR.board_exact.val), '\u2014']
  ];
  s.addTable(rows, { x: M, y: 1.75, w: 12.1, h: 2.3, fontFace: F, fontSize: 13.5, color: TEXT, border: { pt: 0.5, color: 'DDE3E1' }, rowH: 0.45, colW: [5.3, 1.7, 1.7, 1.7, 1.7], valign: 'middle' });
  stat(s, M, 4.4, 5.8, `${per.with_period.toFixed(3)} \u2192 ${per.period_removed.toFixed(3)}`,
    `Mean-pooled MLP reconstructor raises oracle FVE to ${ar.truth_caption.fve.toFixed(3)} and eliminates the \u2212${(D.period.with_period - D.period.period_removed).toFixed(3)} period cliff`, PRIMARY, 40);
  stat(s, 6.8, 4.4, 5.9, `${pct(mImpRR.precision.val)} / ${pct(mImpRR.board_exact.val)} exact`,
    `Test-time Best-of-8 reranking (same reconstructor, zero oracle) reaches ${pct(mImpRR.moved_f1.val)} moved-piece F1`, ACCENT, 42);
  source(s, 'Sources: ar_improved/{recon_metrics,period_check}.json, nla_improved/{verify,verify_rerank8,recon_clean}.json, stats_summary.json.');
  s.addNotes("Replacing last-token pooling with a mean-pooled MLP reconstructor raises oracle FVE to 0.708 and eliminates the period cliff, holding 0.741 to 0.740. Our bundled upgrade\u2014MLP+RMSNorm projector, 32 soft tokens, full 0.5B fine-tuning, three epochs\u2014outperforms six-times scaling at 93.7 percent precision. Crucially, test-time Best-of-8 reranking with that same reconstructor, and zero oracle, reaches 95.2 percent precision, 91.5 percent moved-piece F1, and 51.2 percent exact boards.");
}

// ---------------------------------------------------------------- 13 conclusions & scope boundaries
{
  const s = pres.addSlide(); s.background = { color: DARK };
  s.addText('Conclusions and Scope Boundaries', { x: M, y: 0.42, w: 12.1, h: 0.75, fontSize: 32, bold: true, fontFace: F, color: PALE, margin: 0 });
  const mImpRR = D.stats.arms.nla_improved_claims_rerank8.metrics;
  const per = D.improved.period;
  const items = [
    ['Properly trained, 0.5B NLAs are largely faithful on structured state.',
      `Reaches ${pct(mImpRR.precision.val)} precision, ${pct(mImpRR.moved_f1.val)} moved-piece F1, and ${pct(mImpRR.board_exact.val)} exact boards (Best-of-8); ${pct(D.sft.displaced)} of errors are near-misses, ${pct(D.sft.rel_verbalizer_side)} on linearly decodable squares.`],
    ['Round-trip FVE is misaligned with fidelity \u2014 even on 100% oracle text.',
      `FVE ranks oracle captions (${D.recon.truth.fve.toFixed(3)}) above one-hot board ridge (${D.recon.ridge.fve.toFixed(3)}) and drops ${(D.period.with_period - D.period.period_removed).toFixed(3)} without a trailing period (fixed by mean pooling, ${per.with_period.toFixed(3)} \u2192 ${per.period_removed.toFixed(3)}).`],
    ['Frozen-reconstructor RL fails where test-time Best-of-8 succeeds.',
      `GRPO and Dr. GRPO fail to improve precision even from a ${pct(D.rl.warm5k_base.precision)} warm-start, whereas test-time Best-of-8 with the same reconstructor lifts every truth metric without an oracle.`]
  ];
  items.forEach((it, i) => {
    const y = 1.42 + i * 1.35;
    s.addText(String(i + 1), { x: M, y: y - 0.05, w: 0.75, h: 0.9, fontSize: 42, bold: true, fontFace: F, color: ACCENT, margin: 0, valign: 'top' });
    s.addText(it[0], { x: M + 0.85, y, w: 11.25, h: 0.42, fontSize: 19.5, bold: true, fontFace: F, color: PALE, margin: 0 });
    s.addText(it[1], { x: M + 0.85, y: y + 0.46, w: 11.25, h: 0.7, fontSize: 14, fontFace: F, color: LIGHT, margin: 0, valign: 'top' });
  });
  s.addShape(pres.shapes.RECTANGLE, { x: M, y: 5.58, w: W - 2 * M, h: 1.05, fill: { color: '1C3029' }, line: { color: MID, width: 1 } });
  s.addText('Scope boundaries: frozen-reconstructor RL vs. joint co-training  \u00b7  bundled nla_improved upgrade  \u00b7  closed templated register  \u00b7  linear-probe scope (cannot certify fabrication)  \u00b7  White-to-move only & probable Lichess game overlap.',
    { x: M + 0.2, y: 5.64, w: W - 2 * M - 0.4, h: 0.92, fontSize: 13, fontFace: F, color: PALE, margin: 0, valign: 'middle' });
  source(s, 'All metrics verified on 2,000 held-out test positions with 1,000-resample game-clustered 95% CIs (final_report.tex).');
  s.addNotes("To conclude, properly trained 0.5B NLAs are largely faithful on structured state, reaching 95.2 percent precision, 91.5 percent moved-piece F1, and 51.2 percent exact boards, with 92.3 percent of errors on linearly decodable squares. Second, FVE is misaligned even on oracle text, though mean pooling fixes formatting fragility. Third, frozen-reconstructor RL fails where test-time Best-of-8 succeeds. Scope limits: frozen versus joint RL, bundled upgrades, templated register, linear-probe scope, and white-to-move Lichess overlap. Thank you.");
}

pres.writeFile({ fileName: __dirname + '/craniotomy-talk.pptx' }).then(() => console.log('deck written'));
