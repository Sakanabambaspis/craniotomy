"""Figures for the mid-report. Reads metrics.json files only (never raw test data),
so no test-set pass can happen here."""
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXP_DIR, RESULTS_DIR

RUN = sys.argv[1] if len(sys.argv) > 1 else str(RESULTS_DIR / 'run2000')
CTRL = sys.argv[2] if len(sys.argv) > 2 else str(RESULTS_DIR / 'run_randominit')
OUT = sys.argv[3] if len(sys.argv) > 3 else str(EXP_DIR / 'report' / 'figs')

import os
os.makedirs(OUT, exist_ok=True)
m = json.load(open(f'{RUN}/metrics.json'))
try:
    mc = json.load(open(f'{CTRL}/metrics.json'))
except FileNotFoundError:
    mc = None

plt.rcParams.update({'font.size': 9, 'figure.dpi': 150})

# (a) layer curve
fig, ax = plt.subplots(figsize=(4.2, 3.0))
Ls = sorted(int(k) for k in m['layer_curve'].keys())
sq = [m['layer_curve'][str(L)]['sq'] for L in Ls]
sq_lo = [m['layer_curve'][str(L)]['sq_ci'][0] for L in Ls]
sq_hi = [m['layer_curve'][str(L)]['sq_ci'][1] for L in Ls]
ex = [m['layer_curve'][str(L)]['exact'] for L in Ls]
ex_lo = [m['layer_curve'][str(L)]['exact_ci'][0] for L in Ls]
ex_hi = [m['layer_curve'][str(L)]['exact_ci'][1] for L in Ls]
ax.fill_between(Ls, sq_lo, sq_hi, alpha=0.2, color='C0')
ax.plot(Ls, sq, 'o-', color='C0', label='per-square accuracy')
ax.fill_between(Ls, ex_lo, ex_hi, alpha=0.2, color='C1')
ax.plot(Ls, ex, 's-', color='C1', label='exact-board match')
if mc:
    sqc = [mc['layer_curve'][str(L)]['sq'] for L in Ls]
    ax.plot(Ls, sqc, 'v--', color='C2', label='random-init control')
ax.axhline(m['majority_floor']['sq'], ls=':', color='gray', label='majority-class floor')
ax.axhline(m['shuffle_control']['sq'], ls='-.', color='red', alpha=0.7, label='shuffled-label control')
if 'released_probe_test' in m:
    ax.plot([5], [m['released_probe_test']['sq']], '*', ms=14, color='C3',
            label='released probe (L5, 20k games)')
ax.set_xlabel('layer (resid_post)'); ax.set_ylabel('accuracy')
ax.set_ylim(0.5, 1.02); ax.set_xticks(Ls)
ax.legend(fontsize=6, loc='lower left', ncol=2, framealpha=0.9)
ax.set_title('Board decodability by layer (test games)', fontsize=9)
fig.tight_layout(); fig.savefig(f'{OUT}/layer_curve.pdf'); plt.close(fig)

# (b) per-square heatmap (best layer)
grid = np.array(m['best_layer_full']['per_square_grid']).reshape(8, 8)
fig, ax = plt.subplots(figsize=(3.0, 3.0))
im = ax.imshow(grid, cmap='RdYlGn', vmin=0.5, vmax=1.0)
ax.set_xticks(range(8)); ax.set_xticklabels('abcdefgh')
ax.set_yticks(range(7, -1, -1)); ax.set_yticklabels('12345678')
for r in range(8):
    for c in range(8):
        ax.text(c, r, f'{grid[r, c]:.2f}', ha='center', va='center', fontsize=5.5)
ax.set_title(f"per-square accuracy, layer {m['selected_layer']['layer']}", fontsize=9)
fig.colorbar(im, fraction=0.046)
fig.tight_layout(); fig.savefig(f'{OUT}/heatmap.pdf'); plt.close(fig)

# (c) reliability diagram + operating points
fig, ax = plt.subplots(figsize=(3.4, 3.0))
for key, color, lbl in [('reliability_val_tau', 'C0', 'val-tau (calibration source)'),
                        ('reliability_test', 'C3', 'test (transfer)')]:
    bins = m['best_layer_full'][key] if key == 'reliability_test' else m[key]
    x = [b['mean_conf'] for b in bins]; y = [b['accuracy'] for b in bins]
    n = [b['n'] for b in bins]
    s = [max(6, 60 * nn / max(n)) for nn in n]
    ax.scatter(x, y, s=s, color=color, alpha=0.7, label=lbl)
ax.plot([0, 1], [0, 1], 'k--', lw=0.6)
for ct, color in [('piece', 'C2'), ('empty', 'C4')]:
    tr = m['best_layer_full']['calibration_transfer'][ct]['target_0.99']
    if tr['precision'] is not None:
        ax.plot([tr['tau']], [tr['precision']], 'x', color=color, ms=7,
                label=f"{ct}@99%: cov {tr['coverage']:.0%}")
ax.set_xlabel('probe confidence'); ax.set_ylabel('empirical accuracy')
ax.legend(fontsize=6); ax.set_title('Reliability of probe confidence', fontsize=9)
fig.tight_layout(); fig.savefig(f'{OUT}/reliability.pdf'); plt.close(fig)

# (d) surprisal groups
fig, ax = plt.subplots(figsize=(3.4, 2.6))
gs = m['surprisal']['groups']
names = [k for k in ['exact', 'wrong', 'stale'] if k in gs]
means = [gs[k]['mean'] for k in names]
cis = [gs[k]['mean_ci'] for k in names]
err = [[max(0, mm - lo) for mm, (lo, hi) in zip(means, cis)],
       [max(0, hi - mm) for mm, (lo, hi) in zip(means, cis)]]
ax.bar(range(len(names)), means, yerr=err, capsize=3,
       color=['C0', 'C1', 'C2'][:len(names)], alpha=0.8)
ax.set_xticks(range(len(names)))
ax.set_xticklabels([f"{k}\n(n={gs[k]['n']:,})" for k in names])
ax.set_ylabel('surprisal of actual move (nats/char)')
coef = m['surprisal']['regression']['coefficients']['exact']
ci = m['surprisal']['regression']['ci95']['exact']
ax.set_title(f"exact vs wrong, OLS coef {coef:+.3f}\nCI [{ci[0]:+.3f}, {ci[1]:+.3f}]", fontsize=8)
fig.tight_layout(); fig.savefig(f'{OUT}/surprisal.pdf'); plt.close(fig)

print('figures written to', OUT)
