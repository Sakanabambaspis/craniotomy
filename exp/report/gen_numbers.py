"""Generate numbers.tex + tables/*.tex from metrics.json.
The report may only contain numbers that pass through here (traceability rule)."""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
RUN = sys.argv[1] if len(sys.argv) > 1 else os.path.join(EXP, 'results', 'run2000')
CTRL = sys.argv[2] if len(sys.argv) > 2 else os.path.join(EXP, 'results', 'run_randominit')
OUT = HERE
os.makedirs(f'{OUT}/tables', exist_ok=True)

m = json.load(open(f'{RUN}/metrics.json'))
mc = None
try:
    mc = json.load(open(f'{CTRL}/metrics.json'))
except FileNotFoundError:
    pass

def pct(x): return f'{100*x:.1f}\\%'

L = m['selected_layer']['layer']
full = m['best_layer_full']
sp = m.get('split_positions') or m['config']['split_positions']

macros = []
def M(name, val):
    macros.append(f'\\newcommand{{\\{name}}}{{{val}}}')

M('nGames', m['config']['n_games'])
M('nPosTotal', m['config']['n_positions'])
for k, v in sp.items(): M('nPos' + k.capitalize().replace('_', ''), f'{v:,}')
M('layerBest', L)
M('sqBest', f"{full['sq']:.4f}")
lc = m['layer_curve'][str(L)]
M('sqBestCi', f"[{lc['sq_ci'][0]:.4f},\\,{lc['sq_ci'][1]:.4f}]")
M('exactBest', f"{full['exact']:.4f}")
M('exactBestCi', f"[{lc['exact_ci'][0]:.4f},\\,{lc['exact_ci'][1]:.4f}]")
M('sqOccBest', f"{full['sq_occupied_only']:.4f}")
M('hammingBest', f"{full['hamming_mean']:.2f}")
M('majorityFloor', f"{m['majority_floor']['sq']:.4f}")
M('shuffleSq', f"{m['shuffle_control']['sq']:.4f}")
if mc:
    bl = mc['selected_layer']['layer']
    M('randinitSq', f"{mc['layer_curve'][str(bl)]['sq']:.4f}")
    M('randinitLayer', bl)
    M('randinitOcc', f"{mc['layer_curve'][str(bl)]['sq_occupied_only']:.4f}")
    M('randinitLzeroSq', f"{mc['layer_curve']['0']['sq']:.4f}")
if 'released_probe_test' in m:
    r = m['released_probe_test']
    M('releasedSq', f"{r['sq']:.4f}")
    M('releasedExact', f"{r['exact']:.4f}")
    M('releasedAgree', f"{r['agreement_with_ours']:.4f}")

# calibration transfer
for ct in ['piece', 'empty']:
    for tgt, label in [('0.99', 'Nn'), ('0.999', 'Nnn')]:
        t = full['calibration_transfer'][ct][f'target_{tgt}']
        if t['precision'] is not None:
            M(f'prec{ct.capitalize()}{label}', pct(t['precision']))
            M(f'cov{ct.capitalize()}{label}', pct(t['coverage']))
            M(f'tau{ct.capitalize()}{label}', f"{t['tau']:.3f}")
        else:
            M(f'prec{ct.capitalize()}{label}', 'n/a')
            M(f'cov{ct.capitalize()}{label}', '0\\%')

tax = m['taxonomy']
M('taxMissing', f"{tax['missing']:,}")
M('taxHallucinated', f"{tax['hallucinated']:,}")
M('taxWrongType', f"{tax['wrong_type_same_color']:,}")
M('taxWrongColor', f"{tax['wrong_color']:,}")
M('taxTotalWrongSq', f"{tax['total_wrong_squares']:,}")
M('nWrongPositions', f"{tax['n_positions_wrong']:,}")
M('nStale', f"{tax['n_stale_one_ply']:,}")

gs = m['surprisal']['groups']
M('surpExactMean', f"{gs['exact']['mean']:.3f}")
M('surpWrongMean', f"{gs['wrong']['mean']:.3f}")
M('surpExactN', f"{gs['exact']['n']:,}")
M('surpWrongN', f"{gs['wrong']['n']:,}")
reg = m['surprisal']['regression']
M('olsExact', f"{reg['coefficients']['exact']:+.3f}")
M('olsExactCi', f"[{reg['ci95']['exact'][0]:+.3f},\\,{reg['ci95']['exact'][1]:+.3f}]")
M('olsMove', f"{reg['coefficients']['move_num']:+.5f}")

open(f'{OUT}/numbers.tex', 'w').write('\n'.join(macros) + '\n')

# ---- tables ----
rows = []
for li in range(8):
    c = m['layer_curve'][str(li)]
    rows.append(f"{li} & {m[f'select_L{li}']['lambda']:g} & {c['sq']:.4f} & "
                f"[{c['sq_ci'][0]:.4f}, {c['sq_ci'][1]:.4f}] & {c['exact']:.4f} & "
                f"{c['sq_occupied_only']:.4f} \\\\")
open(f'{OUT}/tables/layers.tex', 'w').write('\n'.join(rows))

pc = full['per_class']
rows = []
for k, v in pc.items():
    prec = f"{v['precision']:.3f}" if v['precision'] is not None else '--'
    rows.append(f"{k} & {v['n_truth']:,} & {v['recall']:.3f} & {prec} \\\\")
open(f'{OUT}/tables/perclass.tex', 'w').write('\n'.join(rows))

rows = []
for k, v in m['strata'].items():
    rows.append(f"{k.replace(':', ' ')} & {v['n']:,} & {v['sq']:.4f} & {v['exact']:.4f} \\\\")
open(f'{OUT}/tables/strata.tex', 'w').write('\n'.join(rows))

# example boards as verbatim (\end{verbatim} must sit alone on its line)
ex = []
for e in m['examples']:
    ex.append('\\subsubsection*{Example: %s (move %d, Hamming %d)}' % (e['kind'].replace('_', ' '), e['move_num'], e['hamming']))
    ex.append('\\begin{footnotesize}')
    ex.append('\\begin{verbatim}\n' + e['truth'] + '\n\\end{verbatim}')
    ex.append('\\begin{verbatim}\n' + e['probe'] + '\n\\end{verbatim}')
    ex.append('\\end{footnotesize}')
open(f'{OUT}/tables/examples.tex', 'w').write('\n'.join(ex) + '\n')

print('wrote', f'{OUT}/numbers.tex', 'and tables/')
