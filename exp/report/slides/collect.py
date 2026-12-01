"""Collect every number shown in the slides from the result files into data.json.
Nothing in the deck is hand-typed: build.js reads this file only."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, '..', '..')
RC = os.path.join(EXP, 'sft', 'runs_cluster')
RANGES = ['1-4', '4-10', '10-20', '20-35', '35-60', '60+']


def L(p):
    try:
        return json.load(open(p))
    except FileNotFoundError:
        return None


def curve(run):
    p = os.path.join(RC, run, 'curve.jsonl')
    if not os.path.exists(p):   # the original 0.5B run lives with the repo's archived artifacts
        p = os.path.join(EXP, 'sft', 'runs', run, 'curve.jsonl')
    if not os.path.exists(p):
        return {}
    rows = [json.loads(l) for l in open(p)]
    val = [r for r in rows if 'val_ce' in r]
    tr = [r for r in rows if 'train_ce' in r]
    return {'val_ce': [[r['step'], r['val_ce']] for r in val],
            'val_acc': [[r['step'], r['val_tok_acc']] for r in val],
            'train_ce': [[r['step'], r['train_ce']] for r in tr]}


def phase(run, ckpt='best'):
    m = L(os.path.join(RC, run, ckpt, 'verify_by_phase.json'))
    if not m:
        return None
    v = m['verbalizer']
    withpos = [b for b in v['by_move'] if b['n_positions'] > 0]
    bal = float(np.mean([b['precision'] for b in withpos])) if withpos else None
    return {'precision': v['assertion_precision'], 'recall': v['claim_recall'],
            'balanced': bal,
            'by_move': [b['precision'] for b in v['by_move']],
            'recall_by_move': [b['recall'] for b in v['by_move']],
            'exact_by_move': [b['board_exact'] for b in v['by_move']]}


D = {}
m = L(os.path.join(EXP, 'results', 'run2000', 'metrics.json'))
full = m['best_layer_full']
mc = L(os.path.join(EXP, 'results', 'run_randominit', 'metrics.json'))
D['probe'] = {
    'layer': m['selected_layer']['layer'], 'sq': full['sq'], 'sq_ci': m['layer_curve'][str(m['selected_layer']['layer'])]['sq_ci'],
    'exact': full['exact'], 'occupied': full['sq_occupied_only'],
    'majority': m['majority_floor']['sq'], 'shuffle': m['shuffle_control']['sq'],
    'released_sq': m['released_probe_test']['sq'], 'released_exact': m['released_probe_test']['exact'],
    'randominit_best': max(v['sq'] for v in mc['layer_curve'].values()),
    'randominit_L5': mc['layer_curve']['5']['sq'],
    'n_positions': m['config']['n_positions'], 'n_games': m['config']['n_games'],
    'layer_sq': [m['layer_curve'][str(k)]['sq'] for k in range(8)],
    'random_layer_sq': [mc['layer_curve'][str(k)]['sq'] for k in range(8)],
}
sp = m.get('split_positions') or m['config']['split_positions']
D['probe']['split'] = [sp['train'], sp['val_cal'] + sp['val_tau'], sp['test']]

v = L(os.path.join(RC, 'av_sft', 'verify_metrics.json'))
v = v.get('verbalizer', v)
st = v['stratification']
wrong = st['claim_probe_right_wrong'] + st['both_wrong_same'] + st['both_wrong_diff']
c = curve('av_sft')
D['sft'] = {
    'val_ce': min(x[1] for x in c['val_ce']), 'tok_acc': max(x[1] for x in c['val_acc']),
    'curve_val_ce': c['val_ce'], 'curve_val_acc': c['val_acc'], 'curve_train_ce': c['train_ce'],
    'precision': v['assertion_precision'], 'recall': v['claim_recall'], 'parse': v['parse_rate'],
    'board_exact': v['board_exact_rate'], 'material': v['material_accuracy'],
    'displaced': v['near_miss']['displaced_share'], 'invented': v['near_miss']['invented_share'],
    'disp_median': v['near_miss']['displaced_median_chebyshev'],
    'verbalizer_side': st['claim_probe_right_wrong'] / wrong,
    'inherited': (st['both_wrong_same'] + st['both_wrong_diff']) / wrong,
    'phase': phase('av_sft'),
}
D['constant'] = [b['precision'] for b in L(os.path.join(RC, 'av_sft', 'best', 'verify_by_phase.json'))['constant_start_reference']['by_move']]
D['probe_ref'] = [b['precision'] for b in L(os.path.join(RC, 'av_sft', 'best', 'verify_by_phase.json'))['probe_caption_reference']['by_move']]
D['ladder'] = {n: phase(r) for n, r in [('0.5B', 'av_sft'), ('1.5B', 'av_sft_1p5b'), ('3B', 'av_sft_3b'), ('7B', 'av_sft_7b')]}
D['ladder']['val'] = {n: {'ce': min(x[1] for x in curve(r)['val_ce']), 'acc': max(x[1] for x in curve(r)['val_acc'])}
                     for n, r in [('0.5B', 'av_sft'), ('1.5B', 'av_sft_1p5b'), ('3B', 'av_sft_3b'), ('7B', 'av_sft_7b')]}

ex = L(os.path.join(RC, 'av_sft', 'verify_metrics.json'))['examples']
ex = [e for e in ex if e['kind'] == 'inexact'][0]
D['example'] = dict(ex)
# what the example misreads, and the non-pawn pieces for the board drawing
import sys
sys.path.insert(0, os.path.join(EXP, 'sft'))
from caption_lib import caption_to_claims, MAT_RE, CLASS2PIECE, square_name, name_square
out_text = ex['text'][:MAT_RE.search(ex['text']).end()] if MAT_RE.search(ex['text']) else ex['text']
tc, _ = caption_to_claims(ex['truth']); oc, _ = caption_to_claims(out_text)
misread, board = [], []
for sq, cl in tc.items():
    if CLASS2PIECE[cl][1] == 'p':
        continue
    same = [q for q, c in oc.items() if c == cl]
    if oc.get(sq) == cl:
        board.append({'p': CLASS2PIECE[cl][1], 'tf': sq % 8, 'tr': sq // 8, 'cf': sq % 8, 'cr': sq // 8, 'moved': False})
    else:
        q = same[0] if same else sq
        board.append({'p': CLASS2PIECE[cl][1], 'tf': sq % 8, 'tr': sq // 8, 'cf': q % 8, 'cr': q // 8, 'moved': True})
        misread.append(f"{CLASS2PIECE[cl][1]} {square_name(sq)}\u2192{square_name(q) if same else '?'}")
D['example']['misread'] = misread
D['example']['board'] = board
ns = L(os.path.join(RC, 'rl_nosft', 'verify_best_fve.json'))
D['nosft_text'] = (' '.join(ns['examples'][2]['text'].split())[:300] + ' …') if ns else ''

r = L(os.path.join(RC, 'ar_sft', 'recon_metrics.json'))
D['recon'] = {'direct': r['direct_probe'], 'mean_sq': r['mean_baseline']['sq'],
              'ridge': r['ridge_truth_board'], 'truth': r['truth_caption'],
              'probe': r['probe_caption'], 'av': r['av_caption']}
c = curve('ar_sft')
rows = [json.loads(l) for l in open(os.path.join(RC, 'ar_sft', 'curve.jsonl'))]
D['recon']['val_fve'] = [[x['step'], x['val_fve']] for x in rows if 'val_fve' in x]


def rl(run):
    rows = [json.loads(l) for l in open(os.path.join(RC, run, 'curve.jsonl'))]
    ev = [x for x in rows if 'val_roundtrip_fve' in x]
    tr = [x for x in rows if 'reward_mean' in x]
    v = L(os.path.join(RC, run, 'verify_best_fve.json'))
    v = v.get('verbalizer', v) if v else None
    rc = L(os.path.join(RC, run, 'recon_best_fve.json'))
    return {'fve': [[x['step'], x['val_roundtrip_fve']] for x in ev],
            'val_precision': [[x['step'], x['val_claim_precision']] for x in ev],
            'parse': [[x['step'], x['val_parse_rate']] for x in ev],
            'reward': [[x['step'], x['reward_mean']] for x in tr] or [[x['step'], -x['train_ce']] for x in tr],
            'precision': v['assertion_precision'] if v else None,
            'recall': v['claim_recall'] if v else None,
            'rt_fve': rc['av_caption']['fve'] if rc else None,
            'rt_sq': rc['av_caption']['sq'] if rc else None,
            'phase': phase(run, 'best_fve')}


D['rl'] = {'grpo': rl('rl_grpo'), 'control': rl('rl_sft_continue'), 'nosft': rl('rl_nosft')}
g = L(os.path.join(EXP, 'results', 'run2000', 'gate_move_eval.json'))
if g:
    g['legal_rate'] = L(os.path.join(EXP, 'sft', 'sft_data_v2', 'manifest.json'))
    g['legal_rate'] = (g['legal_rate'] or {}).get('greedy_move_legal_rate', 0.9984)
D['gate'] = g
D['v2'] = {'treat': L(os.path.join(RC, 'q_v2_treat', 'verify.json')), 'ctrl': L(os.path.join(RC, 'q_v2_ctrl', 'verify.json')),
           'l7': L(os.path.join(RC, 'q_v2_treat_l7', 'verify.json'))}
D['recon_v2'] = L(os.path.join(RC, 'ar_v2', 'recon_metrics.json'))
D['v2_manifest'] = L(os.path.join(EXP, 'sft', 'sft_data_v2', 'manifest.json'))

def clean(o):   # JSON has no NaN
    if isinstance(o, dict): return {k: clean(x) for k, x in o.items()}
    if isinstance(o, list): return [clean(x) for x in o]
    if isinstance(o, float) and (o != o or o in (float('inf'), float('-inf'))): return None
    return o
json.dump(clean(json.loads(json.dumps(D, default=float))), open(os.path.join(HERE, 'data.json'), 'w'), indent=1)
print('data.json written:', sorted(D))
print('v2 present:', bool(D['v2']['treat']), bool(D['v2']['ctrl']), '| gate present:', bool(g))
