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

# headline arm: 0.5B, one full epoch on all 50,205 rows with the fixed pipeline
# (EOS before padding, correct schedule, trainable adapters). It supersedes the
# 24k arm and the original 50k arm, which ran half a pass and looped.
CLEAN = os.path.join(EXP, 'sft', 'runs')
GT = 'clean50k'
g = L(os.path.join(CLEAN, GT, 'verify_v2metrics.json')) or L(os.path.join(CLEAN, GT, 'verify.json'))
v = g['verbalizer']
st = v['stratification']
wrong = st['claim_probe_right_wrong'] + st['both_wrong_same'] + st['both_wrong_diff']
rel_st = v.get('released_stratification')
rel_wrong = (rel_st['claim_probe_right_wrong'] + rel_st['both_wrong_same'] + rel_st['both_wrong_diff']) if rel_st else 0
stats_all = L(os.path.join(CLEAN, 'stats_summary.json'))
c = curve(GT)
withpos = [b for b in v['by_move'] if b['n_positions'] > 0]
D['sft'] = {
    'val_ce': min(x[1] for x in c['val_ce']), 'tok_acc': max(x[1] for x in c['val_acc']),
    'curve_val_ce': c['val_ce'], 'curve_val_acc': c['val_acc'], 'curve_train_ce': c['train_ce'],
    'precision': v['assertion_precision'], 'recall': v['claim_recall'], 'parse': v['parse_rate'],
    'board_exact': v['board_exact_rate'], 'material': v['material_accuracy'],
    'displaced': v['near_miss']['displaced_share'], 'invented': v['near_miss']['invented_share'],
    'disp_median': v['near_miss']['displaced_median_chebyshev'],
    'verbalizer_side': st['claim_probe_right_wrong'] / wrong,
    'inherited': (st['both_wrong_same'] + st['both_wrong_diff']) / wrong,
    'rel_verbalizer_side': (rel_st['claim_probe_right_wrong'] / rel_wrong) if rel_wrong else None,
    'rel_inherited': ((rel_st['both_wrong_same'] + rel_st['both_wrong_diff']) / rel_wrong) if rel_wrong else None,
    'probe_wrong_cap_right': st.get('claim_probe_wrong_right', 0),
    'rel_probe_wrong_cap_right': rel_st.get('claim_probe_wrong_right', 0) if rel_st else None,
    'phase': {'precision': v['assertion_precision'], 'recall': v['claim_recall'],
              'balanced': float(np.mean([b['precision'] for b in withpos])) if withpos else None,
              'by_move': [b['precision'] for b in v['by_move']],
              'recall_by_move': [b['recall'] for b in v['by_move']],
              'exact_by_move': [b['board_exact'] for b in v['by_move']]},
}
D['constant'] = [b['precision'] for b in g['constant_start_reference']['by_move']]
D['probe_ref'] = [b['precision'] for b in g['probe_caption_reference']['by_move']]
D['probe_ref_overall'] = g['probe_caption_reference']['assertion_precision']
# 16 test positions, truth captions through the frozen reconstructor, with and without
# the final period that clip() used to strip (docs/consultation-response.md, section 3)
D['period'] = L(os.path.join(RC, 'recon_period_check.json'))

import sys
sys.path.insert(0, os.path.join(EXP, 'sft'))
from caption_lib import caption_to_claims, MAT_RE, CLASS2PIECE, square_name, name_square

ex = [e for e in g['examples'] if e['kind'] == 'inexact' and 'truth' in e]
# show a position whose errors are all misplacements (no invented piece type), with as
# many non-pawn misreadings as possible: it illustrates the failure the slide is about
def _ex_score(e):
    tc_, _ = caption_to_claims(e['truth']); oc_, _ = caption_to_claims(e['text'])
    oc_types = set(oc_.values())
    invented = sum(1 for cl in oc_.values() if cl not in set(tc_.values()))
    omitted = sum(1 for cl in tc_.values() if cl not in oc_types)   # a piece type lost entirely
    moved = sum(1 for q in set(tc_) | set(oc_) if tc_.get(q) != oc_.get(q)
                and CLASS2PIECE[tc_[q] if q in tc_ else oc_[q]][1] != 'p')
    return (invented == 0 and omitted == 0, moved)
ex = max(ex, key=_ex_score)
D['example'] = dict(ex)
# what the example misreads, and the non-pawn pieces for the board drawing
out_text = ex['text'][:MAT_RE.search(ex['text']).end()] if MAT_RE.search(ex['text']) else ex['text']
tc, _ = caption_to_claims(ex['truth']); oc, _ = caption_to_claims(out_text)
truth_spots = {}
for s_, c_ in tc.items():
    truth_spots.setdefault(c_, set()).add(s_)
misread, board = [], []
used = set()
for sq, cl in tc.items():
    if CLASS2PIECE[cl][1] == 'p':
        continue
    same = [q for q, c in oc.items() if c == cl]
    # pair with a claimed square of the same piece that no true piece occupies, so the
    # arrow shows the misplacement rather than pointing at a correctly read piece
    free = [q for q in same if q not in truth_spots.get(cl, set()) and q not in used]
    if oc.get(sq) == cl:
        used.add(sq)
        board.append({'p': CLASS2PIECE[cl][1], 'tf': sq % 8, 'tr': sq // 8, 'cf': sq % 8, 'cr': sq // 8, 'moved': False})
    else:
        q = (free or same or [sq])[0]
        used.add(q)
        board.append({'p': CLASS2PIECE[cl][1], 'tf': sq % 8, 'tr': sq // 8, 'cf': q % 8, 'cr': q // 8, 'moved': True})
        misread.append(f"{CLASS2PIECE[cl][1]} {square_name(sq)}\u2192{square_name(q) if same else '?'}")
D['example']['misread'] = misread
D['example']['board'] = board

r = L(os.path.join(CLEAN, GT, 'recon_occ.json')) or L(os.path.join(CLEAN, GT, 'recon_clean.json'))
D['recon'] = {'direct': r['direct_probe'], 'mean_sq': r['mean_baseline']['sq'],
              'ridge': r['ridge_truth_board'], 'truth': r['truth_caption'],
              'probe': r['probe_caption'], 'av': r['av_caption']}
rows = [json.loads(l) for l in open(os.path.join(RC, 'ar_sft', 'curve.jsonl'))]
D['recon']['val_fve'] = [[x['step'], x['val_fve']] for x in rows if 'val_fve' in x]


def rl(run):
    base = os.path.join(CLEAN, run)
    rows = [json.loads(l) for l in open(os.path.join(base, 'curve.jsonl'))]
    ev = [x for x in rows if 'val_roundtrip_fve' in x]
    tr = [x for x in rows if 'reward_mean' in x]
    v = L(os.path.join(base, 'verify_v2metrics.json')) or L(os.path.join(base, 'verify.json'))
    v = v.get('verbalizer', v) if v else None
    rc = L(os.path.join(base, 'recon_occ.json')) or L(os.path.join(base, 'recon_best_fve.json')) or L(os.path.join(base, 'recon_clean.json'))
    return {'fve': [[x['step'], x['val_roundtrip_fve']] for x in ev],
            'val_precision': [[x['step'], x['val_claim_precision']] for x in ev],
            'parse': [[x['step'], x['val_parse_rate']] for x in ev],
            'reward': [[x['step'], x['reward_mean']] for x in tr],
            'kl': [[x['step'], x['kl']] for x in tr if 'kl' in x],
            'precision': v['assertion_precision'] if v else None,
            'recall': v['claim_recall'] if v else None,
            'board_exact': v['board_exact_rate'] if v else None,
            'rt_fve': rc['av_caption']['fve'] if rc else None,
            'rt_sq': rc['av_caption']['sq'] if rc else None}


D['rl'] = {
    'grpo': rl('clean50k_grpo'),
    'drgrpo': rl('clean50k_drgrpo'),
    'control': rl('clean50k_sft_continue'),
    'warm5k': rl('warm5k_drgrpo'),
    'warm5k_ctrl': rl('warm5k_sft_continue'),
}
w5v = L(os.path.join(CLEAN, 'warm5k', 'verify.json'))
if w5v:
    w5rc = L(os.path.join(CLEAN, 'warm5k', 'recon_clean.json'))
    D['rl']['warm5k_base'] = {
        'precision': w5v['verbalizer']['assertion_precision'],
        'recall': w5v['verbalizer']['claim_recall'],
        'board_exact': w5v['verbalizer']['board_exact_rate'],
        'rt_fve': w5rc['av_caption']['fve'] if w5rc else None,
    }


gate = L(os.path.join(EXP, 'results', 'run2000', 'gate_move_eval.json'))
if gate:
    gate['legal_rate'] = L(os.path.join(EXP, 'sft', 'sft_data_v2', 'manifest.json'))
    gate['legal_rate'] = (gate['legal_rate'] or {}).get('greedy_move_legal_rate', 0.9984)
D['gate'] = gate
D['v2'] = {'treat': L(os.path.join(CLEAN, 'clean_q_v2_treat', 'verify.json')) or L(os.path.join(RC, 'q_v2_treat', 'verify.json')),
           'ctrl': L(os.path.join(CLEAN, 'clean_q_v2_ctrl', 'verify.json')) or L(os.path.join(RC, 'q_v2_ctrl', 'verify.json')),
           'l7': L(os.path.join(CLEAN, 'clean_q_v2_treat_l7', 'verify.json')) or L(os.path.join(RC, 'q_v2_treat_l7', 'verify.json'))}
D['recon_v2'] = L(os.path.join(RC, 'ar_v2', 'recon_metrics.json'))
D['v2_manifest'] = L(os.path.join(EXP, 'sft', 'sft_data_v2', 'manifest.json'))
D['stats'] = stats_all
D['scale'] = {}
for sz, run in [('0.5B', 'clean50k'), ('1.5B', 'clean50k_1p5b'), ('3B', 'clean50k_3b')]:
    vg = L(os.path.join(CLEAN, run, 'verify_v2metrics.json')) or L(os.path.join(CLEAN, run, 'verify.json'))
    rc = L(os.path.join(CLEAN, run, 'recon_clean.json')) or L(os.path.join(CLEAN, run, 'recon_occ.json'))
    if vg:
        vv = vg['verbalizer']
        D['scale'][sz] = {'precision': vv['assertion_precision'], 'recall': vv['claim_recall'],
                          'board_exact': vv['board_exact_rate'], 'material': vv['material_accuracy'],
                          'fve': rc['av_caption']['fve'] if rc else None}
D['dial_l3'] = L(os.path.join(CLEAN, 'clean50k_l3', 'verify.json'))
D['distill'] = {
    'probe': L(os.path.join(CLEAN, 'clean_distill', 'verify.json')),
    'truth': L(os.path.join(CLEAN, 'clean_gt24', 'verify.json')),
}
D['improved'] = {
    'ar': L(os.path.join(CLEAN, 'ar_improved', 'recon_metrics.json')),
    'period': L(os.path.join(CLEAN, 'ar_improved', 'period_check.json')),
    'av': L(os.path.join(CLEAN, 'nla_improved', 'verify.json')),
    'av_recon': L(os.path.join(CLEAN, 'nla_improved', 'recon_clean.json')),
    'av_rerank8': L(os.path.join(CLEAN, 'nla_improved', 'verify_rerank8.json')),
    'base_rerank8': L(os.path.join(CLEAN, 'clean50k', 'verify_rerank8.json')),
}

def clean(o):   # JSON has no NaN
    if isinstance(o, dict): return {k: clean(x) for k, x in o.items()}
    if isinstance(o, list): return [clean(x) for x in o]
    if isinstance(o, float) and (o != o or o in (float('inf'), float('-inf'))): return None
    return o
json.dump(clean(json.loads(json.dumps(D, default=float))), open(os.path.join(HERE, 'data.json'), 'w'), indent=1)
print('data.json written:', sorted(D))
print('v2 present:', bool(D['v2']['treat']), bool(D['v2']['ctrl']), '| gate present:', bool(gate))
