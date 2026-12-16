"""Tier 1 CPU post-processor: game-clustered CIs, moved-piece F1, displacement null,
dual-probe attribution, and paired arm deltas from per-position claims.jsonl files.
"""
import argparse
import glob
import json
import os
import numpy as np

from caption_lib import BLANK

MOVE_BINS = [(1, 4), (4, 10), (10, 20), (20, 35), (35, 60), (60, 10**9)]
START = np.array([10, 8, 9, 11, 12, 9, 8, 10] + [7] * 8 + [BLANK] * 32 + [5] * 8
                 + [2, 4, 3, 1, 0, 3, 4, 2])


def load_claims(path):
    rows = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            r['claims'] = {int(k): int(v) for k, v in r['claims'].items()}
            r['truth'] = {int(k): int(v) for k, v in r['truth'].items()}
            rows.append(r)
    return rows


def row_stats(r):
    """Per-position sufficient statistics for fast game-clustered bootstrap."""
    claims, truth = r['claims'], r['truth']
    n_truth = len(truth)
    if not r['parsed'] or not claims:
        return {
            'game': r['game'], 'bin': r['phase_bin'],
            'n': 1, 'parsed': 0, 'exact': 0, 'mat_ok': 0,
            'claims': 0, 'correct': 0, 'truth': n_truth,
            'mv_claims': 0, 'mv_correct': 0, 'mv_truth': sum(1 for sq, c in truth.items() if START[sq] != c),
            'const_claims': 32, 'const_correct': sum(1 for sq, c in enumerate(START) if c != BLANK and truth.get(sq) == c),
            'ridge_vw': 0, 'ridge_inh': 0, 'ridge_pw_cr': 0, 'ridge_wrong': 0,
            'rel_vw': 0, 'rel_inh': 0, 'rel_pw_cr': 0, 'rel_wrong': 0,
        }
    correct = sum(1 for sq, cl in claims.items() if truth.get(sq) == cl)
    # moved-piece: squares where truth or claim differs from starting board
    mv_claims = sum(1 for sq, cl in claims.items() if START[sq] != cl)
    mv_correct = sum(1 for sq, cl in claims.items() if START[sq] != cl and truth.get(sq) == cl)
    mv_truth = sum(1 for sq, cl in truth.items() if START[sq] != cl)

    pp = r['probe_pred']
    rp = r.get('released_pred')
    ridge_vw = ridge_inh = ridge_pw_cr = ridge_wrong = 0
    rel_vw = rel_inh = rel_pw_cr = rel_wrong = 0
    for sq, cl in claims.items():
        hit = truth.get(sq) == cl
        tsq = truth.get(sq, BLANK)
        pright = int(pp[sq]) == tsq
        if not hit:
            ridge_wrong += 1
            if pright:
                ridge_vw += 1
            else:
                ridge_inh += 1
        elif not pright:
            ridge_pw_cr += 1
        if rp is not None:
            rright = int(rp[sq]) == tsq
            if not hit:
                rel_wrong += 1
                if rright:
                    rel_vw += 1
                else:
                    rel_inh += 1
            elif not rright:
                rel_pw_cr += 1

    return {
        'game': r['game'], 'bin': r['phase_bin'],
        'n': 1, 'parsed': 1, 'exact': int(r['exact']), 'mat_ok': int(r['mat_ok']),
        'claims': len(claims), 'correct': correct, 'truth': n_truth,
        'mv_claims': mv_claims, 'mv_correct': mv_correct, 'mv_truth': mv_truth,
        'const_claims': 32,
        'const_correct': sum(1 for sq, c in enumerate(START) if c != BLANK and truth.get(sq) == c),
        'ridge_vw': ridge_vw, 'ridge_inh': ridge_inh, 'ridge_pw_cr': ridge_pw_cr, 'ridge_wrong': ridge_wrong,
        'rel_vw': rel_vw, 'rel_inh': rel_inh, 'rel_pw_cr': rel_pw_cr, 'rel_wrong': rel_wrong,
    }


def agg_metrics(rs, idx=None):
    if idx is not None:
        rs = [rs[i] for i in idx]
    n = sum(x['n'] for x in rs)
    cl = sum(x['claims'] for x in rs)
    co = sum(x['correct'] for x in rs)
    tr = sum(x['truth'] for x in rs)
    ex = sum(x['exact'] for x in rs)
    mk = sum(x['mat_ok'] for x in rs)
    pa = sum(x['parsed'] for x in rs)

    prec = co / max(cl, 1)
    rec = co / max(tr, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)

    mvc = sum(x['mv_claims'] for x in rs)
    mvco = sum(x['mv_correct'] for x in rs)
    mvtr = sum(x['mv_truth'] for x in rs)
    mv_p = mvco / max(mvc, 1)
    mv_r = mvco / max(mvtr, 1)
    mv_f1 = 2 * mv_p * mv_r / max(mv_p + mv_r, 1e-12)

    # phase-balanced precision and lift over constant start
    b_precs = []
    b_lifts = []
    for b in range(len(MOVE_BINS)):
        sub = [x for x in rs if x['bin'] == b]
        if not sub:
            continue
        bc = sum(x['claims'] for x in sub)
        bco = sum(x['correct'] for x in sub)
        bcc = sum(x['const_claims'] for x in sub)
        bcco = sum(x['const_correct'] for x in sub)
        vp = bco / max(bc, 1)
        cp = bcco / max(bcc, 1)
        b_precs.append(vp)
        b_lifts.append(vp - cp)

    rw = sum(x['ridge_wrong'] for x in rs)
    relw = sum(x['rel_wrong'] for x in rs)
    return {
        'parse_rate': pa / max(n, 1),
        'precision': prec,
        'recall': rec,
        'f1': f1,
        'board_exact': ex / max(n, 1),
        'material_acc': mk / max(n, 1),
        'moved_precision': mv_p,
        'moved_recall': mv_r,
        'moved_f1': mv_f1,
        'balanced_precision': float(np.mean(b_precs)) if b_precs else 0.0,
        'balanced_lift': float(np.mean(b_lifts)) if b_lifts else 0.0,
        'ridge_verbalizer_side_share': sum(x['ridge_vw'] for x in rs) / max(rw, 1),
        'ridge_inherited_share': sum(x['ridge_inh'] for x in rs) / max(rw, 1),
        'ridge_probe_wrong_cap_right': sum(x['ridge_pw_cr'] for x in rs),
        'rel_verbalizer_side_share': sum(x['rel_vw'] for x in rs) / max(relw, 1) if relw else None,
        'rel_inherited_share': sum(x['rel_inh'] for x in rs) / max(relw, 1) if relw else None,
        'rel_probe_wrong_cap_right': sum(x['rel_pw_cr'] for x in rs) if relw else None,
    }


def displacement_null(rows, n_mc=200, seed=0):
    """Compare observed Chebyshev displacement of displaced errors against
    placing the same piece type on a random non-truth square (and random unoccupied square).
    """
    rng = np.random.default_rng(seed)
    obs_dists = []
    null_nontruth_means = []
    null_unocc_means = []
    for r in rows:
        if not r['parsed'] or not r['claims']:
            continue
        truth = r['truth']
        claims = r['claims']
        by_cls = {}
        for sq, c in truth.items():
            by_cls.setdefault(c, []).append(sq)
        occ = set(truth.keys())
        for sq, cl in claims.items():
            if truth.get(sq) == cl:
                continue
            here = by_cls.get(cl)
            if not here:
                continue   # invented piece type
            d_obs = min(max(abs(q % 8 - sq % 8), abs(q // 8 - sq // 8)) for q in here)
            obs_dists.append(d_obs)
            # exact expected distance over all squares != truth of this class
            nontruth = [s for s in range(64) if s not in here]
            ds_nt = [min(max(abs(q % 8 - s % 8), abs(q // 8 - s // 8)) for q in here) for s in nontruth]
            null_nontruth_means.append(float(np.mean(ds_nt)))
            unocc = [s for s in range(64) if s not in occ]
            if unocc:
                ds_u = [min(max(abs(q % 8 - s % 8), abs(q // 8 - s // 8)) for q in here) for s in unocc]
                null_unocc_means.append(float(np.mean(ds_u)))
    if not obs_dists:
        return None
    obs = np.array(obs_dists, dtype=np.float64)
    nt = np.array(null_nontruth_means, dtype=np.float64)
    un = np.array(null_unocc_means, dtype=np.float64)
    # Monte Carlo p-value for observed mean <= null mean
    return {
        'n_displaced': int(len(obs)),
        'obs_median': float(np.median(obs)),
        'obs_mean': float(np.mean(obs)),
        'null_nontruth_mean': float(np.mean(nt)),
        'null_unocc_mean': float(np.mean(un)) if len(un) else None,
        'obs_le_1_share': float((obs <= 1).mean()),
    }


def bootstrap_ci(rs, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    by_game = {}
    for i, x in enumerate(rs):
        by_game.setdefault(x['game'], []).append(i)
    ug = np.array(sorted(by_game.keys()))
    point = agg_metrics(rs)
    keys = [k for k, v in point.items() if isinstance(v, (int, float)) and v is not None]
    samples = {k: [] for k in keys}
    for _ in range(B):
        samp_g = rng.choice(ug, size=len(ug), replace=True)
        idx = [i for g in samp_g for i in by_game[g]]
        m = agg_metrics(rs, idx)
        for k in keys:
            if m[k] is not None:
                samples[k].append(m[k])
    out = {}
    for k, v in point.items():
        if k in samples and samples[k]:
            lo, hi = np.percentile(samples[k], [2.5, 97.5])
            out[k] = {'val': v, 'ci95': [float(lo), float(hi)]}
        else:
            out[k] = {'val': v, 'ci95': None}
    return out


def paired_delta_ci(rs_a, rs_b, B=1000, seed=0):
    """Paired game-clustered bootstrap for arm A minus arm B on identical test positions."""
    assert len(rs_a) == len(rs_b), f'length mismatch {len(rs_a)} vs {len(rs_b)}'
    rng = np.random.default_rng(seed)
    by_game = {}
    for i, x in enumerate(rs_a):
        by_game.setdefault(x['game'], []).append(i)
    ug = np.array(sorted(by_game.keys()))
    ma, mb = agg_metrics(rs_a), agg_metrics(rs_b)
    keys = ['precision', 'recall', 'f1', 'board_exact', 'material_acc', 'moved_f1', 'balanced_precision']
    deltas = {k: [] for k in keys}
    for _ in range(B):
        samp_g = rng.choice(ug, size=len(ug), replace=True)
        idx = [i for g in samp_g for i in by_game[g]]
        a = agg_metrics(rs_a, idx)
        b = agg_metrics(rs_b, idx)
        for k in keys:
            deltas[k].append(a[k] - b[k])
    out = {}
    for k in keys:
        lo, hi = np.percentile(deltas[k], [2.5, 97.5])
        out[k] = {'delta': ma[k] - mb[k], 'ci95': [float(lo), float(hi)]}
    return out


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs_dir', default=os.path.join(here, 'runs'))
    ap.add_argument('--out', default=os.path.join(here, 'runs', 'stats_summary.json'))
    ap.add_argument('--boot', type=int, default=1000)
    ap.add_argument('--files', nargs='*', default=[])
    args = ap.parse_args()

    if args.files:
        paths = sorted(args.files)
    else:
        paths = sorted(glob.glob(os.path.join(args.runs_dir, '*', 'claims*.jsonl')))

    arms = {}
    rs_map = {}
    for p in paths:
        arm_dir = os.path.basename(os.path.dirname(p))
        fname = os.path.splitext(os.path.basename(p))[0]
        name = arm_dir if fname == 'claims' else f'{arm_dir}_{fname}'
        rows = load_claims(p)
        rs = [row_stats(r) for r in rows]
        rs_map[name] = rs
        ci = bootstrap_ci(rs, B=args.boot)
        null = displacement_null(rows)
        arms[name] = {'n_positions': len(rows), 'n_games': len({r['game'] for r in rows}),
                      'metrics': ci, 'displacement_null': null}
        print(f"{name:28s} P={ci['precision']['val']:.4f} {ci['precision']['ci95']} "
              f"mvF1={ci['moved_f1']['val']:.4f} ex={ci['board_exact']['val']:.4f}")

    pairs = [
        ('clean50k_grpo', 'clean50k'),
        ('clean50k_drgrpo', 'clean50k'),
        ('clean50k_1p5b', 'clean50k'),
        ('clean50k_3b', 'clean50k'),
        ('clean50k_7b', 'clean50k'),
        ('clean50k_7b', 'clean50k_3b'),
        ('clean50k_l3', 'clean50k'),
        ('clean50k_l4', 'clean50k'),
        ('clean50k_joint', 'clean50k'),
        ('warm5k_drgrpo', 'warm5k'),
        ('warm5k_drgrpo', 'warm5k_sft_continue'),
        ('warm5k_joint', 'warm5k'),
        ('warm5k_joint', 'warm5k_sft_continue'),
        ('clean_distill', 'clean_gt24'),
        ('clean50k_3ep', 'clean50k'),
        ('clean50k_mlp_k32', 'clean50k'),
        ('clean50k_fullft_1ep', 'clean50k'),
        ('nla_improved', 'clean50k'),
        ('nla_improved', 'clean50k_3ep'),
        ('nla_improved_1p5b', 'clean50k_1p5b'),
        ('nla_improved_1p5b', 'nla_improved'),
        ('nla_improved_1p5b_claims_rerank8', 'nla_improved_1p5b'),
        ('nla_improved_1p5b_claims_rerank8', 'nla_improved_claims_rerank8'),
        ('nla_improved_claims_rerank8', 'nla_improved'),
        ('nla_improved_claims_rerank8', 'nla_improved_claims_random_of_8'),
        ('nla_improved_claims_rerank8', 'nla_improved_claims_majority_of_8'),
        ('nla_improved_1p5b_claims_rerank8', 'nla_improved_1p5b_claims_random_of_8'),
        ('nla_improved_1p5b_claims_rerank8', 'nla_improved_1p5b_claims_majority_of_8'),
        ('clean50k_claims_rerank8', 'clean50k'),
        ('clean50k_claims_rerank8', 'clean50k_claims_random_of_8'),
        ('clean50k_claims_rerank8', 'clean50k_claims_majority_of_8'),
        ('nla_improved_claims_fresh2k', 'clean50k_claims_fresh2k'),
        ('nla_improved_claims_fresh2k_rerank8', 'nla_improved_claims_fresh2k'),
        ('nla_improved_1p5b_claims_fresh2k_rerank8', 'nla_improved_claims_fresh2k_rerank8'),
    ]
    paired = {}
    for a, b in pairs:
        if a in rs_map and b in rs_map and len(rs_map[a]) == len(rs_map[b]):
            paired[f'{a}_minus_{b}'] = paired_delta_ci(rs_map[a], rs_map[b], B=args.boot)
            d = paired[f'{a}_minus_{b}']
            print(f"DELTA {a} - {b}: dP={d['precision']['delta']:+.4f} {d['precision']['ci95']} "
                  f"dmvF1={d['moved_f1']['delta']:+.4f} {d['moved_f1']['ci95']}")

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump({'arms': arms, 'paired': paired}, open(args.out, 'w'), indent=2)
    print('Wrote', args.out)


if __name__ == '__main__':
    main()
