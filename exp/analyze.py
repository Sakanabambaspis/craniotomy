"""Single-pass analysis for the probe calibration run (pre-registered 2026-11-04).

Order of operations is the validity protocol:
  1. fit on train, select layer+lambda on val-cal, calibrate tau on val-tau
  2. asserts (splits disjoint, label domain, alignment via released probe)
  3. THE test pass — every reported test number computed here, once
  4. metrics.json written
Test games are never opened before step 3.
"""
import argparse, json, os, pickle, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS_DIR, released_probe_path
from run_experiment import NAMES, board_str

BLANK = 6
SEED = 0
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2)
PRECISION_TARGETS = (0.99, 0.999)
MOVE_BINS = ([1, 6, 11, 21, 41, 999], ['1-5', '6-10', '11-20', '21-40', '41+'])
MAT_BINS = ([0, 9, 17, 25, 33], ['<=8', '9-16', '17-24', '25-32'])
N_BOOT = 200


def to_py(o):
    if isinstance(o, dict): return {k: to_py(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [to_py(v) for v in o]
    if isinstance(o, (np.floating,)): return float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, (np.bool_,)): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, torch.Tensor): return to_py(o.numpy())
    return o


def boot_ci(per_pos_values, idx_by_game, game_ids, rng, B=N_BOOT):
    """Game-level bootstrap CI for the mean of per-position values."""
    ug = np.array(sorted(idx_by_game.keys()))
    stats = []
    vals = np.asarray(per_pos_values, dtype=np.float64)
    for _ in range(B):
        samp = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_by_game[g] for g in samp])
        stats.append(vals[idx].mean())
    return [float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))]


def fit_ridge_train(Xtr, Ytr):
    n = len(Ytr)
    Xm = Xtr.mean(0, keepdim=True)
    Xc = Xtr - Xm
    XtX = Xc.T @ Xc
    Bmat = torch.zeros(512, 64, 13)
    ymeans = []
    for s in range(64):
        y = F.one_hot(Ytr[:, s], 13).float()
        ym = y.mean(0)
        ymeans.append(ym)
        Bmat[:, s, :] = Xc.T @ (y - ym)
    return Xm, XtX, Bmat, torch.stack(ymeans)


def ridge_solve(XtX, Bmat, ym_all, lam, n):
    A = XtX + lam * n * torch.eye(512)
    W = torch.linalg.solve(A, Bmat.reshape(512, -1)).reshape(512, 64, 13)
    return W, ym_all


def predict(X, Xm, W, ym):
    return torch.einsum('nd,dsk->nsk', X - Xm, W) + ym


def calibrate_tau(conf, pred, truth, target):
    """Minimal tau on val-tau s.t. claims with conf>=tau reach target precision.
    Claims are (square-level, of one claim type). Returns tau or None."""
    order = np.argsort(-conf)
    c = conf[order]; ok = (pred[order] == truth[order])
    cum_ok = np.cumsum(ok); k = np.arange(1, len(ok) + 1)
    prec = cum_ok / k
    good = np.where(prec >= target)[0]
    if len(good) == 0: return None
    last = good[-1]  # largest prefix still >= target
    return float(c[last])


def apply_tau(conf, pred, truth, tau):
    if tau is None: return None
    m = conf >= tau
    n_acc = int(m.sum())
    if n_acc == 0: return {'tau': tau, 'n_accepted': 0, 'precision': None, 'coverage': 0.0}
    return {'tau': float(tau), 'n_accepted': n_acc,
            'precision': float((pred[m] == truth[m]).mean()),
            'coverage': float(m.mean())}


def reliability_bins(conf, correct, bins=10):
    out = []
    edges = np.linspace(0, 1, bins + 1)
    for i in range(bins):
        m = (conf >= edges[i]) & (conf < edges[i + 1] if i < bins - 1 else conf <= edges[i + 1])
        if m.sum() == 0: continue
        out.append({'lo': float(edges[i]), 'hi': float(edges[i + 1]), 'n': int(m.sum()),
                    'mean_conf': float(conf[m].mean()), 'accuracy': float(correct[m].mean())})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=str(RESULTS_DIR / 'run2000'))
    ap.add_argument('--no-released', action='store_true',
                    help='control run (random-init): skip released-probe checks')
    args = ap.parse_args()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    run = args.run.rstrip('/')

    d = pickle.load(open(f'{run}/games.pkl', 'rb'))
    gtr, gva, gte = d['split']  # sets of game ids
    X = np.load(f'{run}/X.npy', mmap_mode='r')
    Y = torch.from_numpy(np.load(f'{run}/Y.npy')).long()
    PV = torch.from_numpy(np.load(f'{run}/prev.npy')).long()
    M = np.load(f'{run}/meta.npz', allow_pickle=True)
    gid = M['game_id']; move = M['move_num']; mat = M['material']
    surp = M['surprisal']; mlen = M['move_len']; has_prev = M['has_prev']
    spt = M['split']
    n_layers, n_pos = X.shape[0], X.shape[1]

    # --- val games -> val-cal / val-tau halves, deterministic ---
    va_sorted = sorted(gva)
    gva_cal = set(va_sorted[0::2]); gva_tau = set(va_sorted[1::2])

    def mask_of(gset, split_name):
        return np.array([g in gset for g in gid]) & (spt == split_name)

    tr = np.where(np.isin(gid, list(gtr)) & (spt == 'train'))[0]
    va_cal = np.where(mask_of(gva_cal, 'val'))[0]
    va_tau = np.where(mask_of(gva_tau, 'val'))[0]
    te = np.where(np.isin(gid, list(gte)) & (spt == 'test'))[0]
    print(f'positions: train {len(tr):,}  val-cal {len(va_cal):,}  '
          f'val-tau {len(va_tau):,}  test {len(te):,}')

    idx_by_game_te = {g: np.where(gid[te] == g)[0] for g in np.unique(gid[te])}
    # values index into te via these local indices

    results = {'config': {'run': run, 'seed': SEED, 'lambdas': list(LAMBDAS),
                          'precision_targets': list(PRECISION_TARGETS),
                          'n_boot': N_BOOT, 'n_games': len(gtr) + len(gva) + len(gte),
                          'n_positions': int(n_pos),
                          'val_games_cal': len(gva_cal), 'val_games_tau': len(gva_tau)},
                'split_positions': {'train': int(len(tr)), 'val_cal': int(len(va_cal)),
                                    'val_tau': int(len(va_tau)), 'test': int(len(te))}}

    # ---------- Stage A: fit + select on train / val-cal ----------
    X_all = {L: torch.from_numpy(np.asarray(X[L], dtype=np.float32)) for L in range(n_layers)}
    Ytr = Y[torch.from_numpy(tr)]
    fits = {}
    print('Stage A: fitting (train) and selecting (val-cal)')
    for L in range(n_layers):
        Xm, XtX, Bmat, ym_all = fit_ridge_train(X_all[L][torch.from_numpy(tr)], Ytr)
        accs = {}
        for lam in LAMBDAS:
            W, ym = ridge_solve(XtX, Bmat, ym_all, lam, len(tr))
            pred = predict(X_all[L][torch.from_numpy(va_cal)], Xm, W, ym).argmax(-1)
            accs[lam] = (pred == Y[torch.from_numpy(va_cal)]).float().mean().item()
        lam_star = max(accs, key=accs.get)
        W, ym = ridge_solve(XtX, Bmat, ym_all, lam_star, len(tr))
        fits[L] = {'Xm': Xm, 'W': W, 'ym': ym, 'lam': lam_star}
        torch.save({'W': W, 'ym': ym, 'lambda': lam_star, 'layer': L}, f'{run}/probe_L{L}.pt')
        print(f'  L{L}: ' + ' '.join(f'lam={l:g}:{a:.4f}' for l, a in accs.items())
              + f'  -> lam*={lam_star:g}')
        results[f'select_L{L}'] = {'val_cal_sq_by_lambda': {f'{l:g}': a for l, a in accs.items()},
                                   'lambda': lam_star}
    val_curve = {}
    for L in range(n_layers):
        f = fits[L]
        pred = predict(X_all[L][torch.from_numpy(va_cal)], f['Xm'], f['W'], f['ym']).argmax(-1)
        val_curve[L] = (pred == Y[torch.from_numpy(va_cal)]).float().mean().item()
    L_star = max(val_curve, key=val_curve.get)
    print(f'  selected layer L* = {L_star} (val-cal sq {val_curve[L_star]:.4f})')
    results['selected_layer'] = {'layer': L_star, 'val_cal_sq': val_curve[L_star]}

    # ---------- Stage B: tau calibration on val-tau at L* ----------
    print('Stage B: tau calibration on val-tau')
    f = fits[L_star]
    logits_vt = predict(X_all[L_star][torch.from_numpy(va_tau)], f['Xm'], f['W'], f['ym'])
    probs_vt = torch.softmax(logits_vt, -1)
    conf_vt, pred_vt = probs_vt.max(-1)
    truth_vt = Y[torch.from_numpy(va_tau)]
    calib = {}
    for claim_type, mask_fn in [('piece', lambda p: p != BLANK), ('empty', lambda p: p == BLANK)]:
        m = mask_fn(pred_vt)
        conf_np = conf_vt.numpy()[m.numpy()]; pred_np = pred_vt.numpy()[m.numpy()]
        truth_np = truth_vt.numpy()[m.numpy()]
        calib[claim_type] = {'n_claims_val_tau': int(m.sum())}
        for target in PRECISION_TARGETS:
            tau = calibrate_tau(conf_np, pred_np, truth_np, target)
            calib[claim_type][f'tau_{target}'] = tau
            print(f'  {claim_type}-claims @ {target:.1%}: tau={tau}')
    results['calibration'] = calib
    # reliability bins on val-tau (diagnostic, source of tau)
    correct_vt = (pred_vt == truth_vt)
    results['reliability_val_tau'] = reliability_bins(
        conf_vt.numpy().reshape(-1), correct_vt.numpy().reshape(-1))

    # ---------- Asserts (all fire before any test computation) ----------
    print('Asserts:')
    assert not (gtr & gva) and not (gtr & gte) and not (gva & gte), 'game splits overlap'
    assert len(tr) and len(va_cal) and len(va_tau) and len(te), 'empty split'
    assert (Y.min() >= 0) and (Y.max() <= 12), 'label domain'
    assert set(spt) == {'train', 'val', 'test'}, 'split labels'
    # alignment: released Karvonen layer-5 probe on 20 val-cal games >= 0.90 sq
    if not args.no_released:
        rel = torch.load(released_probe_path(5),
                         map_location='cpu', weights_only=False)['linear_probe'].squeeze(0)
        check_games = list(np.unique(gid[va_cal]))[:20]
        m = np.isin(gid[va_cal], check_games)
        idx = va_cal[m]
        pr = torch.einsum('nd,dsrc->nsrc', X_all[5][torch.from_numpy(idx)], rel) \
            .argmax(-1).reshape(-1, 64)
        acc = (pr == Y[torch.from_numpy(idx)]).float().mean().item()
        print(f'  released probe on {len(idx)} val-cal positions: {acc:.4f} (must be >= 0.90)')
        assert acc >= 0.90, 'alignment check failed'
    print('  all asserts green')

    # ---------- Stage C: THE test pass ----------
    print('Stage C: test pass (single)')
    Xte_by_L = {L: X_all[L][torch.from_numpy(te)] for L in range(n_layers)}
    Yte = Y[torch.from_numpy(te)]
    gid_te = gid[te]

    # majority baseline (fit on train labels only)
    maj = torch.zeros(64, dtype=torch.long)
    for s in range(64):
        maj[s] = torch.bincount(Ytr[:, s]).argmax()
    maj_sq = (maj.unsqueeze(0) == Yte).float().mean().item()
    print(f'  majority floor: {maj_sq:.4f}')
    results['majority_floor'] = {'sq': maj_sq}

    # layer curve
    layer_curve = {}
    preds_L = {}
    for L in range(n_layers):
        fL = fits[L]
        pred = predict(Xte_by_L[L], fL['Xm'], fL['W'], fL['ym']).argmax(-1)
        preds_L[L] = pred
        correct = (pred == Yte)
        sq = correct.float().mean().item()
        exact = correct.all(1).float().mean().item()
        occ = Yte != BLANK
        sq_occ = correct[occ].float().mean().item()
        ci_sq = boot_ci(correct.float().mean(1).numpy(), idx_by_game_te, gid_te, rng)
        ci_ex = boot_ci(correct.all(1).float().numpy(), idx_by_game_te, gid_te, rng)
        layer_curve[L] = {'sq': sq, 'sq_ci': ci_sq, 'exact': exact, 'exact_ci': ci_ex,
                          'sq_occupied_only': sq_occ}
        print(f'  L{L}: sq {sq:.4f} {ci_sq}  exact {exact:.4f}  occ {sq_occ:.4f}')
    results['layer_curve'] = layer_curve

    # shuffle control at L*
    perm = torch.randperm(len(Ytr))
    XmS, XtXS, BmatS, ymS_all = fit_ridge_train(X_all[L_star][torch.from_numpy(tr)], Ytr[perm])
    WS, ymS = ridge_solve(XtXS, BmatS, ymS_all, fits[L_star]['lam'], len(tr))
    pred_sh = predict(Xte_by_L[L_star], XmS, WS, ymS).argmax(-1)
    sh_sq = (pred_sh == Yte).float().mean().item()
    print(f'  shuffle control: {sh_sq:.4f} (must be <= majority+0.02 = {maj_sq + 0.02:.4f})')
    assert sh_sq <= maj_sq + 0.02, 'shuffle control above chance: leakage bug'
    results['shuffle_control'] = {'sq': sh_sq}

    # released probe on test (subject runs only)
    if not args.no_released:
        pred_rel = torch.einsum('nd,dsrc->nsrc', Xte_by_L[5], rel).argmax(-1).reshape(-1, 64)
        ours = preds_L[L_star]
        rel_sq = (pred_rel == Yte).float().mean().item()
        rel_ex = (pred_rel == Yte).all(1).float().mean().item()
        agree = (ours == pred_rel).float().mean().item()
        results['released_probe_test'] = {
            'sq': rel_sq, 'exact': rel_ex,
            'agreement_with_ours': agree,
            'both_right': ((ours == Yte) & (pred_rel == Yte)).float().mean().item(),
            'ours_right_rel_wrong': ((ours == Yte) & (pred_rel != Yte)).float().mean().item(),
            'rel_right_ours_wrong': ((pred_rel == Yte) & (ours != Yte)).float().mean().item()}
        print(f'  released: sq {rel_sq:.4f} exact {rel_ex:.4f} agreement {agree:.4f}')

    # L* full suite
    pred = preds_L[L_star]
    correct = (pred == Yte)
    logits_te = predict(Xte_by_L[L_star], fits[L_star]['Xm'], fits[L_star]['W'], fits[L_star]['ym'])
    probs_te = torch.softmax(logits_te, -1)
    conf_te, _ = probs_te.max(-1)

    per_class = {}
    for c in range(13):
        m = Yte == c
        if m.sum() == 0: continue
        rec = (pred[m] == c).float().mean().item()
        mp = pred == c
        prec = (Yte[mp] == c).float().mean().item() if mp.sum() else None
        per_class[NAMES[c]] = {'recall': rec, 'precision': prec,
                               'n_truth': int(m.sum()), 'n_pred': int(mp.sum())}
    full = {
        'sq': correct.float().mean().item(),
        'exact': correct.all(1).float().mean().item(),
        'hamming_mean': (pred != Yte).sum(1).float().mean().item(),
        'sq_occupied_only': correct[Yte != BLANK].float().mean().item(),
        'per_class': per_class,
        'per_square_grid': correct.float().mean(0).tolist(),
    }
    # calibration transfer at fixed tau
    transfer = {}
    for claim_type, mask_fn in [('piece', lambda p: p != BLANK), ('empty', lambda p: p == BLANK)]:
        m = mask_fn(pred)
        transfer[claim_type] = {}
        for target in PRECISION_TARGETS:
            tau = calib[claim_type][f'tau_{target}']
            r = apply_tau(conf_te.numpy()[m.numpy()], pred.numpy()[m.numpy()],
                          Yte.numpy()[m.numpy()], tau)
            transfer[claim_type][f'target_{target}'] = r
            print(f'  transfer {claim_type}@{target:.1%}: {r}')
    full['calibration_transfer'] = transfer
    full['reliability_test'] = reliability_bins(
        conf_te.numpy().reshape(-1), correct.numpy().reshape(-1))
    results['best_layer_full'] = full

    # error taxonomy (square level) + stale (position level)
    wrong_sq = (pred != Yte)
    tax = {}
    tt, pp = Yte.numpy(), pred.numpy()
    tax['missing'] = int(((tt != BLANK) & (pp == BLANK)).sum())
    tax['hallucinated'] = int(((tt == BLANK) & (pp != BLANK)).sum())
    both = (tt != BLANK) & (pp != BLANK) & (tt != pp)
    color_t = np.where(tt < BLANK, 0, 1); color_p = np.where(pp < BLANK, 0, 1)
    tax['wrong_type_same_color'] = int((both & (color_t == color_p)).sum())
    tax['wrong_color'] = int((both & (color_t != color_p)).sum())
    tax['total_wrong_squares'] = int(wrong_sq.sum())
    wrong_pos = wrong_sq.numpy().any(1)
    exact_m = ~wrong_pos
    stale = wrong_pos & has_prev[te] & (pp == PV[te].numpy()).all(1)
    results['taxonomy'] = {**tax,
                           'n_positions_wrong': int(wrong_pos.sum()),
                           'n_stale_one_ply': int(stale.sum())}
    print(f'  taxonomy: {tax}  wrong positions {wrong_pos.sum():,}  stale {stale.sum()}')

    # strata (pre-registered bins only)
    strata = {}
    for key, (bins, names), label in [(move[te], MOVE_BINS, 'move'), (mat[te], MAT_BINS, 'material')]:
        for lo, hi, nm in zip(bins[:-1], bins[1:], names):
            m = (key >= lo) & (key < hi)
            if m.sum() == 0: continue
            c = correct.numpy()[m]
            strata[f'{label}:{nm}'] = {'n': int(m.sum()), 'sq': float(c.mean()),
                                       'exact': float(c.all(1).mean())}
            print(f'  stratum {label}:{nm}: n={m.sum():,} sq={c.mean():.4f} exact={c.all(1).mean():.4f}')
    results['strata'] = strata

    # surprisal (groups + OLS + game bootstrap CI)
    s_te = surp[te]
    groups = {'exact': exact_m, 'wrong': wrong_pos, 'stale': stale}
    sur_out = {'groups': {}}
    ug_s = np.array(sorted(idx_by_game_te.keys()))
    for nm, m in groups.items():
        if m.sum() == 0: continue
        # game-level bootstrap CI of the group mean (positions of sampled games, group-restricted)
        bs = []
        for _ in range(N_BOOT):
            samp = rng.choice(ug_s, size=len(ug_s), replace=True)
            idx = np.concatenate([idx_by_game_te[g] for g in samp])
            gm = m[idx]
            bs.append(s_te[idx][gm].mean() if gm.any() else np.nan)
        bs = np.array(bs); bs = bs[~np.isnan(bs)]
        sur_out['groups'][nm] = {'n': int(m.sum()), 'mean': float(s_te[m].mean()),
                                 'median': float(np.median(s_te[m])),
                                 'mean_ci': [float(np.percentile(bs, 2.5)),
                                             float(np.percentile(bs, 97.5))]}
        print(f'  surprisal {nm}: n={m.sum():,} mean={s_te[m].mean():.4f} '
              f'CI {sur_out["groups"][nm]["mean_ci"]}')
    use_stale = stale.sum() >= 100
    # build design matrix: intercept, exact, [stale], move, material, move_len
    cols = [np.ones(len(te)), exact_m.astype(float)]
    if use_stale: cols.append(stale.astype(float))
    cols += [move[te], mat[te], mlen[te]]
    Xd = np.stack(cols, 1)
    coef, *_ = np.linalg.lstsq(Xd, s_te, rcond=None)
    names_reg = ['intercept', 'exact'] + (['stale'] if use_stale else []) + ['move_num', 'material', 'move_len']
    # bootstrap CIs for exact (and stale) coefficients by game
    n_coef = Xd.shape[1]
    boot_coefs = np.zeros((N_BOOT, n_coef))
    ug = np.array(sorted(idx_by_game_te.keys()))
    for b in range(N_BOOT):
        samp = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_by_game_te[g] for g in samp])
        boot_coefs[b], *_ = np.linalg.lstsq(Xd[idx], s_te[idx], rcond=None)
    ci = {nm: [float(np.percentile(boot_coefs[:, i], 2.5)),
               float(np.percentile(boot_coefs[:, i], 97.5))]
          for i, nm in enumerate(names_reg)}
    sur_out['regression'] = {'coefficients': {nm: float(c) for nm, c in zip(names_reg, coef)},
                             'ci95': ci, 'stale_included': use_stale,
                             'stale_n': int(stale.sum())}
    print(f'  OLS exact coef {coef[1]:.4f} CI {ci["exact"]}')
    results['surprisal'] = sur_out

    # examples (one exact, one hamming-1, one max-hamming)
    examples = []
    ham = wrong_sq.numpy().sum(1)
    picks = [('exact', np.where(~wrong_pos)[0][0]),
             ('one_square_wrong', np.where(ham == 1)[0][0]),
             ('max_hamming', int(np.argmax(ham)))]
    for nm, i in picks:
        examples.append({'kind': nm, 'move_num': int(move[te][i]), 'hamming': int(ham[i]),
                         'game_id': int(gid_te[i]),
                         'truth': board_str(Yte.numpy()[i]), 'probe': board_str(pp[i])})
    results['examples'] = examples

    with open(f'{run}/metrics.json', 'w') as fh:
        json.dump(to_py(results), fh, indent=2)
    print('wrote', f'{run}/metrics.json')


if __name__ == '__main__':
    main()
