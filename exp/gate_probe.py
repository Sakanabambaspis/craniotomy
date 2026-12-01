"""Probe gate for the new claim types, BEFORE any verbalizer training.

Question: is the subject's own move, and the engine's judgement of the position,
linearly readable from the activation at all, and is it more than the board alone
predicts?  One ridge probe per layer per target, train split fit, validation
lam, one test pass.  Board-only reference: the same ridge on the one-hot true
board (832 features) instead of the activation.
Writes results/run2000/gate_move_eval.json.
"""
import json, os
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, 'results', 'run2000')
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2)
torch.set_num_threads(6)
MOVE_FILE = os.environ.get('MOVE_FILE', 'labels_move.npz')


def ridge(X, y, C, tr, va, te):
    """Multiclass ridge on rows tr/va/te of X with integer labels y."""
    X = X.float()
    Xm = X[tr].mean(0)
    Xc = X[tr] - Xm
    G = Xc.T @ Xc
    Y1 = np.zeros((len(tr), C), dtype=np.float32)
    Y1[np.arange(len(tr)), y[tr]] = 1
    Y1 -= Y1.mean(0)
    B = Xc.T @ Y1
    best = None
    for lam in LAMBDAS:
        W = torch.linalg.solve(G + lam * len(tr) * torch.eye(X.shape[1]), B)
        acc = ((X[va] - Xm) @ W).argmax(1).eq(torch.from_numpy(y[va])).float().mean().item()
        if best is None or acc > best[0]:
            best = (acc, W)
    pred = ((X[te] - Xm) @ best[1]).argmax(1).numpy()
    return float((pred == y[te]).mean()), best[0]


def main():
    M = np.load(f'{RUN}/meta.npz')
    sp = M['split']
    mv = np.load(os.path.join(RUN, MOVE_FILE))
    cp = np.load(f'{RUN}/labels_eval.npy')
    Y = np.load(f'{RUN}/Y.npy').astype(np.int64)
    n = len(sp)
    tr, va, te = (np.flatnonzero(sp == s) for s in ['train', 'val', 'test'])
    legal = mv['legal']
    has_eval = ~np.isnan(cp)

    def bucket(c):
        b = np.full(len(c), -1)
        ok = ~np.isnan(c)
        b[ok & (c >= 300)] = 4
        b[ok & (c >= 100) & (c < 300)] = 3
        b[ok & (c > -100) & (c <= 100)] = 2
        b[ok & (c >= -300) & (c <= -100)] = 1
        b[ok & (c < -300)] = 0
        b[ok & (c == -300)] = 1   # -300 itself sits in the "black is better" bucket
        return b
    ev = bucket(cp)
    assert (ev[has_eval] >= 0).all(), 'unbucketed evaluations'
    names = ['black is winning', 'black is better', 'level', 'white is better', 'white is winning']

    out = {'eval_bucket_counts_train': np.bincount(ev[tr][ev[tr] >= 0], minlength=5).tolist(),
           'eval_bucket_names': names, 'layers': {}}
    print('eval buckets (train):', dict(zip(names, out['eval_bucket_counts_train'])))
    print(f'greedy move legal (labelled rows): {legal[mv["labelled"]].mean():.4f}')

    # ---- board-only reference: one-hot true board (64x13) + bias
    A = np.zeros((n, 833), dtype=np.float32)
    A[np.arange(n)[:, None], 64 * Y + np.arange(64)] = 1
    A[:, -1] = 1

    def sub(rows, mask):
        return rows[mask[rows]]

    targets = {
        'move_to': (mv['to_sq'].astype(np.int64), 64, legal),
        'move_from': (mv['from_sq'].astype(np.int64), 64, legal),
        'move_piece': (mv['piece'].astype(np.int64) - 1, 6, legal),
        'eval': (ev, 5, has_eval),
    }
    ref = {}
    for name, (y, C, mask) in targets.items():
        a, _ = ridge(torch.from_numpy(A), y, C, sub(tr, mask), sub(va, mask), sub(te, mask))
        ytr = y[sub(tr, mask)]
        ref[name] = {'board_only_ridge': a, 'majority': float(np.bincount(ytr, minlength=C).max() / len(ytr))}
        print(f'  {name}: board-only ridge {a:.4f}  majority {ref[name]["majority"]:.4f}')
    out['references'] = ref

    X = np.load(f'{RUN}/X.npy', mmap_mode='r')
    for L in range(8):
        XL = torch.from_numpy(np.array(X[L]))
        row = {}
        for name, (y, C, mask) in targets.items():
            a, lam = ridge(XL, y, C, sub(tr, mask), sub(va, mask), sub(te, mask))
            row[name] = {'test_acc': a, 'lam': lam}
        # exact (from and to) with the two probes combined, at the rows where both are right
        row['majority'] = {k: ref[k]['majority'] for k in targets}
        row['board_only'] = {k: ref[k]['board_only_ridge'] for k in targets}
        out['layers'][str(L)] = row
        print(f'layer {L}: ' + '  '.join(f'{k} {row[k]["test_acc"]:.3f}' for k in targets), flush=True)
    json.dump(out, open(f'{RUN}/gate_move_eval.json', 'w'), indent=2)
    print('gate written')


if __name__ == '__main__':
    main()
