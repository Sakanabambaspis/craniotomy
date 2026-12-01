"""Rebuild labels_move.npz from the per-shard files.

Each shard k labelled the games k::W of the full list, in game order and position
order, so the global harvest rows it wrote are exactly the requested rows whose
game index is k (mod W), sorted. The stored `row` column was written with
shard-local offsets, so it is only used as a length/ordering check.
"""
import argparse, pickle
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--parts', nargs='+', required=True)
    ap.add_argument('--workers', type=int, required=True)
    ap.add_argument('--games', required=True)
    ap.add_argument('--rows', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    games = pickle.load(open(args.games, 'rb'))['games']
    counts = np.array([len(g['positions']) for g in games])
    off = np.concatenate([[0], np.cumsum(counts)])
    n = int(off[-1])
    game_of_row = np.repeat(np.arange(len(games)), counts)
    want = np.sort(np.load(args.rows))

    san = np.full(n, '', dtype=object)
    human = np.full(n, '', dtype=object)
    legal = np.zeros(n, dtype=bool)
    seen = np.zeros(n, dtype=bool)
    cols = {c: np.full(n, -1, dtype=np.int64) for c in ['from_sq', 'to_sq', 'piece']}

    for k, path in enumerate(args.parts):
        z = np.load(path, allow_pickle=False)
        local = z['row']
        assert np.all(np.diff(local) > 0), f'{path}: rows not strictly increasing'
        cand = want[(game_of_row[want] % args.workers) == k]
        assert len(cand) == len(local), (path, len(cand), len(local))
        assert not seen[cand].any(), 'a row was claimed twice'
        seen[cand] = True
        san[cand] = z['san']; legal[cand] = z['legal']; human[cand] = z['human']
        for c in cols:
            cols[c][cand] = z[c]
    assert seen[want].all(), 'some requested rows were never labelled'
    np.savez(args.out, san=san, legal=legal, human=human, from_sq=cols['from_sq'],
             to_sq=cols['to_sq'], piece=cols['piece'], labelled=seen)
    same = (san == human) & legal
    print(f'{seen.sum():,} rows labelled; legal greedy move {legal[want].mean():.4f}; '
          f'greedy == human move {same[want].sum() / max(legal[want].sum(), 1):.4f}')


if __name__ == '__main__':
    main()
