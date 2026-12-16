"""Caption set v2: board caption + two new refereed statements, with question tokens.

For every position of the frozen harvest (same rows, same split as sft_data):
  board : the v1 board caption (referee: game record)
  move  : "Subject plays: Nf3."     (referee: the subject's own greedy continuation)
  eval  : "Position: white is winning."  (referee: Stockfish 17.1, depth 12, White's view)
  all   : the three in that order
Question ids: 0 all, 1 board, 2 move, 3 eval.
"""
import json, os
import numpy as np

from caption_lib import board_to_caption

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.environ.get('CRANIOTOMY_RUN', os.path.normpath(os.path.join(HERE, '..', 'results', 'run2000')))
import sys
LAYER = int(os.environ.get('CAP_LAYER', '5'))
OUT = os.path.join(HERE, 'sft_data_v2' + ('' if LAYER == 5 else f'_l{LAYER}'))
MOVE_BINS = [(1, 4), (4, 10), (10, 20), (20, 35), (35, 60), (60, 10**9)]


def eval_text(cp):
    if np.isnan(cp):
        return 'Position: unknown.'
    if cp >= 300:
        return 'Position: white is winning.'
    if cp >= 100:
        return 'Position: white is better.'
    if cp > -100:
        return 'Position: level.'
    if cp >= -300:
        return 'Position: black is better.'
    return 'Position: black is winning.'


def move_text(san, legal):
    return f'Subject plays: {san}.' if legal else 'Subject plays: none.'


def main():
    os.makedirs(OUT, exist_ok=True)
    M = np.load(f'{RUN}/meta.npz')
    Y = np.load(f'{RUN}/Y.npy')
    mv = np.load(f'{RUN}/labels_move.npz')
    cp = np.load(f'{RUN}/labels_eval.npy')
    n = len(M['split'])
    assert len(mv['legal']) == n and len(cp) == n, 'label files must cover every harvest row'
    lab = mv['labelled']
    # which rows the experiment uses (a labelled subset when the subject pass was restricted)
    lr = json.load(open(f'{RUN}/labels_rows.json'))
    uses = {s: np.searchsorted(np.flatnonzero(M['split'] == s), np.sort(np.array(lr[f'{s}_rows'])))
            for s in ['train', 'val', 'test']}
    for s, ix in uses.items():
        assert lab[np.flatnonzero(M['split'] == s)[ix]].all(), f'unlabelled {s} rows in use'
    np.save(f'{OUT}/train_rows.npy', uses['train'])
    np.save(f'{OUT}/val_rows.npy', uses['val'])
    # activations for exactly those rows at the chosen layer, plus frozen normalisation
    # (layer 5 comes from sft_data; other layers from the frozen harvest)
    X = None if LAYER == 5 else np.load(f'{RUN}/X.npy', mmap_mode='r')
    for s in ['train', 'val']:
        if LAYER == 5:
            a = np.load(f'{HERE}/sft_data/acts_{s}.npy')
        else:
            rows_s = np.flatnonzero(M['split'] == s)[uses[s]]
            a = np.array(X[LAYER, rows_s]).astype(np.float16)
        np.save(f'{OUT}/acts_{s}.npy', a[uses[s]] if LAYER == 5 else a)
    import shutil
    if LAYER == 5:
        shutil.copy(f'{HERE}/sft_data/norm_stats.npz', f'{OUT}/norm_stats.npz')
        shutil.copy(f'{HERE}/sft_data/test_eval.npz', f'{OUT}/test_eval.npz')
    else:
        tr_all = np.array(X[LAYER, np.flatnonzero(M['split'] == 'train')]).astype(np.float32)
        np.savez(f'{OUT}/norm_stats.npz', mean=tr_all.mean(0), std=tr_all.std(0) + 1e-6)
        te_rows = np.flatnonzero(M['split'] == 'test')
        np.savez(f'{OUT}/test_eval.npz', acts=np.array(X[LAYER, te_rows]).astype(np.float16),
                 labels=Y[te_rows], game=M['game_id'][te_rows],
                 move_num=M['move_num'][te_rows], material=M['material'][te_rows])
    v1 = {s: [json.loads(l)['caption'] for l in open(f'{HERE}/sft_data/captions_{s}.jsonl')]
          for s in ['train', 'val', 'test']}
    for s in ['train', 'val', 'test']:
        rows = np.flatnonzero(M['split'] == s)
        caps = []
        for r in rows:
            b = v1[s][len(caps)]
            assert b == board_to_caption(Y[r]), 'v1 captions and harvest rows are misaligned'
            m = move_text(str(mv['san'][r]), bool(mv['legal'][r]))
            e = eval_text(cp[r])
            caps.append({'board': b, 'move': m, 'eval': e, 'all': f'{b} {m} {e}'})
        json.dump(caps, open(f'{OUT}/caps_{s}.json', 'w'))
        np.savez(f'{OUT}/labels_move_{s}.npz', san=mv['san'][rows].astype('<U12'), legal=mv['legal'][rows],
                 human=mv['human'][rows].astype('<U12'), from_sq=mv['from_sq'][rows], to_sq=mv['to_sq'][rows],
                 piece=mv['piece'][rows], move_num=M['move_num'][rows], game_id=M['game_id'][rows])
        np.save(f'{OUT}/labels_eval_{s}.npy', cp[rows])
        print(s, len(rows), 'positions; sample all-caption:', caps[0]['all'])
    tr = np.flatnonzero(M['split'] == 'train')[uses['train']]
    legal_tr = tr[mv['legal'][tr]]
    vals, counts = np.unique(mv['san'][legal_tr], return_counts=True)
    const = {}
    mnum = M['move_num'][legal_tr]
    const['overall'] = str(vals[counts.argmax()])
    for lo, hi in MOVE_BINS:
        k = (mnum >= lo) & (mnum < hi)
        v, c = np.unique(mv['san'][legal_tr][k], return_counts=True)
        const[f'{lo}-{hi if hi < 10**9 else "+"}'] = str(v[c.argmax()])
    ev_tr = [eval_text(c) for c in cp[tr]]
    ev_vals, ev_counts = np.unique(ev_tr, return_counts=True)
    manifest = {
        'layer': LAYER, 'n_train': int((M['split'] == 'train').sum()),
        'n_val': int((M['split'] == 'val').sum()), 'n_test': int((M['split'] == 'test').sum()),
        'labelled_rows': int(lab.sum()), 'rows_total': int(n),
        'train_rows_used': int(len(uses['train'])), 'val_rows_used': int(len(uses['val'])),
        'greedy_move_legal_rate': float(mv['legal'][lab].mean()),
        'eval_evaluated_rate': float((~np.isnan(cp)).mean()),
        'eval_bucket_counts_train': dict(zip(ev_vals.tolist(), ev_counts.tolist())),
        'eval_majority_train': str(ev_vals[ev_counts.argmax()]),
        'constant_move_train': const,
        'stockfish': 'Stockfish 17.1, depth 12, centipawns from White\'s point of view; '
                     'buckets at -300/-100/+100/+300, mate = 100000 - n',
        'referees': {'board': 'game record (python-chess replay)',
                     'move': "the subject's own greedy character continuation from the dot",
                     'eval': 'Stockfish on the true board'},
    }
    json.dump(manifest, open(f'{OUT}/manifest.json', 'w'), indent=2)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
