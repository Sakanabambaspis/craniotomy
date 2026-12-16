import argparse, csv, json, math, os, pickle, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import chess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt import GPT
from paths import DATA_DIR, RESULTS_DIR, load_meta

torch.set_num_threads(12)
NAMES = ['bk','bq','br','bb','bn','bp','.','wp','wn','wb','wr','wq','wk']
P2H = {-6:0,-5:1,-4:2,-3:3,-2:4,-1:5,0:6,1:7,2:8,3:9,4:10,5:11,6:12}
P2I = {chess.PAWN:1, chess.KNIGHT:2, chess.BISHOP:3, chess.ROOK:4, chess.QUEEN:5, chess.KING:6}

def bvec(board):
    v = np.zeros(64, dtype=np.int8)
    for sq in range(64):
        p = board.piece_at(sq)
        v[sq] = 6 if p is None else P2H[P2I[p.piece_type] * (1 if p.color else -1)]
    return v

def bvec_prev(board):
    if not board.move_stack:
        return None
    b = board.copy(); b.pop()
    return bvec(b)

def parse_positions(s):
    """s <= 1023 chars, starts with ';'. Returns positions at dots (white to move)."""
    dots = []
    k = 0
    for i, ch in enumerate(s):
        if ch == ' ':
            k += 1
        elif ch == '.':
            ms = i + 1
            me = s.find(' ', ms)
            if me == -1: me = len(s)
            if ms >= len(s) or me <= ms: continue
            dots.append((i, ms, me, k))
    board = chess.Board()
    labels = {}
    def rec(kk):
        labels[kk] = (bvec(board), bvec_prev(board), len(board.piece_map()))
    rec(0)
    ply = 0
    for tok in s.split():
        tok = tok.lstrip(';')
        if not tok: continue
        san = tok.split('.')[1] if '.' in tok else tok
        if not san: continue
        try: board.push_san(san)
        except Exception: break
        ply += 1
        if ply % 2 == 0: rec(ply)
    out = []
    for (dot, ms, me, k) in dots:
        if k not in labels or k % 2 != 0: continue
        if me > 1023 or dot > 1022: continue
        lab, prev, material = labels[k]
        out.append({'dot':dot,'mstart':ms,'mend':me,'ply':k,'label':lab,
                    'prev':prev,'material':material})
    return out

def load_games(n, seed, path=None, stoi=None):
    if path is None:
        path = str(DATA_DIR / 'raw' / 'lichess_100mb.csv')
    if stoi is None:
        stoi = load_meta()['stoi']
    rows = []
    with open(path) as f:
        r = csv.reader(f); next(r)
        for row in r:
            rows.append(row[3])
    rng = random.Random(seed)
    idx = list(range(len(rows))); rng.shuffle(idx)
    games = []; skipped = 0; tried = 0
    for i in idx:
        if len(games) >= n: break
        tried += 1
        t = rows[i]
        s = ';' + t
        if len(s) > 1023: s = s[:1023]
        try:
            toks = [stoi[c] for c in s]
        except KeyError:
            skipped += 1; continue
        pos = parse_positions(s)
        if len(pos) < 10:
            skipped += 1; continue
        games.append({'gid': i, 'tokens': toks, 'positions': pos})
    print(f'loaded {len(games)} games, tried {tried}, skipped {skipped}')
    return games, skipped

def split_games(games, seed):
    gids = [g['gid'] for g in games]
    rng = random.Random(seed + 1); rng.shuffle(gids)
    n = len(gids); ntr = int(0.7*n); nval = int(0.15*n)
    tr = set(gids[:ntr]); va = set(gids[ntr:ntr+nval]); te = set(gids[ntr+nval:])
    return tr, va, te

def harvest(games, out_dir, split, batch_size=16, ckpt=None):
    if ckpt is None:
        ckpt = str(DATA_DIR / 'ckpt8.pt')
    os.makedirs(out_dir, exist_ok=True)
    model = GPT.from_ckpt(ckpt)
    Xl = {L: [] for L in range(8)}
    Y, PV, has_prev = [], [], []
    gid_a, move_a, mat_a, surp_a, mlen_a, ent_a, dot_a, split_a = [], [], [], [], [], [], [], []
    t0 = time.time(); npos = 0
    for b in range(0, len(games), batch_size):
        batch = games[b:b+batch_size]
        B = len(batch)
        idx = torch.zeros((B, 1023), dtype=torch.long)
        for i, g in enumerate(batch):
            idx[i, :len(g['tokens'])] = torch.tensor(g['tokens'])
        K = max(len(g['positions']) for g in batch)
        pos = torch.zeros((B, K), dtype=torch.long)
        for i, g in enumerate(batch):
            pos[i, :len(g['positions'])] = torch.tensor([p['dot'] for p in g['positions']])
        with torch.inference_mode():
            logits, caps = model(idx, capture_layers=list(range(8)), capture_positions=pos)
        logp = F.log_softmax(logits.float(), dim=-1)
        for i, g in enumerate(batch):
            kpos = len(g['positions'])
            for L in range(8):
                Xl[L].append(caps[L][i, :kpos].half().cpu())
            for p in g['positions']:
                Y.append(p['label'])
                pv = p['prev']
                has_prev.append(pv is not None)
                PV.append(pv if pv is not None else np.zeros(64, dtype=np.int8))
                s = 0.0
                for q in range(p['mstart'], p['mend']):
                    s += -logp[i, q-1, g['tokens'][q]].item()
                mlen = p['mend'] - p['mstart']
                surp_a.append(s / max(mlen,1)); mlen_a.append(mlen)
                ent_a.append(-(logp[i, p['dot']].exp() * logp[i, p['dot']]).sum().item())
                gid_a.append(g['gid']); move_a.append(p['ply']//2 + 1)
                mat_a.append(p['material']); dot_a.append(p['dot'])
                split_a.append('train' if g['gid'] in split[0] else 'val' if g['gid'] in split[1] else 'test')
                npos += 1
        if (b // batch_size) % 10 == 0:
            print(f'  batch {b//batch_size}/{(len(games)+batch_size-1)//batch_size}  {time.time()-t0:.0f}s  pos {npos:,}', flush=True)
    print(f'harvest done {time.time()-t0:.0f}s, positions {npos:,}')
    X = np.stack([torch.cat(Xl[L]).numpy() for L in range(8)])  # (8,N,512) fp16
    Y = np.stack(Y).astype(np.int8); PV = np.stack(PV).astype(np.int8)
    np.save(f'{out_dir}/X.npy', X)
    np.save(f'{out_dir}/Y.npy', Y)
    np.save(f'{out_dir}/prev.npy', PV)
    meta = dict(game_id=np.array(gid_a), move_num=np.array(move_a), material=np.array(mat_a),
                surprisal=np.array(surp_a, dtype=np.float32), move_len=np.array(mlen_a),
                entropy=np.array(ent_a, dtype=np.float32), dot=np.array(dot_a),
                has_prev=np.array(has_prev), split=np.array(split_a))
    np.savez(f'{out_dir}/meta.npz', **meta)
    print('saved', out_dir, 'X', X.shape, 'Y', Y.shape)

def board_str(v):
    rows = []
    for r in range(7, -1, -1):
        rows.append(' '.join(NAMES[v[r*8+c]] for c in range(8)))
    return '\n'.join(rows)

def fit_ridge(Xtr, Ytr, Xval, Yval, lambdas=(1e-5,1e-4,1e-3,1e-2)):
    n = len(Ytr)
    Xm = Xtr.mean(0, keepdim=True)
    Xc = Xtr - Xm; Xv = Xval - Xm
    XtX = Xc.T @ Xc
    Bmat = torch.zeros(512, 64, 13)
    ymeans = []
    for s in range(64):
        y = F.one_hot(Ytr[:, s], 13).float()
        ym = y.mean(0); ymeans.append(ym)
        Bmat[:, s, :] = Xc.T @ (y - ym)
    ym_all = torch.stack(ymeans)
    best = None
    for lam in lambdas:
        A = XtX + lam * n * torch.eye(512)
        W = torch.linalg.solve(A, Bmat.reshape(512, -1)).reshape(512, 64, 13)
        pred = (torch.einsum('nd,dsk->nsk', Xv, W) + ym_all).argmax(-1)
        acc = (pred == Yval).float().mean().item()
        print(f'    ridge lam={lam:g} val sq={acc:.4f}')
        if best is None or acc > best[0]: best = (acc, lam, W, ym_all)
    return best

def eval_probe(pred, Y, gids, prefix=''):
    n = len(Y)
    per_sq = (pred == Y).float().mean(0)
    sq = per_sq.mean().item()
    exact = (pred == Y).all(1).float().mean().item()
    ham = (pred != Y).sum(1).float().mean().item()
    per_class = {}
    for c in range(13):
        m = Y == c
        if m.sum() > 0:
            per_class[NAMES[c]] = (pred[m] == c).float().mean().item()
    # bootstrap by game
    ug = np.unique(gids); rng = np.random.default_rng(0)
    bs_sq, bs_ex = [], []
    for _ in range(200):
        samp = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([np.where(gids == g)[0] for g in samp])
        bs_sq.append((pred[idx] == Y[idx]).float().mean().item())
        bs_ex.append((pred[idx] == Y[idx]).all(1).float().mean().item())
    print(f'{prefix} sq={sq:.4f} [{np.percentile(bs_sq,2.5):.4f},{np.percentile(bs_sq,97.5):.4f}] '
          f'exact={exact:.4f} [{np.percentile(bs_ex,2.5):.4f},{np.percentile(bs_ex,97.5):.4f}] hamming={ham:.2f}')
    print(f'{prefix} per-class: ' + ' '.join(f'{k}:{v:.3f}' for k,v in per_class.items()))
    return dict(per_square=sq, exact=exact, hamming=ham,
                per_square_ci=[float(np.percentile(bs_sq,2.5)), float(np.percentile(bs_sq,97.5))],
                exact_ci=[float(np.percentile(bs_ex,2.5)), float(np.percentile(bs_ex,97.5))],
                per_class=per_class, per_square_grid=per_sq.tolist())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', default=str(RESULTS_DIR / 'run2000'))
    ap.add_argument('--ckpt', default=str(DATA_DIR / 'ckpt8.pt'))
    ap.add_argument('--skip-load', action='store_true',
                    help='reuse the frozen games.pkl sample/split (never re-sample)')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(f'{args.out}/X.npy'):
        print('X.npy already exists; harvest refused (delete it to redo)'); return
    if args.skip_load and os.path.exists(f'{args.out}/games.pkl'):
        d = pickle.load(open(f'{args.out}/games.pkl','rb'))
        games, split = d['games'], d['split']
        print(f'reusing frozen sample: {len(games)} games, seed {args.seed}')
    else:
        games, skipped = load_games(args.n, args.seed)
        split = split_games(games, args.seed)
        with open(f'{args.out}/games.pkl','wb') as f:
            pickle.dump({'games': games, 'split': split, 'skipped': skipped}, f)
    harvest(games, args.out, split, ckpt=args.ckpt)

if __name__ == '__main__':
    main()
