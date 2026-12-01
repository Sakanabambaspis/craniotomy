"""Extra per-position labels for the frozen harvest (row order = meta.npz order).

  --part subject : the subject's own move at each white-to-move position, by greedy
                   character continuation from the dot, and whether it is legal.
  --part sf      : Stockfish evaluation (centipawns, White's point of view) of the
                   true board.

Both only read games.pkl; nothing in results/run2000 is modified.
"""
import argparse, os, pickle, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.path.join(HERE, 'results', 'run2000')
REPO = os.path.join(HERE, '..', 'repo')
STOCKFISH = os.path.join(HERE, 'tools', 'stockfish', 'stockfish', 'stockfish-ubuntu-x86-64-avx2')
SF_DEPTH = 12


def san_list(tokens, itos):
    """SANs in ply order, following parse_positions (stops at the first illegal one)."""
    import chess
    s = ''.join(itos[t] for t in tokens)
    out = []
    for tok in s.split():
        tok = tok.lstrip(';')
        if not tok:
            continue
        san = tok.split('.')[1] if '.' in tok else tok
        if not san:
            continue
        out.append(san)
    return out


def replay(games, itos):
    """For every position (in harvest order): the board it was taken at, and the
    SAN the human actually played there. Returns list of (board, human_san)."""
    import chess
    rows = []
    for g in games:
        board = chess.Board()
        sans = san_list(g['tokens'], itos)
        si = 0
        for p in g['positions']:
            while board.ply() < p['ply'] and si < len(sans):
                try:
                    board.push_san(sans[si])
                except Exception:
                    break
                si += 1
            assert board.ply() == p['ply'], 'replay desync'
            human = None
            if si < len(sans):
                try:
                    human = board.san(board.parse_san(sans[si]))
                except Exception:
                    human = None
            rows.append((board.copy(), human))
    return rows


def row_offsets(games):
    """Global harvest row of each game's first position (rows follow games in order)."""
    off = np.zeros(len(games) + 1, dtype=np.int64)
    for i, g in enumerate(games):
        off[i + 1] = off[i] + len(g['positions'])
    return off


def run_subject(games, itos, ckpt, threads, tag='', want=None, game_off=None):
    """want: set of global harvest rows to label (None = every position).
    game_off: global harvest row of each game's first position (defaults to this list's own)."""
    import torch, chess
    torch.set_num_threads(threads)
    from gpt import GPT
    model = GPT.from_ckpt(ckpt)
    boards = replay(games, itos)
    off = row_offsets(games) if game_off is None else np.asarray(game_off)
    row, legal, human = [], [], []
    san_greedy, from_sq, to_sq, piece = [], [], [], []
    t0 = time.time()
    r = 0
    for gi, g in enumerate(games):
        toks = g['tokens']
        past, t = None, 0
        for pj, p in enumerate(g['positions']):
            board, h = boards[r]
            d = p['dot']
            needed = want is None or (off[gi] + pj) in want
            with torch.inference_mode():
                logits, past = model.forward_kv(torch.tensor([toks[t:d + 1]]), past=past, start=t)
                t = d + 1
                if gi == 0 and r == 0:   # cache correctness check against the plain forward
                    ref, _ = model(torch.tensor([toks[:d + 1]]))
                    assert torch.allclose(ref[0, -1], logits[0, -1], atol=1e-4)
                if not needed:
                    r += 1
                    continue
                nxt = int(logits[0, -1].argmax())
                chars, kv, start = [], past, t
                while itos[nxt] not in ' ;' and len(chars) < 8:
                    chars.append(itos[nxt])
                    logits, kv = model.forward_kv(torch.tensor([[nxt]]), past=kv, start=start)
                    start += 1
                    nxt = int(logits[0, -1].argmax())
            text = ''.join(chars)
            row.append(off[gi] + pj)
            san_greedy.append(text)
            human.append(h or '')
            try:
                mv = board.parse_san(text)
                legal.append(True)
                from_sq.append(mv.from_square); to_sq.append(mv.to_square)
                piece.append(board.piece_type_at(mv.from_square))
            except Exception:
                legal.append(False); from_sq.append(-1); to_sq.append(-1); piece.append(-1)
            r += 1
        if gi % 100 == 0:
            print(f'  {tag}game {gi}/{len(games)}  labelled {len(row):,}  {time.time()-t0:.0f}s', flush=True)
    return dict(row=np.array(row, dtype=np.int64), san=np.array(san_greedy), legal=np.array(legal),
                human=np.array(human), from_sq=np.fromiter(from_sq, int, len(from_sq)),
                to_sq=np.fromiter(to_sq, int, len(to_sq)), piece=np.fromiter(piece, int, len(piece)))


def _subject_shard(args):
    games, itos, ckpt, threads, tag, want, path, game_off = args
    out = run_subject(games, itos, ckpt, threads, tag, want, game_off)
    np.savez(path, **out)          # saved by the worker itself, before any merging
    return path


def save_move(parts, n):
    """Merge shard files into full-length arrays (unlabelled rows keep placeholders)."""
    cols = {k: np.zeros(n, dtype=np.int64) for k in ['row', 'from_sq', 'to_sq', 'piece']}
    cols['row'][:] = np.arange(n)
    for c in ['from_sq', 'to_sq', 'piece']:
        cols[c][:] = -1
    san = np.full(n, '', dtype=object); legal = np.zeros(n, dtype=bool); human = np.full(n, '', dtype=object)
    seen = np.zeros(n, dtype=bool)
    for path in parts:
        z = np.load(path, allow_pickle=False)
        rr = z['row']
        assert not seen[rr].any(), 'a row was labelled twice'
        seen[rr] = True
        san[rr] = z['san']; legal[rr] = z['legal']; human[rr] = z['human']
        for c in ['from_sq', 'to_sq', 'piece']:
            cols[c][rr] = z[c]
    np.savez(os.path.join(RUN, 'labels_move.npz'), san=np.asarray(san, dtype='<U12'), legal=legal, human=np.asarray(human, dtype='<U12'), from_sq=cols['from_sq'],
             to_sq=cols['to_sq'], piece=cols['piece'], labelled=seen)
    same = (san == human) & legal
    print(f'subject labels: {seen.sum():,}/{n:,} rows labelled, legal greedy move {legal[seen].mean():.4f}, '
          f'greedy == human move {same.sum() / max(legal.sum(), 1):.4f}')


def _sf_chunk(args):
    fens, depth, path = args
    import chess, chess.engine
    out = np.full(len(fens), np.nan)
    eng = chess.engine.SimpleEngine.popen_uci(path)
    eng.configure({'Threads': 1, 'Hash': 64})
    try:
        for i, fen in enumerate(fens):
            try:
                info = eng.analyse(chess.Board(fen), chess.engine.Limit(depth=depth))
                sc = info['score'].white()
                out[i] = sc.score(mate_score=100000)
            except Exception:
                pass
    finally:
        eng.quit()
    return out


def run_sf(games, itos, workers, limit=None):
    from concurrent.futures import ProcessPoolExecutor
    boards = replay(games, itos)
    fens = [b.fen() for b, _ in boards][:limit]
    n = len(fens)
    step = 200
    chunks = [(fens[i:i + step], SF_DEPTH, STOCKFISH) for i in range(0, n, step)]
    t0 = time.time()
    out = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, res in enumerate(ex.map(_sf_chunk, chunks)):
            out.append(res)
            if k % 20 == 0:
                done = sum(len(o) for o in out)
                print(f'  {done:,}/{n:,}  {time.time()-t0:.0f}s', flush=True)
    cp = np.concatenate(out) if out else np.array([])
    np.save(os.path.join(RUN, 'labels_eval.npy'), cp)
    ok = ~np.isnan(cp)
    print(f'stockfish depth {SF_DEPTH}: {ok.sum():,}/{n:,} evaluated; cp quantiles '
          f'{np.percentile(cp[ok], [5, 25, 50, 75, 95]).round(0) if ok.any() else None}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--part', choices=['subject', 'sf'], required=True)
    ap.add_argument('--ckpt', default=os.path.join(HERE, 'data', 'ckpt8.pt'))
    ap.add_argument('--threads', type=int, default=6)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--limit', type=int, default=None, help='only the first N positions (timing test)')
    ap.add_argument('--rows', default=None, help='npy of harvest rows to label with the subject (default: all)')
    ap.add_argument('--bench', type=int, default=None, help='subject: only the first N games (timing test)')
    args = ap.parse_args()
    d = pickle.load(open(os.path.join(RUN, 'games.pkl'), 'rb'))
    games = d['games']
    meta = np.load(os.path.join(RUN, 'meta.npz'))
    itos = pickle.load(open(os.path.join(REPO, 'models', 'meta.pkl'), 'rb'))['itos']
    npos = sum(len(g['positions']) for g in games)
    assert npos == len(meta['dot']), (npos, len(meta['dot']))
    if args.part == 'subject':
        n = len(meta['dot'])
        if args.bench:
            save_move_part = run_subject(games[:args.bench], itos, args.ckpt, args.threads)
            print('labelled', len(save_move_part['row']), 'positions; sample moves:', save_move_part['san'][:8])
            return
        want = None
        if args.rows:
            want = set(np.load(args.rows).tolist())
            print(f'labelling {len(want):,} requested rows of {n:,}')
        # interleave games across processes; each worker saves its own file
        from concurrent.futures import ProcessPoolExecutor
        shards = [games[k::args.workers] for k in range(args.workers)]
        off_all = row_offsets(games)
        gidx = np.arange(len(games))
        offsets = [off_all[gidx[k::args.workers]] for k in range(args.workers)]   # GLOBAL row of each shard game
        paths = [os.path.join(RUN, f'labels_move_part{k}.npz') for k in range(args.workers)]
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(_subject_shard, [(sh, itos, args.ckpt, args.threads, f'[shard {k}] ', want, paths[k],
                                          offsets[k]) for k, sh in enumerate(shards)]))
        save_move(paths, n)
        for p_ in paths:
            os.remove(p_)
    else:
        run_sf(games, itos, args.workers, args.limit)


if __name__ == '__main__':
    main()
