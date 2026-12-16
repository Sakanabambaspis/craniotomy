import ast, csv, os, sys, time
import numpy as np, torch, chess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt import GPT
from paths import DATA_DIR, load_meta

torch.set_num_threads(12)
meta = load_meta()
itos = meta['itos']

PIECE_TO_ONE_HOT = {-6:0,-5:1,-4:2,-3:3,-2:4,-1:5,0:6,1:7,2:8,3:9,4:10,5:11,6:12}
PIECE_TO_INT = {chess.PAWN:1, chess.KNIGHT:2, chess.BISHOP:3, chess.ROOK:4, chess.QUEEN:5, chess.KING:6}
def board_vec(board):
    v = np.zeros(64, dtype=np.int8)
    for sq in range(64):
        p = board.piece_at(sq)
        if p:
            val = PIECE_TO_INT[p.piece_type] * (1 if p.color else -1)
            v[sq] = PIECE_TO_ONE_HOT[val]
        else:
            v[sq] = 6
    return v

def parse_game(s):
    """Return dot indices (first char of white's SAN) and board label per dot (board before that move)."""
    board = chess.Board()
    states = [board_vec(board)]
    moves = s.split()
    for tok in moves:
        try:
            san = tok.split('.')[1] if '.' in tok else tok
            if not san: continue
            board.push_san(san)
            states.append(board_vec(board))
        except Exception:
            break
    dot_idx, labels = [], []
    k = 0  # spaces seen so far = completed moves
    for i, ch in enumerate(s):
        if ch == ' ':
            k += 1
        elif ch == '.':
            j = i + 1
            if j < len(s):
                dot_idx.append(j)
                labels.append(states[min(k, len(states)-1)])
    return np.array(dot_idx), np.array(labels, dtype=np.int16)

N = int(sys.argv[1]) if len(sys.argv)>1 else 400
POS_START = 25
seqs, dott, lab = [], [], []
with open(DATA_DIR / 'enc' / 'lichess_100mb_blocks_encoded.csv') as f:
    r = csv.reader(f); next(r)
    for row in r:
        if len(seqs) >= N: break
        toks = ast.literal_eval(row[0])[:1023]
        s = ''.join(itos[t] for t in toks)
        d, l = parse_game(s)
        keep = d >= 100  # skip opening dots by char index? no: use count-based below
        # use first POS_START dots skipped (per-game), matching pos_start on the indexed list
        d, l = d[POS_START:], l[POS_START:]
        if len(d) == 0: continue
        seqs.append(toks); dott.append(d); lab.append(l)
print(f'games {len(seqs)}, positions {sum(len(x) for x in dott):,}', flush=True)

model = GPT.from_ckpt(str(DATA_DIR / 'ckpt8.pt'))
layers = list(range(8))
X = {L: [] for L in layers}; Y = []
t0 = time.time()
for b in range(0, len(seqs), 16):
    batch = seqs[b:b+16]
    T = min(len(x) for x in batch)
    idx = torch.tensor([x[:T] for x in batch])
    dots = [dott[b+i][dott[b+i] < T] for i in range(len(batch))]
    pos = torch.zeros((len(batch), max(len(d) for d in dots)), dtype=torch.long)
    for i, d in enumerate(dots):
        pos[i, :len(d)] = torch.tensor(d)
    with torch.inference_mode():
        logits, caps = model(idx, capture_layers=layers, capture_positions=pos)
    for L in layers:
        h = caps[L].numpy()  # B, K, D
        for i, d in enumerate(dots):
            X[L].append(h[i, :len(d)])
    for i, d in enumerate(dots):
        Y.append(lab[b+i][:len(d)])
    if (b // 16) % 10 == 0:
        print(f'  batch {b//16} {time.time()-t0:.0f}s', flush=True)
X = {L: torch.tensor(np.concatenate(v)) for L, v in X.items()}
Y = torch.tensor(np.concatenate(Y), dtype=torch.long)
n = len(Y); ntr = int(n*0.8)
gtr = torch.zeros(n, dtype=torch.bool); gtr[:ntr] = True
print(f'positions total {n:,} train {ntr:,} test {n-ntr:,}  harvest {time.time()-t0:.0f}s', flush=True)

onehot = torch.zeros(n, 64, 13)
onehot.scatter_(2, Y.unsqueeze(-1), 1.0)

for L in [0,2,4,5,6,7]:
    Xl = X[L]
    mu = Xl[gtr].mean(0, keepdim=True); sd = Xl[gtr].std(0, keepdim=True) + 1e-6
    Xs = (Xl - mu) / sd
    A = Xs[gtr].T @ Xs[gtr] + 1e-2 * ntr * torch.eye(512)
    Bmat = Xs[gtr].T @ onehot[gtr].reshape(ntr, -1)
    W = torch.linalg.solve(A, Bmat).reshape(512, 64, 13)
    pred = (Xs[~gtr] @ W.reshape(512, -1)).reshape(-1, 64, 13).argmax(-1)
    truth = Y[~gtr]
    sq_acc = (pred == truth).float().mean().item()
    exact = (pred == truth).all(dim=1).float().mean().item()
    print(f'layer {L}: per-square acc {sq_acc:.4f}  exact-board match {exact:.4f}', flush=True)
print(f'total {time.time()-t0:.0f}s')
