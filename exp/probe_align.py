import ast, csv, os, sys, time
import numpy as np, torch, chess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt import GPT
from paths import DATA_DIR, load_meta, released_probe_path
torch.set_num_threads(12)
meta = load_meta()
itos = meta['itos']
P2H = {-6:0,-5:1,-4:2,-3:3,-2:4,-1:5,0:6,1:7,2:8,3:9,4:10,5:11,6:12}
P2I = {chess.PAWN:1, chess.KNIGHT:2, chess.BISHOP:3, chess.ROOK:4, chess.QUEEN:5, chess.KING:6}
def bvec(b):
    v=np.zeros(64,dtype=np.int8)
    for sq in range(64):
        p=b.piece_at(sq)
        v[sq]=6 if p is None else P2H[P2I[p.piece_type]*(1 if p.color else -1)]
    return v
def game_data(s):
    b=chess.Board(); states=[bvec(b)]
    for tok in s.split():
        try:
            san=tok.split('.')[1] if '.' in tok else tok
            if not san: continue
            b.push_san(san); states.append(bvec(b))
        except Exception: break
    out=[]; k=0
    for i,ch in enumerate(s):
        if ch==' ': k+=1; continue
        if ch=='.' and i+1<len(s):
            # last char of this move = char before next space (or end)
            j=i+1
            while j+1<len(s) and s[j+1]!=' ': j+=1
            out.append((i+1, j, states[min(k,len(states)-1)], states[min(k+1,len(states)-1)]))
    return out
N=60
seqs=[]; gd_all=[]
with open(DATA_DIR / 'enc' / 'lichess_100mb_blocks_encoded.csv') as f:
    r=csv.reader(f); next(r)
    for row in r:
        if len(seqs)>=N: break
        toks=ast.literal_eval(row[0])[:1023]
        s=''.join(itos[t] for t in toks)
        gd=game_data(s)
        if not gd: continue
        seqs.append(toks); gd_all.append(gd)
m=GPT.from_ckpt(str(DATA_DIR / 'ckpt8.pt'))

probe5 = torch.load(released_probe_path(5), map_location='cpu', weights_only=False)
print('probe type', type(probe5), getattr(probe5,'shape',None))
if isinstance(probe5, dict): print(probe5.keys())
P = probe5['linear_probe'].squeeze(0)
print('P shape', P.shape, 'dtype', P.dtype)
# estimate scale stats
print('P abs mean', P.abs().mean().item())

# harvest at offsets: first char of move (d0), last char (dl), and d0-1, d0+1, dl+1 (next space)
offsets = ['first','last','first_m1','first_p1','last_p1','last_m1']
X = {o: [] for o in offsets}; Yb=[]; Ya=[]
t0=time.time()
for b in range(0,len(seqs),10):
    batch=seqs[b:b+10]; T=min(len(x) for x in batch)
    idx=torch.tensor([x[:T] for x in batch])
    per=[]
    for i in range(len(batch)):
        gd=gd_all[b+i]
        gd=[g for g in gd if g[1] < T-1]
        per.append(gd)
    # positions per offset; pad
    pos={o: torch.zeros((len(batch), max(len(g) for g in per)), dtype=torch.long) for o in offsets}
    for i,gd in enumerate(per):
        for oi,o in enumerate(offsets):
            for j,(first,last,lbv,lav) in enumerate(gd):
                p = {'first':first,'last':last,'first_m1':first-1,'first_p1':first+1,'last_p1':last+1,'last_m1':last-1}[o]
                pos[o][i,j]=p
    with torch.inference_mode():
        _,caps=m(idx, capture_layers=[5], capture_positions=None)
    for o in offsets:
        for i,gd in enumerate(per):
            idxs=pos[o][i,:len(gd)]
            X[o].append(caps[5][i, idxs].float().numpy())
    for i,gd in enumerate(per):
        Yb.append(np.array([g[2] for g in gd])); Ya.append(np.array([g[3] for g in gd]))
Yb=torch.tensor(np.concatenate(Yb),dtype=torch.long); Ya=torch.tensor(np.concatenate(Ya),dtype=torch.long)
print('harvest',round(time.time()-t0),'N',len(Yb))
for o in offsets:
    Z=torch.tensor(np.concatenate(X[o]))
    # probe: logits per square = einsum d,sq,c
    logits=torch.einsum('nd,dsrc->nsrc', Z, P)
    pred=logits.argmax(-1).reshape(-1,64)
    for name,Y in [('before',Yb),('after',Ya)]:
        acc=(pred==Y).float().mean().item(); ex=(pred==Y).all(1).float().mean().item()
        print(f'{o:9s} {name:6s}: sq {acc:.4f} exact {ex:.4f}')
