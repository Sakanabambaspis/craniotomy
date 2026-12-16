import ast, csv, os, sys, time
import numpy as np, torch, chess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt import GPT
from paths import DATA_DIR, EXP_DIR, load_meta, released_probe_path
torch.set_num_threads(12)
meta = load_meta()
itos = meta['itos']
P2H = {-6:0,-5:1,-4:2,-3:3,-2:4,-1:5,0:6,1:7,2:8,3:9,4:10,5:11,6:12}
P2I = {chess.PAWN:1, chess.KNIGHT:2, chess.BISHOP:3, chess.ROOK:4, chess.QUEEN:5, chess.KING:6}
def bvec(b):
    v=np.zeros(64,dtype=np.int8)
    for sq in range(64):
        p=b.piece_at(sq); v[sq]=6 if p is None else P2H[P2I[p.piece_type]*(1 if p.color else -1)]
    return v
def gd(s):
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
            out.append((i, states[min(k,len(states)-1)]))
    return out
N=60; seqs=[]; G=[]
with open(DATA_DIR / 'enc' / 'lichess_100mb_blocks_encoded.csv') as f:
    r=csv.reader(f); next(r)
    for row in r:
        if len(seqs)>=N: break
        toks=ast.literal_eval(row[0])[:1023]; s=''.join(itos[t] for t in toks); g=gd(s)
        if not g: continue
        seqs.append(toks); G.append(g)
m=GPT.from_ckpt(str(DATA_DIR / 'ckpt8.pt'))
P=torch.load(released_probe_path(5),map_location='cpu',weights_only=False)['linear_probe'].squeeze(0)
X={L:[] for L in range(8)}; Y=[]
for b in range(0,len(seqs),10):
    batch=seqs[b:b+10]; T=min(len(x) for x in batch); idx=torch.tensor([x[:T] for x in batch])
    per=[[x for x in G[b+i] if x[0]<T-1] for i in range(len(batch))]
    pos=torch.zeros((len(batch),max(len(g) for g in per)),dtype=torch.long)
    for i,g in enumerate(per): pos[i,:len(g)]=torch.tensor([x[0] for x in g])
    with torch.inference_mode(): _,caps=m(idx,capture_layers=list(range(8)),capture_positions=pos)
    for L in range(8):
        for i,g in enumerate(per): X[L].append(caps[L][i,:len(g)].float())
    for i,g in enumerate(per): Y.append(np.array([x[1] for x in g]))
Y=torch.tensor(np.concatenate(Y),dtype=torch.long)
torch.save({'X':{L:torch.cat(v) for L,v in X.items()}, 'Y':Y}, str(EXP_DIR / 'harvest60.pt'))
print('N',len(Y))
for L in range(8):
    Z=torch.cat(X[L]); logits=torch.einsum('nd,dsrc->nsrc',Z,P); pred=logits.argmax(-1).reshape(-1,64)
    print(f'saved layer-5 probe on OUR layer {L}: sq {(pred==Y).float().mean().item():.4f} exact {(pred==Y).all(1).float().mean().item():.4f}')
