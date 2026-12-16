import ast, csv, os, sys, time
import numpy as np, torch, chess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt import GPT
from paths import DATA_DIR, load_meta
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
    out=[]
    k=0
    for i,ch in enumerate(s):
        if ch==' ': k+=1; continue
        if ch=='.' and i+1<len(s):
            out.append((i, states[min(k,len(states)-1)], states[min(k+1,len(states)-1)]))
    return out

N=100
seqs=[]; dots=[]; lb=[]; la=[]
with open(DATA_DIR / 'enc' / 'lichess_100mb_blocks_encoded.csv') as f:
    r=csv.reader(f); next(r)
    for row in r:
        if len(seqs)>=N: break
        toks=ast.literal_eval(row[0])[:1023]
        s=''.join(itos[t] for t in toks)
        gd=game_data(s)
        if not gd: continue
        seqs.append(toks)
        dots.append(np.array([x[0] for x in gd]))
        lb.append(np.array([x[1] for x in gd])); la.append(np.array([x[2] for x in gd]))
print('games',len(seqs),'dots',sum(len(x) for x in dots))
m=GPT.from_ckpt(str(DATA_DIR / 'ckpt8.pt'))
X={L:[] for L in range(8)}; Yb=[]; Ya=[]
t0=time.time()
for b in range(0,len(seqs),10):
    batch=seqs[b:b+10]; T=min(len(x) for x in batch)
    idx=torch.tensor([x[:T] for x in batch])
    per=[(dots[b+i][dots[b+i]<T-1], lb[b+i][dots[b+i]<T-1], la[b+i][dots[b+i]<T-1]) for i in range(len(batch))]
    pos=torch.zeros((len(batch),max(len(d) for d,_,_ in per)),dtype=torch.long)
    for i,(d,_,_) in enumerate(per): pos[i,:len(d)]=torch.tensor(d)
    with torch.inference_mode():
        _,caps=m(idx,capture_layers=list(range(8)),capture_positions=pos)
    for L in range(8):
        for i,(d,_,_) in enumerate(per): X[L].append(caps[L][i,:len(d)].float().numpy())
    for i,(d,lbv,lav) in enumerate(per): Yb.append(lbv); Ya.append(lav)
print('harvest',round(time.time()-t0))
X={L:torch.tensor(np.concatenate(v)) for L,v in X.items()}
Yb=torch.tensor(np.concatenate(Yb),dtype=torch.long); Ya=torch.tensor(np.concatenate(Ya),dtype=torch.long)
print('X',tuple(X[0].shape),'Y',tuple(Yb.shape))

def ce_probe(Xl,Y,epochs=30,lr=2e-3):
    n=len(Y); ntr=int(n*0.8)
    Xm=Xl[:ntr].mean(0); Xs=Xl[:ntr].std(0)+1e-6; Z=(Xl-Xm)/Xs
    W=torch.zeros(512,64*13,requires_grad=True); bias=torch.zeros(64*13,requires_grad=True)
    opt=torch.optim.AdamW([W,bias],lr=lr,weight_decay=1e-2)
    ztr=Z[:ntr]
    for ep in range(epochs):
        perm=torch.randperm(ntr)
        for i in range(0,ntr,4096):
            j=perm[i:i+4096]
            loss=torch.nn.functional.cross_entropy((ztr[j]@W+bias).view(-1,13), Y[j].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.inference_mode():
        pred=(Z[ntr:]@W+bias).view(-1,64,13).argmax(-1)
        truth=Y[ntr:]
        return (pred==truth).float().mean().item(), (pred==truth).all(1).float().mean().item()
for L in [0,3,5,6,7]:
    acc,ex=ce_probe(X[L],Yb); print(f'layer {L} BEFORE CE: sq {acc:.4f} exact {ex:.4f}')
acc,ex=ce_probe(X[5],Ya); print(f'layer 5 AFTER  CE: sq {acc:.4f} exact {ex:.4f}')
maj=torch.zeros(64,dtype=torch.long)
for sq in range(64): maj[sq]=torch.bincount(Yb[:int(len(Yb)*.8),sq]).argmax()
print('majority per-square acc', (maj.unsqueeze(0)==Yb[int(len(Yb)*.8):]).float().mean().item())
