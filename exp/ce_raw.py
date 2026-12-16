import os, sys, torch, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXP_DIR
torch.set_num_threads(12)
d=torch.load(str(EXP_DIR / 'harvest60.pt'), map_location='cpu', weights_only=False)
X,Y=d['X'][5], d['Y']; n=len(Y); ntr=int(n*0.8)
Z=X  # raw
def train(epochs,bs,lr,wd):
    W=torch.zeros(512,64*13,requires_grad=True); b=torch.zeros(64*13,requires_grad=True)
    opt=torch.optim.AdamW([W,b],lr=lr,weight_decay=wd)
    t0=time.time()
    for ep in range(epochs):
        perm=torch.randperm(ntr)
        for i in range(0,ntr,bs):
            j=perm[i:i+bs]
            loss=torch.nn.functional.cross_entropy((Z[j]@W+b).view(-1,13), Y[j].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
    with torch.inference_mode():
        pred=(Z[ntr:]@W+b).view(-1,64,13).argmax(-1)
        acc=(pred==Y[ntr:]).float().mean().item(); ex=(pred==Y[ntr:]).all(1).float().mean().item()
        trpred=(Z[:ntr]@W+b).view(-1,64,13).argmax(-1)
        tracc=(trpred==Y[:ntr]).float().mean().item()
    print(f'ep={epochs} bs={bs} lr={lr} wd={wd}: test sq {acc:.4f} exact {ex:.4f} | train sq {tracc:.4f} | {time.time()-t0:.0f}s')
for cfg in [(100,512,1e-3,1e-2),(300,512,1e-3,1e-2),(100,512,1e-3,0.0)]:
    train(*cfg)
