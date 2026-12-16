import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import EXP_DIR
torch.set_num_threads(12)
d=torch.load(str(EXP_DIR / 'harvest60.pt'), map_location='cpu', weights_only=False)
X,Y=d['X'][5], d['Y']; n=len(Y); ntr=int(n*0.8)
onehot=torch.zeros(n,64,13); onehot.scatter_(2,Y.unsqueeze(-1),1.0)
for standardize in [False, True]:
    Xl=X.clone()
    if standardize:
        mu=Xl[:ntr].mean(0); sd=Xl[:ntr].std(0)+1e-6; Xl=(Xl-mu)/sd
    XtX=Xl[:ntr].T@Xl[:ntr]; XtY=Xl[:ntr].T@onehot[:ntr].reshape(ntr,-1)
    for lam in [1e-4,1e-3,1e-2,1e-1,1.0]:
        A=XtX+lam*ntr*torch.eye(512)
        W=torch.linalg.solve(A,XtY)
        pred=(Xl[ntr:]@W).view(-1,64,13).argmax(-1)
        acc=(pred==Y[ntr:]).float().mean().item(); ex=(pred==Y[ntr:]).all(1).float().mean().item()
        print(f'std={standardize} lam={lam:g}: sq {acc:.4f} exact {ex:.4f}')
