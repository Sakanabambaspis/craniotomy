import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, pickle, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paths import RESULTS_DIR
from run_experiment import eval_probe, NAMES
torch.set_num_threads(12)
out = str(RESULTS_DIR / 'test120')
X=np.load(f'{out}/X.npy', mmap_mode='r'); Y=torch.from_numpy(np.load(f'{out}/Y.npy')).long()
M=np.load(f'{out}/meta.npz', allow_pickle=True); gid=M['game_id']; spt=M['split']
tr=torch.from_numpy(np.where(spt=='train')[0]); va=torch.from_numpy(np.where(spt=='val')[0]); te=torch.from_numpy(np.where(spt=='test')[0])
Xl=torch.from_numpy(np.array(X[5])).float()
def run(epochs=120, lr=1e-3, wd=1e-2, bs=512):
    head=nn.Linear(512,64*13); torch.manual_seed(0)
    opt=torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    best=(0,None)
    for ep in range(epochs):
        head.train(); perm=torch.randperm(len(tr))
        for i in range(0,len(tr),bs):
            j=tr[perm[i:i+bs]]
            loss=F.cross_entropy(head(Xl[j]).view(-1,13), Y[j].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        head.eval()
        with torch.inference_mode():
            pv=head(Xl[va]).view(-1,64,13).argmax(-1)
            av=(pv==Y[va]).float().mean().item()
        if av>best[0]: best=(av,{k:v.clone() for k,v in head.state_dict().items()})
    head.load_state_dict(best[1]); head.eval()
    with torch.inference_mode():
        pred=head(Xl[te]).view(-1,64,13).argmax(-1)
    print('best val',best[0])
    m=eval_probe(pred,Y[te],gid[te.numpy()],prefix='CE L5 test')
    return m,pred
m,pred=run(120)
json.dump(m,open(f'{out}/ce_l5.json','w'),indent=2)
