import ast, csv, os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpt import GPT
from paths import DATA_DIR, load_meta
torch.set_num_threads(12)
meta = load_meta()
itos, stoi = meta['itos'], meta['stoi']
m = GPT.from_ckpt(str(DATA_DIR / 'ckpt8.pt'))

rows=[]
with open(DATA_DIR / 'enc' / 'lichess_100mb_blocks_encoded.csv') as f:
    r=csv.reader(f); next(r)
    for row in r:
        rows.append(ast.literal_eval(row[0])[:1023])
        if len(rows)>=20: break

# next-token accuracy on positions 100+
correct=tot=0; losses=[]
with torch.inference_mode():
    for toks in rows[:10]:
        idx=torch.tensor([toks])
        logits,_=m(idx)
        pred=logits[0,:-1].argmax(-1); tgt=torch.tensor(toks[1:])
        mask=torch.arange(len(pred))>=100
        correct += (pred[mask]==tgt[mask]).sum().item(); tot += mask.sum().item()
        losses.append(torch.nn.functional.cross_entropy(logits[0,100:], torch.tensor(toks[100:])).item())
print(f'next-token acc (pos>=100): {correct/tot:.4f} over {tot} tokens; loss {sum(losses)/len(losses):.4f}')

# greedy continuation from a prefix
toks = rows[0][:200]
idx = torch.tensor([toks])
with torch.inference_mode():
    for _ in range(60):
        logits,_ = m(idx[:, -1023:])
        nxt = logits[0,-1].argmax().item()
        idx = torch.cat([idx, torch.tensor([[nxt]])], dim=1)
print('prefix :', ''.join(itos[t] for t in toks[-100:]))
print('greedy :', ''.join(itos[t] for t in idx[0,-60:].tolist()))
