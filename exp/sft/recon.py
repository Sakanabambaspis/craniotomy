"""AR reconstructor: caption -> activation. Train, then one test pass with
baselines and the round trip scored against board truth.

Channel test (Gate A): truth caption -> x_hat -> probe decode -> board.
Round trip:          x -> verbalizer caption -> x_hat -> probe decode -> board.
Baselines:           train mean (FVE = 0), ridge from the one-hot board.
Test games are opened once, here, after best-on-val is fixed.
"""
import argparse, json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Verbalizer, QWEN
from caption_lib import board_to_caption, caption_to_claims, BLANK, MAT_RE

RUN = os.environ.get('CRANIOTOMY_RUN', os.path.normpath(os.path.join(HERE, '..', 'results', 'run2000')))
TARGET_MODULES = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']


class Reconstructor(nn.Module):
    """Hidden state -> head -> (normalised) activation."""

    def __init__(self, model_name=QWEN, d_act=512, lora_r=32, lora_alpha=64,
                 dtype=torch.bfloat16, tiny=False, pool='last', head_type='linear'):
        super().__init__()
        from peft import LoraConfig, get_peft_model
        self.tiny = tiny
        self.pool = pool
        self.head_type = head_type
        self.d_act = d_act
        if tiny:
            from transformers import GPT2Config, GPT2LMHeadModel
            from model import CharTokenizer
            cfg = GPT2Config(n_embd=64, n_layer=2, n_head=4, n_positions=256,
                             vocab_size=96, resid_pdrop=0.0, attn_pdrop=0.0)
            self.lm = GPT2LMHeadModel(cfg)
            self.tokenizer = CharTokenizer()
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.lm = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = 'right'   # last real token = caption end
            self.lm = get_peft_model(self.lm, LoraConfig(
                r=lora_r, lora_alpha=lora_alpha, lora_dropout=0.05,
                target_modules=TARGET_MODULES, task_type='CAUSAL_LM'))
        self.d_model = self.lm.config.hidden_size
        self.head = self._make_head(head_type)

    def _make_head(self, head_type):
        if head_type == 'mlp':
            return nn.Sequential(
                nn.Linear(self.d_model, self.d_model),
                nn.GELU(),
                nn.Linear(self.d_model, self.d_act),
            )
        return nn.Linear(self.d_model, self.d_act)

    def forward(self, ids, mask):
        """ids/mask: (B,L) caption tokens -> (B,512) normalised activation prediction."""
        out = self.lm(input_ids=ids, attention_mask=mask, output_hidden_states=True)
        h = out.hidden_states[-1]
        if self.pool == 'mean':
            m = mask.unsqueeze(-1).float()
            pooled = (h.float() * m).sum(1) / m.sum(1).clamp(min=1.0)
        else:
            last = mask.sum(1) - 1
            pooled = h[torch.arange(len(last), device=h.device), last].float()
        return self.head(pooled)

    def trainable_parameters(self):
        return list(self.head.parameters()) + [p for p in self.lm.parameters() if p.requires_grad]

    def save(self, out_dir):
        os.makedirs(out_dir, exist_ok=True)
        torch.save({'head': self.head.state_dict(), 'pool': self.pool, 'head_type': self.head_type},
                   f'{out_dir}/recon_head.pt')
        if not self.tiny:
            self.lm.save_pretrained(f'{out_dir}/adapters')

    def load(self, out_dir, is_trainable=False):
        ck = torch.load(f'{out_dir}/recon_head.pt', map_location='cpu', weights_only=False)
        self.pool = ck.get('pool', 'last')
        ht = ck.get('head_type', 'linear')
        if ht != self.head_type:
            dev = next(self.head.parameters()).device
            self.head_type = ht
            self.head = self._make_head(ht).to(dev)
        self.head.load_state_dict(ck['head'])
        for p in self.head.parameters():
            p.requires_grad_(is_trainable or not self.tiny)
        if not self.tiny:
            from peft import PeftModel
            base = self.lm.unload() if hasattr(self.lm, 'unload') else self.lm
            self.lm = PeftModel.from_pretrained(base, f'{out_dir}/adapters',
                                                is_trainable=is_trainable)


def batches(n, bs, seed, epochs):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for i in range(0, n, bs):
            yield idx[i:i + bs]


def fve(zp, zt):
    """Fraction of (normalised) squared deviation from the train mean explained."""
    return 1.0 - ((zp - zt) ** 2).sum().item() / (zt ** 2).sum().item()


def labels_from_captions(cap_list):
    """Board labels (N,64) recovered by parsing captions (parse is exact)."""
    out = np.full((len(cap_list), 64), BLANK, dtype=np.int64)
    for i, c in enumerate(cap_list):
        claims, _ = caption_to_claims(c)
        for sq, cl in claims.items():
            out[i, sq] = cl
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='sft_data')
    ap.add_argument('--out', default='runs/ar_sft')
    ap.add_argument('--av_ckpt', default='runs/clean50k/best')
    ap.add_argument('--av_model', default=QWEN)
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--model', default=QWEN)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--accum', type=int, default=1)
    ap.add_argument('--lr_head', type=float, default=1e-3)
    ap.add_argument('--lr_lm', type=float, default=1e-4)
    ap.add_argument('--max_steps', type=int, default=3000)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--eval_every', type=int, default=250)
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--skip_train', action='store_true', help='evaluate an existing checkpoint')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--pool', choices=['last', 'mean'], default='last')
    ap.add_argument('--head_type', choices=['linear', 'mlp'], default='linear')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    fp16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8
    dtype = torch.float32 if dev == 'cpu' else (torch.float16 if fp16 else torch.bfloat16)
    print(f'device: {dev}  dtype: {dtype}  tiny: {args.tiny}', flush=True)

    acts = {s: np.load(f'{args.data}/acts_{s}.npy').astype(np.float32)
            for s in ['train', 'val', 'test']}
    if os.path.exists(f'{args.data}/caps_train.json'):   # question-token caption set: use the 'all' line
        caps = {s: [c['all'] for c in json.load(open(f'{args.data}/caps_{s}.json'))]
                for s in ['train', 'val', 'test']}
    else:
        caps = {s: [json.loads(l)['caption'] for l in open(f'{args.data}/captions_{s}.jsonl')]
                for s in ['train', 'val', 'test']}
    for s_ in ['train', 'val']:
        if os.path.exists(f'{args.data}/{s_}_rows.npy'):
            ix_ = np.load(f'{args.data}/{s_}_rows.npy')
            if len(acts[s_]) != len(ix_):   # activations may already be the subset
                acts[s_] = acts[s_][ix_]
            caps[s_] = [caps[s_][j] for j in ix_]
    ns = np.load(f'{args.data}/norm_stats.npz')
    mean, std = ns['mean'].astype(np.float32), ns['std'].astype(np.float32)

    model = Reconstructor(model_name=args.model, dtype=dtype, tiny=args.tiny,
                          pool=args.pool, head_type=args.head_type).to(dev)
    tok = model.tokenizer
    maxlen = 256 if args.tiny else 160

    def encode(batch_texts):
        enc = tok(batch_texts, return_tensors='pt', padding=True, truncation=True, max_length=maxlen)
        return enc['input_ids'].to(dev), enc['attention_mask'].to(dev)

    def fwd(ids, mask):
        with torch.autocast(dev, dtype=dtype, enabled=dev == 'cuda'):
            return model(ids, mask)

    def znorm(split, idx):
        return torch.from_numpy((acts[split][idx] - mean) / std)

    def evaluate(split):
        model.eval()
        Z, P = [], []
        with torch.inference_mode():
            for i in range(0, len(caps[split]), args.bs):
                rows = list(range(i, min(i + args.bs, len(caps[split]))))
                ids, mask = encode([caps[split][j] for j in rows])
                Z.append(znorm(split, rows))
                P.append(fwd(ids, mask).cpu())
        model.train()
        zt, zp = torch.cat(Z), torch.cat(P)
        return ((zp - zt) ** 2).mean().item(), fve(zp, zt)

    scaler = torch.amp.GradScaler(dev, enabled=fp16)
    if not args.skip_train:
        os.makedirs(args.out, exist_ok=True)
        json.dump(vars(args), open(f'{args.out}/train_args.json', 'w'), indent=2)
        opt = torch.optim.AdamW([{'params': model.head.parameters(), 'lr': args.lr_head},
                                 {'params': [p for p in model.lm.parameters() if p.requires_grad],
                                  'lr': args.lr_lm}], weight_decay=0.01)
        n_micro = min(args.max_steps, args.epochs * math.ceil(len(caps['train']) / args.bs))
        sched = torch.optim.lr_scheduler.OneCycleLR(
            opt, max_lr=[args.lr_head, args.lr_lm], total_steps=max(1, n_micro // args.accum),
            pct_start=0.03, anneal_strategy='cos')
        curve = open(f'{args.out}/curve.jsonl', 'a')
        best_val, step, t0 = math.inf, 0, time.time()
        model.train()
        for idx in batches(len(caps['train']), args.bs, args.seed, args.epochs):
            if step >= args.max_steps:
                break
            ids, mask = encode([caps['train'][j] for j in idx])
            loss = ((fwd(ids, mask) - znorm('train', idx).to(dev)) ** 2).mean()
            scaler.scale(loss / args.accum).backward()
            if step % args.accum == args.accum - 1:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
            if step % 100 == 0:
                curve.write(json.dumps({'step': step, 'train_mse': loss.item(),
                                        'elapsed': time.time() - t0}) + '\n')
                curve.flush()
                print(f'step {step} mse {loss.item():.4f} {time.time()-t0:.0f}s', flush=True)
            if step % args.eval_every == 0 or step == args.max_steps - 1:
                vmse, vfve = evaluate('val')
                curve.write(json.dumps({'step': step, 'val_mse': vmse, 'val_fve': vfve}) + '\n')
                curve.flush()
                print(f'  VAL step {step} mse {vmse:.4f} fve {vfve:.4f}', flush=True)
                if vmse < best_val:
                    best_val = vmse
                    model.save(f'{args.out}/best')
            step += 1
        model.save(f'{args.out}/final')
        print(f'done. best val mse {best_val:.4f}', flush=True)
        model.load(f'{args.out}/best')
    else:
        # training saved under <out>/best; accept either that or a directory holding the weights
        ck = args.out if os.path.exists(f'{args.out}/recon_head.pt') else f'{args.out}/best'
        model.load(ck)
    model.eval()

    # ---------------- single test pass ----------------
    T = np.load(f'{args.data}/test_eval.npz')
    rng = np.random.default_rng(args.seed)   # same draw as gen_verify.py
    sel = rng.choice(len(T['acts']), size=min(args.n, len(T['acts'])), replace=False)
    X = torch.from_numpy(acts['test'][sel]).to(dev)
    labels = T['labels'][sel]
    zt = znorm('test', sel)
    assert np.array_equal(labels_from_captions([caps['test'][r] for r in sel]), labels), 'caption/label mismatch'

    p = torch.load(f'{RUN}/probe_L5.pt', map_location='cpu', weights_only=False)
    Xm = torch.from_numpy(acts['train'].mean(0)).to(dev)
    W, ym = p['W'].to(dev), p['ym'].to(dev)
    tmean, tstd = torch.from_numpy(mean).to(dev), torch.from_numpy(std).to(dev)

    def decode(xraw):
        return (torch.einsum('nd,dsk->nsk', xraw - Xm, W) + ym).argmax(-1).cpu().numpy()

    def denorm(z):
        return z.to(dev) * tstd + tmean

    def board_scores(pred):
        t = np.asarray(labels)
        occ = t != BLANK
        return {'sq': float((pred == t).mean()),
                'sq_occupied': float((pred[occ] == t[occ]).mean()),
                'exact': float((pred == t).all(1).mean())}

    def z_of(z):
        pred = decode(denorm(z))
        return {'fve': fve(z, zt), **board_scores(pred), '_pred': pred}

    def recon(texts):
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), args.bs):
                ids, mask = encode(texts[i:i + args.bs])
                out.append(fwd(ids, mask).cpu())
        return torch.cat(out)

    def onehot(lab):
        lab = np.asarray(lab).astype(np.int64)   # stored labels are int8: 64*lab would overflow
        A = np.zeros((len(lab), 13 * 64 + 1), dtype=np.float64)
        A[np.arange(len(lab))[:, None], 64 * lab + np.arange(64)] = 1
        A[:, -1] = 1
        return A

    with torch.inference_mode():
        direct = decode(X)
        res = {'config': {'n': int(len(sel)), 'tiny': args.tiny, 'av_ckpt': args.av_ckpt},
               'direct_probe': board_scores(direct)}
        res['mean_baseline'] = z_of(torch.zeros_like(zt))
        res['mean_baseline'].pop('_pred', None)

        # ridge from the one-hot board: how much of x is board at all
        Atr = onehot(labels_from_captions(caps['train']))
        R = np.linalg.solve(Atr.T @ Atr + 1e-2 * len(Atr) * np.eye(Atr.shape[1]),
                            Atr.T @ ((acts['train'] - mean) / std).astype(np.float64))
        res['ridge_truth_board'] = z_of(torch.from_numpy((onehot(labels) @ R).astype(np.float32)))
        res['ridge_truth_board'].pop('_pred', None)

        av_ck = torch.load(f'{args.av_ckpt}/verbalizer_P.pt', map_location='cpu', weights_only=False)
        av = Verbalizer(model_name=args.av_model, K=av_ck.get('K', 16),
                        proj=av_ck.get('proj', 'linear'), full_ft=av_ck.get('full_ft', False),
                        dtype=dtype, tiny=args.tiny).to(dev)
        av.load(args.av_ckpt)
        av.eval()
        gen = []
        for i in range(0, len(sel), args.bs):
            gen += list(av.generate(X[i:i + args.bs]))
        del av
        if dev == 'cuda':
            torch.cuda.empty_cache()
        clip = lambda t: t[:m.end()] if (m := MAT_RE.search(t)) else t
        gen_clip = [clip(t) for t in gen]
        sources = [('truth_caption', [caps['test'][r] for r in sel]),
                   ('probe_caption', [board_to_caption(r) for r in direct]),
                   ('av_caption', gen_clip)]
        for name, texts in sources:
            z = recon(texts)
            d = z_of(z)
            pred_z = d.pop('_pred')
            occ_union = (direct != BLANK) | (pred_z != BLANK)
            d['sq_agree_with_direct'] = float((pred_z == direct).mean())
            d['sq_occupied_agree_with_direct'] = float((pred_z[occ_union] == direct[occ_union]).mean()) if occ_union.any() else 1.0
            res[name] = d
        res['av_caption']['unparsed'] = int(sum(caption_to_claims(t)[1] is None for t in gen_clip))
        json.dump(gen_clip[:12], open(f'{args.out}/roundtrip_examples.json', 'w'), indent=2)
    json.dump(res, open(f'{args.out}/recon_metrics.json', 'w'), indent=2)
    print(json.dumps(res, indent=2), flush=True)
    print('RECON_DONE', flush=True)


if __name__ == '__main__':
    main()
