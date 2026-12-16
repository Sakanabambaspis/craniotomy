"""Stage 3: AV SFT training loop. train.py [--tiny] runs the Verbalizer SFT.

Logs a jsonl training curve; checkpoints adapters+P; greedy-generates a few
val captions at each eval so degeneration is visible early.
"""
import argparse, json, math, os, time
import numpy as np
import torch

from model import Verbalizer, QWEN


def batches(n, bs, seed, epochs):
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        idx = rng.permutation(n)
        for i in range(0, n, bs):
            yield idx[i:i + bs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default='sft_data')
    ap.add_argument('--out', default='runs/clean50k')
    ap.add_argument('--tiny', action='store_true', help='smoke test: tiny GPT2, char tokenizer')
    ap.add_argument('--model', default=QWEN)
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--lora_r', type=int, default=32)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--accum', type=int, default=4)
    ap.add_argument('--lr_p', type=float, default=1e-3)
    ap.add_argument('--lr_lm', type=float, default=1e-4)
    ap.add_argument('--max_steps', type=int, default=8000)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--eval_every', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--n_queries', type=int, default=0,
                    help='4 for caption sets with question tokens: all, board, move, eval')
    ap.add_argument('--control', action='store_true',
                    help='answer every question with the board caption (matched control)')
    ap.add_argument('--grad_ckpt', action='store_true',
                    help='gradient checkpointing (needed to fit 3B/7B in 24 GB)')
    ap.add_argument('--proj', choices=['linear', 'mlp'], default='linear')
    ap.add_argument('--full_ft', action='store_true', help='full LM fine-tuning instead of LoRA')
    ap.add_argument('--max_rows', type=int, default=0,
                    help='if > 0, deterministically subset the first/random max_rows training examples')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    # Turing (2080 Ti, sm_75) has no bf16: fall back to fp16 + GradScaler
    fp16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8
    dtype = torch.float32 if dev == 'cpu' else (torch.float16 if fp16 else torch.bfloat16)
    print(f'device: {dev}  dtype: {dtype}  tiny: {args.tiny}', flush=True)

    acts = {s: np.load(f'{args.data}/acts_{s}.npy') for s in ['train', 'val']}
    v2 = os.path.exists(f'{args.data}/caps_train.json')   # question-token caption set
    if v2:
        caps = {s: json.load(open(f'{args.data}/caps_{s}.json')) for s in ['train', 'val']}
    else:
        caps = {s: [json.loads(l)['caption'] for l in open(f'{args.data}/captions_{s}.jsonl')]
                for s in ['train', 'val']}
    # question ids: 0 all, 1 board, 2 move, 3 eval (sampling proportions for training)
    QPROB = [0.5, 0.2, 0.15, 0.15]
    QNAME = ['all', 'board', 'move', 'eval']
    # a short, explicit "nothing more to say" so the end-of-text token is reachable
    STOP = 'That is all.'
    for _s in ['train', 'val']:
        if v2:
            for c in caps[_s]:
                c['board'] = c['board'].rstrip() + ' ' + STOP
    ns = np.load(f'{args.data}/norm_stats.npz')
    # a caption set may name the train / validation rows to use (subset datasets)
    for s_ in ['train', 'val']:
        if os.path.exists(f'{args.data}/{s_}_rows.npy'):
            ix_ = np.load(f'{args.data}/{s_}_rows.npy')
            if len(acts[s_]) != len(ix_):      # activations may already be the subset
                acts[s_] = acts[s_][ix_]
            caps[s_] = [caps[s_][j] for j in ix_]
            print(f'{s_}: using {len(ix_):,} rows named by {s_}_rows.npy', flush=True)
    if args.max_rows > 0 and args.max_rows < len(caps['train']):
        sub_rng = np.random.default_rng(args.seed)
        sub_ix = np.sort(sub_rng.choice(len(caps['train']), size=args.max_rows, replace=False))
        acts['train'] = acts['train'][sub_ix]
        caps['train'] = [caps['train'][j] for j in sub_ix]
        print(f'train: subsetted to {len(sub_ix):,} rows via --max_rows', flush=True)

    model = Verbalizer(model_name=args.model, K=args.K, lora_r=args.lora_r,
                       tiny=args.tiny, dtype=dtype,
                       grad_ckpt=args.grad_ckpt, n_queries=args.n_queries,
                       proj=args.proj, full_ft=args.full_ft).to(dev)
    model.set_norm(ns['mean'], ns['std'])
    tok = model.tokenizer
    print(f'd_model={model.d_model} vocab={tok.vocab_size} K={model.K}', flush=True)
    json.dump(vars(args), open(f'{args.out}/train_args.json', 'w'), indent=2)

    def encode(batch_texts):
        # eos must follow the last REAL token of every sequence. Appending it after
        # right-padding instead teaches the model to stop after a pad embedding,
        # which never occurs at generation time (only the batch-max sequence is spared)
        lim = 200 if args.tiny else 159   # tiny: 17 prefix + 200 must fit in 256
        seqs = []
        for t in batch_texts:
            s = tok(t, truncation=True, max_length=lim)['input_ids']
            s = s[0].tolist() if torch.is_tensor(s) else list(s)
            seqs.append(s + [model.eos_id])
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), model.tokenizer.pad_token_id, dtype=torch.long, device=dev)
        mask = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, device=dev)
            mask[i, :len(s)] = 1
        return ids, mask

    qrng = np.random.default_rng(args.seed + 7)

    def pick(split, rows, qs=None):
        """Text and question id per row. v1 set: plain strings, no question.
        v2 set: answer the sampled (or the given) question."""
        if not v2:
            return [caps[split][j] for j in rows], None
        if qs is None:
            qs = qrng.choice(4, size=len(rows), p=QPROB)
        texts = []
        for j, q in zip(rows, qs):
            c = caps[split][j]
            key = 'board' if (args.control or QNAME[q] == 'board') else QNAME[q]
            # control: teach the stop after the board caption (its real answer
            # does not run on), so the model can end the text
            texts.append(c[key])
        return texts, torch.tensor(qs, dtype=torch.long, device=dev)

    p_params = list(model.P.parameters()) + (list(model.P_norm.parameters()) if model.P_norm is not None else [])
    if model.n_queries:
        p_params += list(model.Q.parameters())
    params = [{'params': p_params, 'lr': args.lr_p},
              {'params': (model.lm.parameters() if (args.tiny or args.full_ft) else
                          [p for p in model.lm.parameters() if p.requires_grad]),
               'lr': args.lr_lm}]
    opt = torch.optim.AdamW(params, weight_decay=0.01)
    scaler = torch.amp.GradScaler(dev, enabled=fp16)
    # the loop runs over micro-batches but the scheduler advances once per optimizer
    # step, so size the cycle in optimizer steps (not in micro-batches)
    n_micro = min(args.max_steps, args.epochs * math.ceil(len(caps['train']) / args.bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=[args.lr_p, args.lr_lm], total_steps=max(1, n_micro // args.accum),
        pct_start=0.03, anneal_strategy='cos')

    curve = open(f'{args.out}/curve.jsonl', 'w')   # fresh out dir per run; never concatenate curves
    best_val = math.inf
    step = 0
    t0 = time.time()

    eval_rng = np.random.default_rng(1234)   # fixed question mix for every evaluation
    eval_qs = eval_rng.choice(4, size=min(len(caps['val']), 2048), p=QPROB) if v2 else None

    def evaluate():
        model.eval()
        tot, ntok, ncorr = 0.0, 0, 0
        with torch.inference_mode():
            for i in range(0, min(len(caps['val']), 2048), args.bs):
                rows = list(range(i, min(i + args.bs, len(caps['val']), 2048)))
                texts, q = (pick('val', rows, eval_qs[i:i + args.bs]) if v2
                            else (pick('val', rows)[0], None))
                ids, mask = encode(texts)
                x = torch.from_numpy(acts['val'][rows].astype(np.float32)).to(dev)
                with torch.autocast(dev, dtype=dtype, enabled=dev == 'cuda'):
                    loss, logits = model(x, ids, mask, q)
                tot += loss.item() * ids.shape[0]
                pred = logits[:, model.prefix_len - 1:-1].argmax(-1)
                tgt = ids.masked_fill(mask == 0, -100)
                ncorr += ((pred == ids) & (mask == 1)).sum().item()
                ntok += mask.sum().item()
        # greedy sample for eyeballing (guarded: a sample must not kill training)
        rows = list(range(0, 4))
        x = torch.from_numpy(acts['val'][rows].astype(np.float32)).to(dev)
        try:
            if v2:
                sample = ' | '.join(f'{QNAME[k]}: {model.generate(x[:1], max_new_tokens=130, q=torch.tensor([k], device=dev))[0]!r}'
                                    for k in range(4))
            else:
                sample = model.generate(x, max_new_tokens=60)[0]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            sample = '<oom during sample generation>'
        torch.cuda.empty_cache()
        model.train()
        return tot / min(len(caps['val']), 2048), ncorr / ntok, sample[:900]

    for idx in batches(len(caps['train']), args.bs, args.seed, args.epochs):
        if step >= args.max_steps:
            break
        texts, q = pick('train', idx)
        ids, mask = encode(texts)
        x = torch.from_numpy(acts['train'][idx].astype(np.float32)).to(dev)
        with torch.autocast(dev, dtype=dtype, enabled=dev == 'cuda'):
            loss, _ = model(x, ids, mask, q)
        scaler.scale(loss / args.accum).backward()
        if step % args.accum == args.accum - 1:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if step % 100 == 0:
            curve.write(json.dumps({'step': step, 'train_ce': loss.item(),
                                    'elapsed': time.time() - t0}) + '\n')
            curve.flush()
            print(f'step {step} ce {loss.item():.4f} {time.time()-t0:.0f}s', flush=True)
        if step % args.eval_every == 0 or step == args.max_steps - 1:
            vce, vacc, sample = evaluate()
            curve.write(json.dumps({'step': step, 'val_ce': vce, 'val_tok_acc': vacc}) + '\n')
            curve.flush()
            print(f'  VAL step {step} ce {vce:.4f} tok_acc {vacc:.4f} sample: {sample!r}', flush=True)
            if vce < best_val:
                best_val = vce
                model.save(f'{args.out}/best')
        step += 1
    model.save(f'{args.out}/final')
    print(f'done. best val ce {best_val:.4f}. saved {args.out}/best and /final', flush=True)


if __name__ == '__main__':
    main()
