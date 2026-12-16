"""Round-trip RL on the SFT verbalizer. Frozen AR reconstructor supplies the reward.

  --mode grpo         : G sampled captions per position; reward = -MSE(recon(text), x)
                        (+ penalty if the text does not parse); group-relative advantage;
                        token-level policy gradient; KL to the frozen SFT policy.
  --mode sft_continue : control. Teacher-forced on the TRUE caption of the same
                        positions in the same order, so "more training" is separated
                        from "round-trip reward".

Checkpoint selection uses validation round-trip FVE only (what NLA itself would
select on). Test is opened only afterwards by gen_verify.py.
"""
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F

from model import Verbalizer, QWEN
from recon import Reconstructor, labels_from_captions, fve
from caption_lib import caption_to_claims, first_caption, BLANK


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['grpo', 'sft_continue'], default='grpo')
    ap.add_argument('--data', default='sft_data')
    ap.add_argument('--out', default='runs/rl_grpo')
    ap.add_argument('--ckpt', default='runs/clean50k/best',
                    help='SFT verbalizer to start from, or "base": untuned LM + random P (no SFT)')
    ap.add_argument('--recon', default='runs/ar_sft/best')
    ap.add_argument('--recon_model', default=QWEN, help='base LM of the reconstructor (always 0.5B)')
    ap.add_argument('--model', default=QWEN)
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--bs', type=int, default=4, help='positions per step')
    ap.add_argument('--group', type=int, default=8, help='samples per position (grpo)')
    ap.add_argument('--lr_p', type=float, default=5e-5)
    ap.add_argument('--lr_lm', type=float, default=2e-5)
    ap.add_argument('--max_steps', type=int, default=800)
    ap.add_argument('--beta_kl', type=float, default=0.02)
    ap.add_argument('--temperature', type=float, default=1.0)
    ap.add_argument('--format_penalty', type=float, default=1.0)
    ap.add_argument('--max_new_tokens', type=int, default=140)
    ap.add_argument('--eval_every', type=int, default=50)
    ap.add_argument('--n_eval', type=int, default=256)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--no_std_norm', action='store_true',
                    help='Dr. GRPO: center group rewards without dividing by per-group std')
    ap.add_argument('--joint_recon', action='store_true',
                    help='joint/alternating NLA: update reconstructor on generated captions')
    ap.add_argument('--lr_recon_head', type=float, default=2e-4)
    ap.add_argument('--lr_recon_lm', type=float, default=2e-5)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    fp16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8
    dtype = torch.float32 if dev == 'cpu' else (torch.float16 if fp16 else torch.bfloat16)
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(f'{args.out}/train_args.json', 'w'), indent=2)
    print(f'device: {dev}  dtype: {dtype}  mode: {args.mode}', flush=True)

    acts = {s: np.load(f'{args.data}/acts_{s}.npy').astype(np.float32) for s in ['train', 'val']}
    caps = {s: [json.loads(l)['caption'] for l in open(f'{args.data}/captions_{s}.jsonl')]
            for s in ['train', 'val']}
    ns = np.load(f'{args.data}/norm_stats.npz')
    mean, std = ns['mean'].astype(np.float32), ns['std'].astype(np.float32)

    def znorm(split, idx):
        return torch.from_numpy((acts[split][idx] - mean) / std)

    ck_meta = torch.load(f'{args.ckpt}/verbalizer_P.pt', map_location='cpu', weights_only=False) if args.ckpt != 'base' else {}
    model = Verbalizer(model_name=args.model, K=ck_meta.get('K', 16),
                       proj=ck_meta.get('proj', 'linear'), full_ft=ck_meta.get('full_ft', False),
                       dtype=dtype, tiny=args.tiny).to(dev)
    model.set_norm(mean, std)
    if args.ckpt != 'base':
        model.load(args.ckpt, is_trainable=True)
        assert any(p.requires_grad for p in model.trainable_parameters()), \
            'no trainable parameters: load() froze the weights'
    tok = model.tokenizer

    def encode(texts):
        # same rule as the trainer: eos follows the last real token, before padding
        lim = 256 if args.tiny else 160
        seqs = []
        for t in texts:
            s = tok(t, truncation=True, max_length=lim)['input_ids']
            s = s[0].tolist() if torch.is_tensor(s) else list(s)
            seqs.append(s + [model.eos_id])
        L = max(len(s) for s in seqs)
        ids = torch.full((len(seqs), L), tok.pad_token_id, dtype=torch.long, device=dev)
        mask = torch.zeros((len(seqs), L), dtype=torch.long, device=dev)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s, device=dev)
            mask[i, :len(s)] = 1
        return ids, mask

    def autocast():
        return torch.autocast(dev, dtype=dtype, enabled=dev == 'cuda')

    # reconstructor = the reward (frozen, or co-adapted when --joint_recon is set)
    rec = Reconstructor(model_name=args.recon_model, dtype=dtype, tiny=args.tiny).to(dev)
    rec.load(args.recon, is_trainable=args.joint_recon)
    rec.eval()
    rec_tok = rec.tokenizer
    rec_tok.padding_side = 'right'
    rec_opt = None
    rec_fixed = None
    if args.joint_recon:
        assert any(p.requires_grad for p in rec.trainable_parameters()), \
            'no trainable parameters in reconstructor for --joint_recon'
        rec_opt = torch.optim.AdamW([
            {'params': [p for p in rec.head.parameters() if p.requires_grad], 'lr': args.lr_recon_head},
            {'params': [p for p in rec.lm.parameters() if p.requires_grad], 'lr': args.lr_recon_lm},
        ], weight_decay=0.01)
        rec_fixed = Reconstructor(model_name=args.recon_model, dtype=dtype, tiny=args.tiny).to(dev)
        rec_fixed.load(args.recon, is_trainable=False)
        rec_fixed.eval()

    def recon_z(texts, bs=64, model_rec=None):
        m = rec if model_rec is None else model_rec
        out = []
        with torch.inference_mode():
            for i in range(0, len(texts), bs):
                enc = rec_tok(texts[i:i + bs], return_tensors='pt', padding=True, truncation=True,
                              max_length=256 if args.tiny else 160)
                with autocast():
                    out.append(m(enc['input_ids'].to(dev), enc['attention_mask'].to(dev)).cpu())
        return torch.cat(out)

    # validation probe of the two quantities of interest: round-trip FVE and
    # ground-truth claim precision (val labels = parse of val captions)
    rng = np.random.default_rng(args.seed)
    ev_rows = np.sort(rng.choice(len(caps['val']), size=min(args.n_eval, len(caps['val'])),
                                 replace=False)).tolist()
    ev_truth = [ {k: int(c) for k, c in enumerate(lab) if c != BLANK}
                 for lab in labels_from_captions([caps['val'][r] for r in ev_rows]) ]
    ev_x = torch.from_numpy(acts['val'][ev_rows]).to(dev)
    ev_z = znorm('val', ev_rows)

    def evaluate(step):
        model.eval()
        texts = []
        with torch.inference_mode():
            for i in range(0, len(ev_rows), 32):
                texts += list(model.generate(ev_x[i:i + 32]))
        z = recon_z(texts)
        n_cl = n_ok = n_truth = n_pos = n_parsed = 0
        for t, truth in zip(texts, ev_truth):
            claims, mat = caption_to_claims(t)
            n_pos += 1
            n_truth += len(truth)
            if mat is None or len(claims) == 0:
                n_cl += len(truth)   # unparsed positions count as wrong, not dropped
                continue
            n_parsed += 1
            for sq, cl in claims.items():
                n_cl += 1
                n_ok += int(truth.get(sq) == cl)
        r = {'step': step, 'val_roundtrip_fve': fve(z, ev_z),
             'val_claim_precision': n_ok / max(n_cl, 1),
             'val_claim_recall': n_ok / max(n_truth, 1),
             'val_parse_rate': n_parsed / max(n_pos, 1)}
        if rec_fixed is not None:
            r['val_fixed_fve'] = fve(recon_z(texts, model_rec=rec_fixed), ev_z)
        (model.train() if training_mode else model.eval())
        return r

    # reference policy for the KL term = the SFT checkpoint (frozen copy)
    ref = None
    if args.mode == 'grpo':
        if args.ckpt == 'base':
            import copy
            ref = copy.deepcopy(model)
        else:
            ref = Verbalizer(model_name=args.model, K=ck_meta.get('K', 16),
                             proj=ck_meta.get('proj', 'linear'), full_ft=ck_meta.get('full_ft', False),
                             dtype=dtype, tiny=args.tiny).to(dev)
            ref.set_norm(mean, std)
            ref.load(args.ckpt)
        ref.eval()
        for p in ref.parameters():
            p.requires_grad_(False)

    opt = torch.optim.AdamW([{'params': [p for p in model.P.parameters() if p.requires_grad] +
                                        ([p for p in model.P_norm.parameters() if p.requires_grad] if model.P_norm is not None else []),
                              'lr': args.lr_p},
                             {'params': [p for p in model.lm.parameters() if p.requires_grad],
                              'lr': args.lr_lm}], weight_decay=0.0)
    # eval mode throughout: no LoRA dropout, so sampled captions, their log-probs
    # and the reference log-probs come from the same deterministic policy
    model.eval()
    training_mode = args.mode == 'sft_continue'   # dropout on for the SFT control only
    if training_mode:
        model.train()
    curve = open(f'{args.out}/curve.jsonl', 'w')   # fresh out dir per run; never concatenate curves
    best_fve, t0 = -math.inf, time.time()

    def log(r):
        curve.write(json.dumps(r) + '\n')
        curve.flush()
        print(json.dumps(r), flush=True)

    def maybe_save(r):
        nonlocal best_fve
        if r['val_roundtrip_fve'] > best_fve:
            best_fve = r['val_roundtrip_fve']
            model.save(f'{args.out}/best_fve')
            if args.joint_recon:
                rec.save(f'{args.out}/best_recon')

    r0 = evaluate(0)
    log(r0)
    maybe_save(r0)   # step 0 is the baseline: never lose it to a degraded step 50

    def seq_logprob(m, x, ids, mask):
        """Token log-probs of ids under m, given x as the soft prefix. (n,L), 0 on padding."""
        _, logits = m(x, ids, mask.long())
        lp = F.log_softmax(logits[:, m.prefix_len - 1:-1].float(), -1).gather(-1, ids[..., None]).squeeze(-1)
        return lp * mask

    order = rng.permutation(len(caps['train']))   # same position sequence in both modes
    ptr = 0
    for step in range(1, args.max_steps + 1):
        if ptr + args.bs > len(order):
            order = rng.permutation(len(caps['train']))
            ptr = 0
        idx = order[ptr:ptr + args.bs]
        ptr += args.bs
        x = torch.from_numpy(acts['train'][idx]).to(dev)

        if args.mode == 'sft_continue':
            ids, mask = encode([caps['train'][j] for j in idx])
            with autocast():
                loss, _ = model(x, ids, mask)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            opt.step()
            rec_ = {'step': step, 'train_ce': loss.item()}
        else:
            G, B = args.group, args.bs
            xg = x.repeat_interleave(G, 0)
            model.eval()
            # score exactly the sampled tokens: decode/re-encode would change
            # boundaries and drop the eos, so stopping gets no gradient.
            # generate_ids samples under its own inference mode and returns normal
            # tensors, so no outer inference_mode here (it would poison the graph)
            gids, gmask = model.generate_ids(xg, max_new_tokens=args.max_new_tokens,
                                             do_sample=True, temperature=args.temperature)
            texts = [model.decode_ids(row) for row in gids.cpu()]
            # reward: negative round-trip error in normalised activation space
            z_hat = recon_z(texts)
            mse = ((z_hat - znorm('train', idx).repeat_interleave(G, 0)) ** 2).mean(1)
            parsed = torch.tensor([caption_to_claims(t)[1] is not None for t in texts])
            reward = -mse - (~parsed).float() * args.format_penalty
            rg = reward.view(B, G)
            if args.no_std_norm:
                adv = ((rg - rg.mean(1, keepdim=True)) / 0.05).view(-1).to(dev)
            else:
                adv = ((rg - rg.mean(1, keepdim=True)) / (rg.std(1, keepdim=True) + 1e-4)).view(-1).to(dev)

            ids, vmask = gids.to(dev), gmask.float().to(dev)
            with autocast():
                lp = seq_logprob(model, xg, ids, vmask)
                with torch.no_grad():
                    lp_ref = seq_logprob(ref, xg, ids, vmask)
            d = (lp_ref - lp).clamp(-10.0, 10.0)   # k3 in log space, no exp overflow
            k3 = torch.exp(d) - d - 1
            per_tok = -adv[:, None] * lp + args.beta_kl * k3
            loss = (per_tok.sum(1) / vmask.sum(1).clamp(min=1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.trainable_parameters(), 1.0)
            opt.step()
            rec_ = {'step': step, 'loss': loss.item(),
                    'reward_mean': reward.mean().item(), 'reward_std': rg.std(1).mean().item(),
                    'roundtrip_mse': mse.mean().item(), 'parse_rate': parsed.float().mean().item(),
                    'kl': (k3 * vmask).sum().item() / vmask.sum().item()}
            if args.joint_recon:
                rec.train()
                clipped = [first_caption(t) for t in texts]
                renc = rec_tok(clipped, return_tensors='pt', padding=True, truncation=True,
                               max_length=256 if args.tiny else 160)
                zt_rep = znorm('train', idx).repeat_interleave(G, 0).to(dev)
                with autocast():
                    zp_rep = rec(renc['input_ids'].to(dev), renc['attention_mask'].to(dev))
                rloss = ((zp_rep - zt_rep) ** 2).mean()
                rec_opt.zero_grad(set_to_none=True)
                rloss.backward()
                torch.nn.utils.clip_grad_norm_(rec.trainable_parameters(), 1.0)
                rec_opt.step()
                rec.eval()
                rec_['recon_train_mse'] = rloss.item()

        if step % 10 == 0 or step == 1:
            rec_['elapsed'] = time.time() - t0
            log(rec_)
        if step % args.eval_every == 0:
            r = evaluate(step)
            r['elapsed'] = time.time() - t0
            log(r)
            maybe_save(r)

    model.save(f'{args.out}/final')
    json.dump({'mode': args.mode, 'init': args.ckpt, 'best_val_roundtrip_fve': best_fve, 'steps': args.max_steps},
              open(f'{args.out}/summary.json', 'w'), indent=2)
    print(f'RL_DONE best val round-trip fve {best_fve:.4f}', flush=True)


if __name__ == '__main__':
    main()
