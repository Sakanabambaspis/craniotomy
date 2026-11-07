"""Stage 4: generate captions on test positions and verify claims.

Oracle: board truth (python-chess labels from the game record).
Independent channel: the frozen layer-5 ridge probe + tau from the frozen
calibration (results/run2000). Test games are opened here for generation —
they were never used in any training or tuning of AV or probe.
"""
import argparse, json, os
import numpy as np
import torch
import torch.nn.functional as F

from model import Verbalizer, QWEN
from caption_lib import caption_to_claims, board_to_caption, BLANK

RUN = '../results/run2000'


def material_of(labels):
    from caption_lib import CLASS2PIECE, VALUES
    w = sum(VALUES[CLASS2PIECE[int(c)][1]] for c in labels if c != BLANK and CLASS2PIECE[int(c)][0] == 'w')
    b = sum(VALUES[CLASS2PIECE[int(c)][1]] for c in labels if c != BLANK and CLASS2PIECE[int(c)][0] == 'b')
    return ('level' if w == b else (f'white+{w-b}' if w > b else f'black+{b-w}'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', default='runs/av_sft/best')
    ap.add_argument('--data', default='sft_data')
    ap.add_argument('--out', default='runs/av_sft/verify_metrics.json')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    fp16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8
    dtype = torch.float32 if dev == 'cpu' else (torch.float16 if fp16 else torch.bfloat16)
    model = Verbalizer(model_name=QWEN, K=args.K, tiny=args.tiny,
                       dtype=dtype).to(dev)
    model.load(args.ckpt)
    model.eval()

    T = np.load(f'{args.data}/test_eval.npz')
    rng = np.random.default_rng(args.seed)
    sel = rng.choice(len(T['acts']), size=min(args.n, len(T['acts'])), replace=False)
    acts = T['acts'][sel].astype(np.float16)
    labels = T['labels'][sel]

    # frozen probe + tau (replicates analyze.py exactly; Xm from train acts)
    p = torch.load(f'{RUN}/probe_L5.pt', map_location='cpu', weights_only=False)
    Xm = torch.from_numpy(np.load(f'{args.data}/acts_train.npy').astype(np.float32)).mean(0)
    W, ym = p['W'].to(dev), p['ym'].to(dev)
    Xm = Xm.to(dev)
    met = json.load(open(f'{RUN}/metrics.json'))
    tau_piece = met['calibration']['piece']['tau_0.99']
    tau_empty = met['calibration']['empty']['tau_0.99']

    stats = dict(n=0, parsed=0, claims=0, correct_claims=0, truth_squares=0,
                 covered_truth=0, boards_exact=0, mat_total=0, mat_correct=0,
                 strat=dict(claim_probe_right=0, claim_probe_right_wrong=0,
                            claim_probe_wrong_right=0,  # probe wrong, caption right
                            both_wrong_same=0, both_wrong_diff=0),
                 conf_accepted_claims=0, conf_accepted_correct=0)
    examples = []
    with torch.inference_mode():
        for i in range(0, len(sel), args.bs):
            rows = list(range(i, min(i + args.bs, len(sel))))
            x = torch.from_numpy(acts[rows].astype(np.float32)).to(dev)
            texts = model.generate(x)
            # probe predictions/confidence on the same batch (raw activations)
            lg = torch.einsum('nd,dsk->nsk', x - Xm, W) + ym
            probs = torch.softmax(lg, -1)
            conf, ppred = probs.max(-1)
            for j, r in enumerate(rows):
                text = texts[j]
                claims, mat = caption_to_claims(text)
                truth = {k: int(c) for k, c in enumerate(labels[r]) if c != BLANK}
                ok_parse = len(claims) > 0 and mat is not None
                stats['n'] += 1
                stats['parsed'] += int(ok_parse)
                if not ok_parse:
                    if len(examples) < 12:
                        examples.append({'kind': 'unparseable', 'text': text[:300]})
                    continue
                stats['truth_squares'] += len(truth)
                board_ok = claims == truth
                stats['claims'] += len(claims)
                stats['boards_exact'] += int(board_ok)
                stats['mat_total'] += 1
                stats['mat_correct'] += int(mat == material_of(labels[r]))
                for sq, cl in claims.items():
                    hit = truth.get(sq) == cl
                    stats['correct_claims'] += int(hit)
                    stats['covered_truth'] += int(hit)
                    pright = int(ppred[j, sq]) == (truth.get(sq, -999) if sq in truth else BLANK)
                    praw = int(ppred[j, sq]) == cl
                    if pright:
                        stats['strat']['claim_probe_right'] += 1
                        stats['strat']['claim_probe_right_wrong'] += int(not hit)
                    else:
                        if praw and not hit:
                            stats['strat']['both_wrong_same'] += 1   # inherited: caption == probe's wrong reading
                        elif not hit:
                            stats['strat']['both_wrong_diff'] += 1
                    tau = tau_piece if cl != BLANK else tau_empty
                    if conf[j, sq].item() >= tau:
                        stats['conf_accepted_claims'] += 1
                        stats['conf_accepted_correct'] += int(hit)
                if len(examples) < 12:
                    examples.append({'kind': 'exact' if board_ok else 'inexact',
                                     'text': text[:300],
                                     'truth': board_to_caption(labels[r])[:300]})

    m = {
        'n_positions': stats['n'],
        'parse_rate': stats['parsed'] / max(stats['n'], 1),
        'assertion_precision': stats['correct_claims'] / max(stats['claims'], 1),
        'claim_recall': stats['covered_truth'] / max(stats['truth_squares'], 1),
        'board_exact_rate': stats['boards_exact'] / max(stats['parsed'], 1),
        'material_accuracy': stats['mat_correct'] / max(stats['mat_total'], 1),
        'conf_verified_claims': stats['conf_accepted_claims'],
        'conf_verified_precision': stats['conf_accepted_correct'] / max(stats['conf_accepted_claims'], 1),
        'stratification': stats['strat'],
        'examples': examples,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(m, open(args.out, 'w'), indent=2)
    print(json.dumps({k: v for k, v in m.items() if k != 'examples'}, indent=2))


if __name__ == '__main__':
    main()
