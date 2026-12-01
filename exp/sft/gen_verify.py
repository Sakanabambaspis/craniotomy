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
from caption_lib import caption_to_claims, board_to_caption, first_caption, BLANK

RUN = '../results/run2000'
CANON = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sft_data')
# game-phase ranges (move number, white to move); the constant-guess baseline scores
# very differently across them, so every claim metric is also reported per range
MOVE_BINS = [(1, 4), (4, 10), (10, 20), (20, 35), (35, 60), (60, 10**9)]
START = np.array([10, 8, 9, 11, 12, 9, 8, 10] + [7] * 8 + [BLANK] * 32 + [5] * 8
                 + [2, 4, 3, 1, 0, 3, 4, 2])   # the starting position, as class labels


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
    ap.add_argument('--model', default=QWEN, help='base LM of the checkpoint')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    fp16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8
    dtype = torch.float32 if dev == 'cpu' else (torch.float16 if fp16 else torch.bfloat16)
    model = Verbalizer(model_name=args.model, K=args.K, tiny=args.tiny,
                       dtype=dtype).to(dev)
    model.load(args.ckpt)
    model.eval()

    T = np.load(f'{args.data}/test_eval.npz')
    rng = np.random.default_rng(args.seed)
    sel = rng.choice(len(T['acts']), size=min(args.n, len(T['acts'])), replace=False)
    acts = T['acts'][sel].astype(np.float16)
    labels = T['labels'][sel]
    move_num = np.asarray(T['move_num'][sel]).astype(int)
    bin_of = np.array([next(k for k, (lo, hi) in enumerate(MOVE_BINS) if lo <= m_ < hi)
                       for m_ in move_num])

    # frozen probe + tau (replicates analyze.py exactly; Xm from train acts)
    p = torch.load(f'{RUN}/probe_L5.pt', map_location='cpu', weights_only=False)
    # always the same centring, whatever subset dataset this arm trained on
    Xm = torch.from_numpy(np.load(f'{CANON}/acts_train.npy').astype(np.float32)).mean(0)
    W, ym = p['W'].to(dev), p['ym'].to(dev)
    Xm = Xm.to(dev)
    met = json.load(open(f'{RUN}/metrics.json'))
    tau_piece = met['calibration']['piece']['tau_0.99']
    tau_empty = met['calibration']['empty']['tau_0.99']

    def new_stats():
        return dict(n=0, parsed=0, claims=0, correct_claims=0, truth_squares=0,
                    covered_truth=0, boards_exact=0, mat_total=0, mat_correct=0,
                    strat=dict(claim_probe_right=0, claim_probe_right_wrong=0,
                               claim_probe_wrong_right=0,  # probe wrong, caption right
                               both_wrong_same=0, both_wrong_diff=0),
                    conf_accepted_claims=0, conf_accepted_correct=0,
                    near_miss=dict(displaced=0, invented=0, disp_dist=[]),
                    by_move=[dict(claims=0, correct=0, truth=0, covered=0, boards=0, parsed=0, n=0)
                             for _ in MOVE_BINS])

    stats = new_stats()
    # reference line, no training: caption written from the probe's own reading
    stats_probe = new_stats()
    # second reference line, no training: always output the starting position
    stats_const = new_stats()

    def score(st, text, j, r):
        # the answer is the first caption; loops after it are a format failure,
        # not extra claims (the parser would otherwise take the union of passes)
        claims, mat = caption_to_claims(first_caption(text))
        truth = {k: int(c) for k, c in enumerate(labels[r]) if c != BLANK}
        ok_parse = len(claims) > 0 and mat is not None
        st['n'] += 1
        st['parsed'] += int(ok_parse)
        bm = st['by_move'][bin_of[r]]
        bm['n'] += 1
        # truth is counted even for unparsed positions, so silence lowers recall
        st['truth_squares'] += len(truth)
        bm['truth'] += len(truth)
        if not ok_parse:
            return None, None, False
        board_ok = claims == truth
        bm['parsed'] += 1
        bm['boards'] += int(board_ok)
        st['claims'] += len(claims)
        st['boards_exact'] += int(board_ok)
        st['mat_total'] += 1
        st['mat_correct'] += int(mat == material_of(labels[r]))
        truth_counts = {}
        for c in truth.values():
            truth_counts[c] = truth_counts.get(c, 0) + 1
        for sq, cl in claims.items():
            hit = truth.get(sq) == cl
            st['correct_claims'] += int(hit)
            st['covered_truth'] += int(hit)
            bm['claims'] += 1
            bm['correct'] += int(hit)
            bm['covered'] += int(hit)
            pright = int(ppred[j, sq]) == (truth.get(sq, -999) if sq in truth else BLANK)
            praw = int(ppred[j, sq]) == cl
            if pright:
                st['strat']['claim_probe_right'] += 1
                st['strat']['claim_probe_right_wrong'] += int(not hit)
            elif hit:
                st['strat']['claim_probe_wrong_right'] += 1   # caption beats the probe
            elif praw:
                st['strat']['both_wrong_same'] += 1   # inherited: caption == probe's wrong reading
            else:
                st['strat']['both_wrong_diff'] += 1
            tau = tau_piece if cl != BLANK else tau_empty
            if conf[j, sq].item() >= tau:
                st['conf_accepted_claims'] += 1
                st['conf_accepted_correct'] += int(hit)
            if not hit:
                # near-miss: the piece exists elsewhere (mislocalised) or not at all (invented)
                if truth_counts.get(cl, 0) > 0:
                    st['near_miss']['displaced'] += 1
                    here = [q for q, c in truth.items() if c == cl]
                    st['near_miss']['disp_dist'].append(min(
                        max(abs(q % 8 - sq % 8), abs(q // 8 - sq // 8)) for q in here))
                else:
                    st['near_miss']['invented'] += 1
        return claims, mat, board_ok

    def summary(st):
        nm = st['near_miss']
        wrong = nm['displaced'] + nm['invented']
        return {
            'parse_rate': st['parsed'] / max(st['n'], 1),
            'assertion_precision': st['correct_claims'] / max(st['claims'], 1),
            'claim_recall': st['covered_truth'] / max(st['truth_squares'], 1),
            'board_exact_rate': st['boards_exact'] / max(st['n'], 1),
            'material_accuracy': st['mat_correct'] / max(st['mat_total'], 1),
            'conf_verified_claims': st['conf_accepted_claims'],
            'conf_verified_precision': st['conf_accepted_correct'] / max(st['conf_accepted_claims'], 1),
            'stratification': st['strat'],
            'near_miss': {
                'displaced_share': nm['displaced'] / max(wrong, 1),
                'invented_share': nm['invented'] / max(wrong, 1),
                'displaced_median_chebyshev': float(np.median(nm['disp_dist'])) if nm['disp_dist'] else None},
            'by_move': [{'moves': f'{lo}-{hi if hi < 10**9 else "+"}', 'n_positions': b['n'],
                         'precision': b['correct'] / max(b['claims'], 1),
                         'recall': b['covered'] / max(b['truth'], 1),
                         'board_exact': b['boards'] / max(b['n'], 1)} for b, (lo, hi) in
                        zip(st['by_move'], MOVE_BINS)],
        }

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
                claims, mat, board_ok = score(stats, text, j, r)
                if claims is None and len(examples) < 12:
                    examples.append({'kind': 'unparseable', 'text': text[:900]})
                score(stats_probe, board_to_caption(ppred[j].cpu().numpy()), j, r)
                score(stats_const, board_to_caption(START), j, r)
                if claims is not None and len(examples) < 12:
                    examples.append({'kind': 'exact' if board_ok else 'inexact',
                                     'text': text[:900],
                                     'truth': board_to_caption(labels[r])[:900]})

    sv, sc = summary(stats), summary(stats_const)
    with_claims = [b for b in sv['by_move'] if b['n_positions'] > 0]
    # move-balanced: every phase range counts equally instead of being weighted by
    # how many piece claims happen to fall in it
    sv['balanced_precision'] = float(np.mean([b['precision'] for b in with_claims]))
    sc_balanced = float(np.mean([b['precision'] for b in sc['by_move'] if b['n_positions'] > 0]))
    m = {'n_positions': stats['n'], 'model': args.model,
         'verbalizer': sv,
         'probe_caption_reference': summary(stats_probe),
         'constant_start_reference': sc,
         'lift_over_constant': [v['precision'] - c['precision']
                                for v, c in zip(sv['by_move'], sc['by_move'])],
         'balanced_lift_over_constant': sv['balanced_precision'] - sc_balanced,
         'examples': examples}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(m, open(args.out, 'w'), indent=2)
    print(json.dumps({k: v for k, v in m.items() if k != 'examples'}, indent=2))


if __name__ == '__main__':
    main()
