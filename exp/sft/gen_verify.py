"""Stage 4: generate captions on test positions and verify claims.

Oracle: board truth (python-chess labels from the game record).
Independent channel: the frozen layer-5 ridge probe + tau from the frozen
calibration (results/run2000). Test games are opened here for generation —
they were never used in any training or tuning of AV or probe.
"""
import argparse, json, os, sys
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from model import Verbalizer, QWEN
from caption_lib import caption_to_claims, board_to_caption, first_caption, BLANK
from paths import RESULTS_DIR, released_probe_path

RUN = os.environ.get('CRANIOTOMY_RUN', str(RESULTS_DIR / 'run2000'))
CANON = os.path.join(HERE, 'sft_data')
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
    ap.add_argument('--ckpt', default='runs/clean50k/best')
    ap.add_argument('--data', default='sft_data')
    ap.add_argument('--out', default='runs/clean50k/verify.json')
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--K', type=int, default=16)
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--model', default=QWEN, help='base LM of the checkpoint')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--probe_layer', type=int, default=5)
    ap.add_argument('--save_claims', default='', help='optional JSONL path for per-position claims')
    ap.add_argument('--rerank_n', type=int, default=1, help='Best-of-N round-trip reranking via reconstructor')
    ap.add_argument('--recon_ckpt', default='', help='reconstructor checkpoint for reranking')
    ap.add_argument('--recon_model', default=QWEN, help='base LM of the reconstructor')
    ap.add_argument('--exclude_seed', type=int, default=-1,
                    help='if >= 0, exclude the draw produced by --seed <exclude_seed> --n <exclude_n> before sampling')
    ap.add_argument('--exclude_n', type=int, default=0,
                    help='number of positions from --exclude_seed draw to exclude for a fresh test split')
    ap.add_argument('--save_controls_claims_dir', default='',
                    help='optional dir for per-position JSONL files of random/majority/oracle BoN controls')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'

    fp16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8
    dtype = torch.float32 if dev == 'cpu' else (torch.float16 if fp16 else torch.bfloat16)
    ck_meta = torch.load(f'{args.ckpt}/verbalizer_P.pt', map_location='cpu', weights_only=False)
    model = Verbalizer(model_name=args.model, K=ck_meta.get('K', args.K),
                       proj=ck_meta.get('proj', 'linear'), full_ft=ck_meta.get('full_ft', False),
                       tiny=args.tiny, dtype=dtype).to(dev)
    model.load(args.ckpt)
    model.eval()

    rec = rec_tok = norm_mean = norm_std = None
    if args.rerank_n > 1:
        assert args.recon_ckpt, '--recon_ckpt is required when --rerank_n > 1'
        from recon import Reconstructor
        rec = Reconstructor(model_name=args.recon_model, dtype=dtype, tiny=args.tiny).to(dev)
        rec.load(args.recon_ckpt)
        rec.eval()
        rec_tok = rec.tokenizer
        rec_tok.padding_side = 'right'
        ns = np.load(f'{args.data}/norm_stats.npz')
        norm_mean = torch.from_numpy(ns['mean'].astype(np.float32)).to(dev)
        norm_std = torch.from_numpy(ns['std'].astype(np.float32)).to(dev)

    T = np.load(f'{args.data}/test_eval.npz')
    rng = np.random.default_rng(args.seed)
    n_avail = len(T['acts'])
    if args.exclude_seed >= 0 and args.exclude_n > 0:
        seen = set(np.random.default_rng(args.exclude_seed).choice(
            n_avail, size=min(args.exclude_n, n_avail), replace=False).tolist())
        pool = np.array([idx for idx in range(n_avail) if idx not in seen], dtype=np.int64)
        assert len(pool) >= args.n, f'only {len(pool)} unseen positions remain, need {args.n}'
        sel = rng.choice(pool, size=args.n, replace=False)
    else:
        sel = rng.choice(n_avail, size=min(args.n, n_avail), replace=False)
    acts = T['acts'][sel].astype(np.float16)
    labels = T['labels'][sel]
    games = np.asarray(T['game'][sel]).astype(int) if 'game' in T else np.zeros(len(sel), dtype=int)
    move_num = np.asarray(T['move_num'][sel]).astype(int)
    bin_of = np.array([next(k for k, (lo, hi) in enumerate(MOVE_BINS) if lo <= m_ < hi)
                       for m_ in move_num])

    # frozen probe + tau (replicates analyze.py exactly; Xm from train acts)
    p = torch.load(f'{RUN}/probe_L{args.probe_layer}.pt', map_location='cpu', weights_only=False)
    # always the same centring for L5; layer-specific train acts otherwise
    xm_dir = CANON if args.probe_layer == 5 else args.data
    Xm = torch.from_numpy(np.load(f'{xm_dir}/acts_train.npy').astype(np.float32)).mean(0)
    W, ym = p['W'].to(dev), p['ym'].to(dev)
    Xm = Xm.to(dev)
    met = json.load(open(f'{RUN}/metrics.json'))
    tau_piece = met['calibration']['piece']['tau_0.99']
    tau_empty = met['calibration']['empty']['tau_0.99']

    rel_W = None
    if args.probe_layer == 5 and not args.tiny:
        try:
            rel_path = released_probe_path(5)
            rel_W = torch.load(rel_path, map_location='cpu', weights_only=False)['linear_probe'].squeeze(0).to(dev)
        except FileNotFoundError:
            rel_W = None

    def new_stats():
        return dict(n=0, parsed=0, claims=0, correct_claims=0, truth_squares=0,
                    covered_truth=0, boards_exact=0, mat_total=0, mat_correct=0,
                    strat=dict(claim_probe_right=0, claim_probe_right_wrong=0,
                               claim_probe_wrong_right=0,  # probe wrong, caption right
                               both_wrong_same=0, both_wrong_diff=0),
                    rel_strat=dict(claim_probe_right=0, claim_probe_right_wrong=0,
                                   claim_probe_wrong_right=0,
                                   both_wrong_same=0, both_wrong_diff=0),
                    conf_accepted_claims=0, conf_accepted_correct=0,
                    near_miss=dict(displaced=0, invented=0, disp_dist=[]),
                    by_move=[dict(claims=0, correct=0, truth=0, covered=0, boards=0, parsed=0, n=0)
                             for _ in MOVE_BINS])

    stats = new_stats()
    # reference line, no training: caption written from the probe's own reading
    stats_probe = new_stats()
    stats_rel = new_stats()
    # second reference line, no training: always output the starting position
    stats_const = new_stats()
    # Best-of-N controls (populated when rerank_n > 1)
    ctrl_stats = ({'random_of_n': new_stats(), 'majority_vote_of_n': new_stats(), 'oracle_of_n': new_stats()}
                  if args.rerank_n > 1 else {})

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
            if rel_ppred is not None:
                rright = int(rel_ppred[j, sq]) == (truth.get(sq, -999) if sq in truth else BLANK)
                rraw = int(rel_ppred[j, sq]) == cl
                if rright:
                    st['rel_strat']['claim_probe_right'] += 1
                    st['rel_strat']['claim_probe_right_wrong'] += int(not hit)
                elif hit:
                    st['rel_strat']['claim_probe_wrong_right'] += 1
                elif rraw:
                    st['rel_strat']['both_wrong_same'] += 1
                else:
                    st['rel_strat']['both_wrong_diff'] += 1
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
            'released_stratification': st['rel_strat'] if rel_W is not None else None,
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
    claims_fh = None
    if args.save_claims:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_claims)), exist_ok=True)
        claims_fh = open(args.save_claims, 'w')
    ctrl_fhs = {}
    if args.rerank_n > 1 and args.save_controls_claims_dir:
        os.makedirs(args.save_controls_claims_dir, exist_ok=True)
        ctrl_fhs = {
            'random_of_n': open(os.path.join(args.save_controls_claims_dir, f'claims_random_of_{args.rerank_n}.jsonl'), 'w'),
            'majority_vote_of_n': open(os.path.join(args.save_controls_claims_dir, f'claims_majority_of_{args.rerank_n}.jsonl'), 'w'),
            'oracle_of_n': open(os.path.join(args.save_controls_claims_dir, f'claims_oracle_of_{args.rerank_n}.jsonl'), 'w'),
        }

    def write_claim_row(fh, r, claims, mat, board_ok, ppred_j, rel_ppred_j):
        if fh is None:
            return
        truth_dict = {str(k): int(c) for k, c in enumerate(labels[r]) if c != BLANK}
        rec_row = {
            'pos_idx': int(sel[r]),
            'game': int(games[r]),
            'move_num': int(move_num[r]),
            'phase_bin': int(bin_of[r]),
            'parsed': claims is not None,
            'exact': bool(board_ok),
            'mat_ok': bool(mat == material_of(labels[r])) if claims is not None else False,
            'claims': {str(k): int(v) for k, v in claims.items()} if claims is not None else {},
            'truth': truth_dict,
            'probe_pred': ppred_j.cpu().tolist(),
            'released_pred': rel_ppred_j.cpu().tolist() if rel_ppred_j is not None else None,
        }
        fh.write(json.dumps(rec_row) + '\n')

    def oracle_pick(cands, truth_labels):
        truth = {k: int(c) for k, c in enumerate(truth_labels) if c != BLANK}
        truth_mat = material_of(truth_labels)
        best_key, best_cand = None, cands[0]
        for t in cands:
            claims, mat = caption_to_claims(first_caption(t))
            if not claims or mat is None:
                key = (-1, -10**6, 0)
            else:
                hits = sum(1 for sq, cl in claims.items() if truth.get(sq) == cl)
                misses = sum(1 for sq, cl in claims.items() if truth.get(sq) != cl)
                omits = sum(1 for sq in truth if sq not in claims)
                key = (int(claims == truth), hits - misses - omits, int(mat == truth_mat))
            if best_key is None or key > best_key:
                best_key, best_cand = key, t
        return best_cand

    def majority_vote_caption(cands):
        parsed = []
        for t in cands:
            claims, mat = caption_to_claims(first_caption(t))
            if claims and mat is not None:
                parsed.append(claims)
        if not parsed:
            return cands[0]
        voted = np.empty(64, dtype=np.int64)
        for sq in range(64):
            counts = Counter(cl.get(sq, BLANK) for cl in parsed)
            voted[sq] = counts.most_common(1)[0][0]
        return board_to_caption(voted)

    ctrl_rng = np.random.default_rng(args.seed + 17)

    def generate_best_of_n(x_batch):
        if args.rerank_n <= 1:
            return model.generate(x_batch), None
        B = len(x_batch)
        N = args.rerank_n
        xr = x_batch.repeat_interleave(N, 0)
        cands = list(model.generate(xr, do_sample=True, temperature=0.7))
        clipped = [first_caption(t) for t in cands]
        enc = rec_tok(clipped, return_tensors='pt', padding=True, truncation=True,
                      max_length=256 if args.tiny else 160)
        with torch.autocast(dev, dtype=dtype, enabled=dev == 'cuda'):
            z_hat = rec(enc['input_ids'].to(dev), enc['attention_mask'].to(dev))
        z_true = (xr - norm_mean) / norm_std
        mse = ((z_hat - z_true) ** 2).mean(1).view(B, N)
        # prefer parseable candidates if any exist in the group
        parsed_mask = torch.tensor([caption_to_claims(t)[1] is not None for t in clipped], device=dev).view(B, N)
        mse = mse + (~parsed_mask).float() * 1e6
        best_idx = mse.argmin(1).tolist()
        grouped = [cands[i * N:(i + 1) * N] for i in range(B)]
        return [cands[i * N + b] for i, b in enumerate(best_idx)], grouped

    with torch.inference_mode():
        for i in range(0, len(sel), args.bs):
            rows = list(range(i, min(i + args.bs, len(sel))))
            x = torch.from_numpy(acts[rows].astype(np.float32)).to(dev)
            texts, grouped_cands = generate_best_of_n(x)
            # probe predictions/confidence on the same batch (raw activations)
            lg = torch.einsum('nd,dsk->nsk', x - Xm, W) + ym
            probs = torch.softmax(lg, -1)
            conf, ppred = probs.max(-1)
            rel_ppred = (torch.einsum('nd,dsrc->nsrc', x, rel_W).argmax(-1).reshape(-1, 64)
                         if rel_W is not None else None)
            for j, r in enumerate(rows):
                text = texts[j]
                claims, mat, board_ok = score(stats, text, j, r)
                write_claim_row(claims_fh, r, claims, mat, board_ok,
                                ppred[j], rel_ppred[j] if rel_ppred is not None else None)
                if grouped_cands is not None:
                    c_list = grouped_cands[j]
                    ctrl_texts = {
                        'random_of_n': c_list[int(ctrl_rng.integers(len(c_list)))],
                        'majority_vote_of_n': majority_vote_caption(c_list),
                        'oracle_of_n': oracle_pick(c_list, labels[r]),
                    }
                    for cname, ctext in ctrl_texts.items():
                        cc, cm, cb = score(ctrl_stats[cname], ctext, j, r)
                        write_claim_row(ctrl_fhs.get(cname), r, cc, cm, cb,
                                        ppred[j], rel_ppred[j] if rel_ppred is not None else None)
                if claims is None and len(examples) < 12:
                    examples.append({'kind': 'unparseable', 'text': text[:900]})
                score(stats_probe, board_to_caption(ppred[j].cpu().numpy()), j, r)
                if rel_ppred is not None:
                    score(stats_rel, board_to_caption(rel_ppred[j].cpu().numpy()), j, r)
                score(stats_const, board_to_caption(START), j, r)
                if claims is not None and len(examples) < 12:
                    examples.append({'kind': 'exact' if board_ok else 'inexact',
                                     'text': text[:900],
                                     'truth': board_to_caption(labels[r])[:900]})
    if claims_fh is not None:
        claims_fh.close()
    for fh in ctrl_fhs.values():
        fh.close()

    def add_balanced(sv_dict):
        with_claims = [b for b in sv_dict['by_move'] if b['n_positions'] > 0]
        sv_dict['balanced_precision'] = float(np.mean([b['precision'] for b in with_claims]))
        return sv_dict

    sv, sc = add_balanced(summary(stats)), add_balanced(summary(stats_const))
    m = {'n_positions': stats['n'], 'model': args.model, 'probe_layer': args.probe_layer,
         'seed': args.seed, 'exclude_seed': args.exclude_seed, 'exclude_n': args.exclude_n,
         'verbalizer': sv,
         'probe_caption_reference': summary(stats_probe),
         'released_probe_reference': summary(stats_rel) if rel_W is not None else None,
         'constant_start_reference': sc,
         'lift_over_constant': [v['precision'] - c['precision']
                                for v, c in zip(sv['by_move'], sc['by_move'])],
         'balanced_lift_over_constant': sv['balanced_precision'] - sc['balanced_precision'],
         'examples': examples}
    if ctrl_stats:
        m['rerank_controls'] = {
            'n_samples': args.rerank_n,
            **{cname: add_balanced(summary(st)) for cname, st in ctrl_stats.items()},
        }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(m, open(args.out, 'w'), indent=2)
    print(json.dumps({k: v for k, v in m.items() if k != 'examples'}, indent=2))


if __name__ == '__main__':
    main()
