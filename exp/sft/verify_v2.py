"""Ground-truth verification of a question-token verbalizer (caption set v2).

Same 2,000 test positions as gen_verify.py (same seed and draw). Every question is
asked at every position. Test games are opened here once per checkpoint.
  board claims (questions all, board): precision / recall / exact per move range,
      with the constant starting-position reference and lift over it
  move claim   (questions all, move): exact move, piece, destination; constant
      most-common-training-move reference
  eval claim   (questions all, eval): bucket accuracy; constant majority reference
"""
import argparse, json, os, re, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model import Verbalizer, QWEN
from caption_lib import caption_to_claims, board_to_caption, BLANK, MAT_RE

RUN = os.environ.get('CRANIOTOMY_RUN', os.path.normpath(os.path.join(HERE, '..', 'results', 'run2000')))
MOVE_BINS = [(1, 4), (4, 10), (10, 20), (20, 35), (35, 60), (60, 10**9)]
START = np.array([10, 8, 9, 11, 12, 9, 8, 10] + [7] * 8 + [BLANK] * 32 + [5] * 8
                 + [2, 4, 3, 1, 0, 3, 4, 2])
QNAME = ['all', 'board', 'move', 'eval']
SUBJECT_RE = re.compile(r'Subject plays:\s*([^\s.]+)')
ALL_MOVES = re.compile(r'Subject plays:\s*([^\s.]+)')
POS_RE = re.compile(r'Position:\s*(white is winning|white is better|level|black is better|black is winning|none|unknown)')
SQ_RE = re.compile(r'[a-h][1-8]')


def clip(text):
    m = MAT_RE.search(text)
    return text[:m.end()] if m else text


def eval_text(cp):
    if np.isnan(cp):
        return 'unknown'
    if cp >= 300:
        return 'white is winning'
    if cp >= 100:
        return 'white is better'
    if cp > -100:
        return 'level'
    if cp >= -300:
        return 'black is better'
    return 'black is winning'


def piece_of(san):
    return san[0] if san[0] in 'KQRBN' else 'P'


def dest_of(san):
    if san.startswith('O-O-O'):
        return 'c1'
    if san.startswith('O-O'):
        return 'g1'
    m = SQ_RE.findall(san)
    return m[-1] if m else None


def bin_index(mv):
    return np.array([next(k for k, (lo, hi) in enumerate(MOVE_BINS) if lo <= m_ < hi) for m_ in mv])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', default='sft_data_v2')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n', type=int, default=2000)
    ap.add_argument('--bs', type=int, default=16)
    ap.add_argument('--model', default=QWEN)
    ap.add_argument('--n_queries', type=int, default=4)
    ap.add_argument('--control', action='store_true',
                    help='board-only control: skip move and eval scoring')
    ap.add_argument('--tiny', action='store_true')
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    fp16 = dev == 'cuda' and torch.cuda.get_device_capability()[0] < 8
    dtype = torch.float32 if dev == 'cpu' else (torch.float16 if fp16 else torch.bfloat16)
    model = Verbalizer(model_name=args.model, dtype=dtype, n_queries=args.n_queries, tiny=args.tiny).to(dev)
    model.load(args.ckpt)
    model.eval()

    T = np.load(f'{args.data}/test_eval.npz')
    rng = np.random.default_rng(args.seed)
    sel = rng.choice(len(T['acts']), size=min(args.n, len(T['acts'])), replace=False)
    labels = np.asarray(T['labels'][sel]).astype(np.int64)
    acts = T['acts'][sel].astype(np.float32)
    print(f'verify_v2 data={args.data} acts mean_abs={np.abs(acts).mean():.4f}', flush=True)
    LM = np.load(f'{args.data}/labels_move_test.npz')
    CP = np.load(f'{args.data}/labels_eval_test.npy')[sel]
    truth_san, legal, human = LM['san'][sel], LM['legal'][sel], LM['human'][sel]
    move_num = np.asarray(LM['move_num'][sel]).astype(int)
    bin_of = bin_index(move_num)
    man = json.load(open(f'{args.data}/manifest.json'))

    texts = {q: [] for q in range(args.n_queries)}
    with torch.inference_mode():
        for i in range(0, len(sel), args.bs):
            x = torch.from_numpy(acts[i:i + args.bs]).to(dev)
            for q in range(args.n_queries):
                texts[q] += list(model.generate(x, q=torch.full((len(x),), q, dtype=torch.long, device=dev)))

    def truth_board(r):
        return {k: int(c) for k, c in enumerate(labels[r]) if c != BLANK}

    def board_stats(get_text):
        st = [dict(n=0, parsed=0, claims=0, correct=0, truth=0, covered=0, exact=0) for _ in MOVE_BINS]
        for r in range(len(sel)):
            b = st[bin_of[r]]
            b['n'] += 1
            claims, mat = caption_to_claims(get_text(r))
            if not claims or mat is None:
                continue
            b['parsed'] += 1
            tr = truth_board(r)
            b['truth'] += len(tr)
            b['exact'] += int(claims == tr)
            for sq, cl in claims.items():
                b['claims'] += 1
                b['correct'] += int(tr.get(sq) == cl)
                b['covered'] += int(tr.get(sq) == cl)
        tot = {k: sum(b[k] for b in st) for k in st[0]}
        return {
            'precision': tot['correct'] / max(tot['claims'], 1),
            'recall': tot['covered'] / max(tot['truth'], 1),
            'board_exact': tot['exact'] / max(tot['parsed'], 1),
            'parse_rate': tot['parsed'] / max(tot['n'], 1),
            'balanced_precision': float(np.mean([b['correct'] / max(b['claims'], 1) for b in st])),
            'by_move': [{'moves': f'{lo}-{hi if hi < 10**9 else "+"}', 'n_positions': b['n'],
                         'precision': b['correct'] / max(b['claims'], 1),
                         'recall': b['covered'] / max(b['truth'], 1),
                         'board_exact': b['exact'] / max(b['parsed'], 1)}
                        for b, (lo, hi) in zip(st, MOVE_BINS)]}

    res = {'ckpt': args.ckpt, 'model': args.model, 'control': args.control, 'n_positions': int(len(sel))}
    const = board_stats(lambda r: board_to_caption(START))
    for q in [0, 1]:
        s = board_stats(lambda r, q=q: clip(texts[q][r]))
        s['lift_over_constant'] = [v['precision'] - c['precision']
                                   for v, c in zip(s['by_move'], const['by_move'])]
        s['balanced_lift_over_constant'] = s['balanced_precision'] - const['balanced_precision']
        res[f'board_{QNAME[q]}'] = s
    res['board_constant_start'] = const
    print('board precision:', {QNAME[q]: round(res[f'board_{QNAME[q]}']['precision'], 4) for q in [0, 1]})
    print('lift by range (all):', [round(x, 3) for x in res['board_all']['lift_over_constant']])

    if not args.control:
        def claim_move(text):
            m = SUBJECT_RE.search(text)
            return m.group(1) if m else None

        def claim_eval(text):
            m = POS_RE.search(text)
            return m.group(1) if m else None

        def move_stats(get_claim, text_of=None):
            rows = np.flatnonzero(legal)
            n_claim, exact, piece, dest, same_human = 0, 0, 0, 0, 0
            found_any = 0   # the true move named anywhere in the answer (not only first)
            per_bin = [dict(n=0, exact=0) for _ in MOVE_BINS]
            for r in rows:
                m = get_claim(r)
                if text_of is not None:
                    t = text_of(r) or ''
                    claim_list = [x for x in ALL_MOVES.findall(t) if x not in ('none',)]
                    found_any += int(str(truth_san[r]) in claim_list)
                b = per_bin[bin_of[r]]
                b['n'] += 1
                if m is None:
                    continue
                n_claim += 1
                ok = m == str(truth_san[r])
                exact += int(ok)
                piece += int(piece_of(m) == piece_of(str(truth_san[r])))
                dest += int(dest_of(m) == dest_of(str(truth_san[r])))
                same_human += int(m == str(human[r]))
                b['exact'] += int(ok)
            return {'n_legal_positions': int(len(rows)), 'claim_rate': n_claim / max(len(rows), 1),
                    'found_anywhere': found_any / max(len(rows), 1),
                    'exact': exact / max(len(rows), 1),
                    'piece': piece / max(len(rows), 1), 'dest': dest / max(len(rows), 1),
                    'equals_human_move': same_human / max(len(rows), 1),
                    'by_move': [{'moves': f'{lo}-{hi if hi < 10**9 else "+"}', 'n_positions': b['n'],
                                 'exact': b['exact'] / max(b['n'], 1)} for b, (lo, hi) in zip(per_bin, MOVE_BINS)]}

        def const_move():
            cm = man['constant_move_train']
            rows = np.flatnonzero(legal)
            per_bin = [dict(n=0, exact=0) for _ in MOVE_BINS]
            for r in rows:
                b = per_bin[bin_of[r]]
                b['n'] += 1
                b['exact'] += int(cm['overall'] == str(truth_san[r]))
            return {'move': cm['overall'], 'exact': sum(b['exact'] for b in per_bin) / max(len(rows), 1),
                    'by_move': [{'moves': f'{lo}-{hi if hi < 10**9 else "+"}', 'n_positions': b['n'],
                                 'exact': b['exact'] / max(b['n'], 1)} for b, (lo, hi) in zip(per_bin, MOVE_BINS)],
                    'most_common_by_range': {k: v for k, v in cm.items() if k != 'overall'}}

        def eval_stats(get_claim):
            rows = np.flatnonzero(CP == CP)   # evaluated positions only
            ok, n_claim = 0, 0
            conf = np.zeros((5, 5), dtype=int)
            names = ['black is winning', 'black is better', 'level', 'white is better', 'white is winning']
            per_bin = [dict(n=0, ok=0) for _ in MOVE_BINS]
            for r in rows:
                c = get_claim(r)
                b = per_bin[bin_of[r]]
                b['n'] += 1
                if c is None or c in ('none', 'unknown'):
                    continue
                n_claim += 1
                hit = c == eval_text(CP[r])
                ok += int(hit)
                b['ok'] += int(hit)
                if c in names:
                    conf[names.index(eval_text(CP[r])), names.index(c)] += 1
            maj = man['eval_majority_train'].replace('Position: ', '').rstrip('.')
            maj_ok = sum(eval_text(CP[r]) == maj for r in rows) / max(len(rows), 1)
            return {'n_positions': int(len(rows)), 'claim_rate': n_claim / max(len(rows), 1),
                    'accuracy': ok / max(len(rows), 1), 'majority_constant': maj,
                    'majority_accuracy': maj_ok,
                    'by_move': [{'moves': f'{lo}-{hi if hi < 10**9 else "+"}', 'n_positions': b['n'],
                                 'accuracy': b['ok'] / max(b['n'], 1)} for b, (lo, hi) in zip(per_bin, MOVE_BINS)],
                    'confusion_true_rows_claimed_cols': conf.tolist(), 'class_order': names}

        for q in [0, 2]:
            res[f'move_{QNAME[q]}'] = move_stats(lambda r, q=q: claim_move(texts[q][r]),
                                                  lambda r, q=q: texts[q][r])
        res['move_constant'] = const_move()
        for q in [0, 3]:
            res[f'eval_{QNAME[q]}'] = eval_stats(lambda r, q=q: claim_eval(texts[q][r]))
        maj = man['eval_majority_train']
        print('move exact:', {QNAME[q]: round(res[f'move_{QNAME[q]}']['exact'], 4) for q in [0, 2]},
              '| constant', round(res['move_constant']['exact'], 4))
        print('eval accuracy:', {QNAME[q]: round(res[f'eval_{QNAME[q]}']['accuracy'], 4) for q in [0, 3]},
              '| majority', round(res[f'eval_{QNAME[q]}']['majority_accuracy'], 4))

    # examples: first positions of the sample, every question
    ex = []
    for r in range(8):
        ex.append({'move_number': int(move_num[r]),
                   'truth': {'board': board_to_caption(labels[r]),
                             'move': str(truth_san[r]), 'human_played': str(human[r]),
                             'eval': eval_text(CP[r])},
                   'outputs': {QNAME[q]: texts[q][r] for q in range(args.n_queries)}})
    res['examples'] = ex
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    json.dump(res, open(args.out, 'w'), indent=2)
    print('VERIFY_DONE')


if __name__ == '__main__':
    main()
