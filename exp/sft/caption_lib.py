"""Caption register: board labels (64x13) <-> templated English.

NOTE: pawns are part of the color clause, comma-separated (no period before
"pawns" - a period would terminate the clause for the parser).

Format (canonical, machine-parseable):
  "White to move. White: K g1, Q d1, R a1, R f1, B c1, B f1, N b1, N g1,
   pawns a2 b2 c2 d2 e2 f2 g2 h2. Black: K e8, ..., pawns a7 b7 ... h7.
   Material: level."   (or "white +2" / "black +3")

Class indices (run_experiment.NAMES): 0..5 = bk bq br bb bn bp, 6 = empty,
7..12 = wp wn wb wr wq wk. Square i is chess square index i (0 = a1, 63 = h8).
"""
import re
import numpy as np

NAMES = ['bk', 'bq', 'br', 'bb', 'bn', 'bp', '.', 'wp', 'wn', 'wb', 'wr', 'wq', 'wk']
BLANK = 6
# class -> (color, piece letter); pawns listed separately
CLASS2PIECE = {
    0: ('b', 'K'), 1: ('b', 'Q'), 2: ('b', 'R'), 3: ('b', 'B'), 4: ('b', 'N'),
    7: ('w', 'p'), 8: ('w', 'N'), 9: ('w', 'B'), 10: ('w', 'R'), 11: ('w', 'Q'), 12: ('w', 'K'),
    5: ('b', 'p'),
}
PIECE_ORDER = ['K', 'Q', 'R', 'B', 'N']
VALUES = {'p': 1, 'N': 3, 'B': 3, 'R': 5, 'Q': 9, 'K': 0}

SQ_RE = re.compile(r'^[a-h][1-8]$')
CLAUSE_RE = re.compile(r'(White|Black):\s*(.*?)(?=\.\s|\.$|$)')
PAWN_RE = re.compile(r'pawns\s+((?:[a-h][1-8]\s*)+|none)')
PIECE_RE = re.compile(r'\b([KQRBN])\s+([a-h][1-8])')
MAT_RE = re.compile(r'Material:\s*(level|white\s*\+\d+|black\s*\+\d+)\.?')


def first_caption(text):
    """The first complete caption, trailing period kept (the reconstructor pools its
    last token; dropping the period moves the readout off-distribution)."""
    m = MAT_RE.search(text)
    return text[:m.end()] if m else text


def square_name(i):
    return 'abcdefgh'[i % 8] + str(i // 8 + 1)


def name_square(s):
    return (int(s[1]) - 1) * 8 + 'abcdefgh'.index(s[0])


def board_to_caption(labels):
    labels = np.asarray(labels)
    white = {p: [] for p in PIECE_ORDER + ['p']}
    black = {p: [] for p in PIECE_ORDER + ['p']}
    for i, c in enumerate(labels):
        if c == BLANK:
            continue
        color, piece = CLASS2PIECE[int(c)]
        (white if color == 'w' else black)[piece].append(square_name(i))

    def clause(d):
        parts = []
        for p in PIECE_ORDER:
            for sq in sorted(d[p]):
                parts.append(f'{p} {sq}')
        parts.append('pawns ' + (' '.join(sorted(d['p'])) if d['p'] else 'none'))
        return ', '.join(parts)

    wv = sum(VALUES[p] * len(white[p]) for p in VALUES)
    bv = sum(VALUES[p] * len(black[p]) for p in VALUES)
    if wv == bv:
        mat = 'level'
    elif wv > bv:
        mat = f'white +{wv - bv}'
    else:
        mat = f'black +{bv - wv}'
    return (f'White to move. White: {clause(white)}. '
            f'Black: {clause(black)}. Material: {mat}.')


def caption_to_claims(text):
    """Parse caption -> dict {square_index: class_index} + material claim.
    Returns (claims, material_str); claims empty dict + material None if unparseable."""
    text = ' '.join(text.split())
    claims = {}
    for color, body in CLAUSE_RE.findall(text):
        pawn_cls = 5 if color == 'Black' else 7
        pm = PAWN_RE.search(body)
        if pm:
            for tok in pm.group(1).split():
                if SQ_RE.match(tok):
                    claims[name_square(tok)] = pawn_cls
        for letter, sq in PIECE_RE.findall(body):
            cls = {'K': 12, 'Q': 11, 'R': 10, 'B': 9, 'N': 8}[letter]
            claims[name_square(sq)] = cls if color == 'White' else 12 - cls
    mm = MAT_RE.search(text)
    return claims, (mm.group(1).replace(' ', '') if mm else None)


if __name__ == '__main__':
    import os, sys
    rng = np.random.default_rng(0)
    # round-trip on real label boards from the frozen run
    y_path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'run2000', 'Y.npy'
    )
    Y = np.load(y_path)
    idx = rng.choice(len(Y), 5000, replace=False)
    bad = 0
    for i in idx:
        cap = board_to_caption(Y[i])
        claims, mat = caption_to_claims(cap)
        truth = {j: int(c) for j, c in enumerate(Y[i]) if c != BLANK}
        if claims != truth or mat is None:
            bad += 1
            if bad <= 2:
                print('MISMATCH:', cap, claims, truth)
    print(f'round-trip: {5000 - bad}/5000 exact')
    assert bad == 0
    # material check against an independent scorer
    for i in idx[:1000]:
        cap = board_to_caption(Y[i])
        _, mat = caption_to_claims(cap)
        wv = sum(VALUES[CLASS2PIECE[int(c)][1]] for c in Y[i] if c != BLANK and CLASS2PIECE[int(c)][0] == 'w')
        bv = sum(VALUES[CLASS2PIECE[int(c)][1]] for c in Y[i] if c != BLANK and CLASS2PIECE[int(c)][0] == 'b')
        want = 'level' if wv == bv else (f'white +{wv-bv}' if wv > bv else f'black +{bv-wv}')
        assert mat == want.replace(' ', ''), (mat, want)
    print('material claims: 1000/1000 consistent')
    print('example:', board_to_caption(Y[idx[0]]))
