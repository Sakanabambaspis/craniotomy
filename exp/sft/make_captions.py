"""Stage 1: build the SFT dataset from the frozen run2000 harvest.

Splits reuse the frozen game-level split (games.pkl); test positions are
exported for later generation/verification only. Activations: layer 5
(the calibrated probe layer). Caption targets: board truth via caption_lib.
"""
import json
import os
import pickle
import sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from caption_lib import board_to_caption

RUN = os.environ.get('CRANIOTOMY_RUN', os.path.normpath(os.path.join(HERE, '..', 'results', 'run2000')))
LAYER = int(os.environ.get('CAP_LAYER', '5'))
OUT = os.path.join(HERE, 'sft_data' if LAYER == 5 else f'sft_data_l{LAYER}')
os.makedirs(OUT, exist_ok=True)

Y = np.load(f'{RUN}/Y.npy')
M = np.load(f'{RUN}/meta.npz', allow_pickle=True)
X = np.load(f'{RUN}/X.npy', mmap_mode='r')          # (8, N, 512) fp16
X5 = np.asarray(X[LAYER])                            # (N, 512) — one copy, ~73 MB
spt = M['split']
gid = M['game_id']

d = pickle.load(open(f'{RUN}/games.pkl', 'rb'))
gtr, gva, gte = d['split']
print(f'games: train {len(gtr)} val {len(gva)} test {len(gte)}')

def write(split_name):
    rows = np.where(spt == split_name)[0]
    acts = X5[rows].astype(np.float16)
    np.save(f'{OUT}/acts_{split_name}.npy', acts)
    n = 0
    with open(f'{OUT}/captions_{split_name}.jsonl', 'w') as f:
        for k, i in enumerate(rows):
            f.write(json.dumps({'row': int(i), 'game': int(gid[i]),
                                'caption': board_to_caption(Y[i])}) + '\n')
            n += 1
    return n, len(acts)

ntr, ntr_a = write('train')
nva, nva_a = write('val')
nte, nte_a = write('test')

# frozen normalization stats from TRAIN activations only
tr = np.load(f'{OUT}/acts_train.npy')
np.savez(f'{OUT}/norm_stats.npz', mean=tr.astype(np.float32).mean(0),
         std=tr.astype(np.float32).std(0) + 1e-6)

# test export for generation+verification (activations + labels + metadata)
te_rows = np.where(spt == 'test')[0]
np.savez(f'{OUT}/test_eval.npz', acts=X5[te_rows].astype(np.float16),
         labels=Y[te_rows], game=gid[te_rows], move_num=M['move_num'][te_rows],
         material=M['material'][te_rows])

lens = []
with open(f'{OUT}/captions_train.jsonl') as f:
    for line in f:
        lens.append(len(json.loads(line)['caption'].split()))
lens = np.array(lens)
manifest = {'layer': LAYER, 'n_train': ntr, 'n_val': nva, 'n_test': nte,
            'caption_words_mean': float(lens.mean()), 'caption_words_p95': float(np.percentile(lens, 95)),
            'caption_words_max': int(lens.max()), 'frozen_run': RUN}
json.dump(manifest, open(f'{OUT}/manifest.json', 'w'), indent=2)
print(json.dumps(manifest, indent=2))
