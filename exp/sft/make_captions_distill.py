"""Caption sets for the distillation arm, and its matched control.

  MODE=probe : caption written from the frozen layer-5 probe's own reading
               (the teacher is the probe, so the text inherits the probe's errors)
  MODE=truth : caption written from the game record (the control)

Both use the same 24,000 train / 2,048 validation rows, the same activation
rows, and plain board captions (no question tokens), so the only difference is
the label source. Output: sft_data_distill / sft_data_gt24.
"""
import json, os, shutil
import numpy as np
import torch

from caption_lib import board_to_caption

HERE = os.path.dirname(os.path.abspath(__file__))
RUN = os.environ.get('CRANIOTOMY_RUN', os.path.normpath(os.path.join(HERE, '..', 'results', 'run2000')))
MODE = os.environ.get('MODE', 'probe')
OUT = os.path.join(HERE, 'sft_data_distill' if MODE == 'probe' else 'sft_data_gt24')


def main():
    os.makedirs(OUT, exist_ok=True)
    Y = np.load(f'{RUN}/Y.npy').astype(np.int64)
    M = np.load(f'{RUN}/meta.npz')
    rows = json.load(open(f'{RUN}/labels_rows.json'))
    acts = {s: np.load(f'{HERE}/sft_data/acts_{s}.npy') for s in ['train', 'val']}
    T = np.load(f'{HERE}/sft_data/test_eval.npz')

    # probe predictions for every train/val row (same arithmetic as analyze.py)
    p = torch.load(f'{RUN}/probe_L5.pt', map_location='cpu', weights_only=False)
    Wt, ym = p['W'], p['ym']
    Xm = torch.from_numpy(acts['train'].astype(np.float32)).mean(0)

    def probe_pred(x):
        lg = torch.einsum('nd,dsk->nsk', torch.from_numpy(x.astype(np.float32)) - Xm, Wt) + ym
        return lg.argmax(-1).numpy().astype(np.int64)

    split_of = M['split']
    for s, key in [('train', 'train_rows'), ('val', 'val_rows')]:
        # labels_rows.json stores GLOBAL harvest rows; convert to positions inside the split
        global_rows = np.sort(np.asarray(rows[key], dtype=np.int64))
        split_idx = np.flatnonzero(split_of == s)
        idx = np.searchsorted(split_idx, global_rows)
        # captions for EVERY row of the split (the trainer selects rows with {s}_rows.npy)
        lab_all = probe_pred(acts[s]) if MODE == 'probe' else Y[split_idx]
        with open(f'{OUT}/captions_{s}.jsonl', 'w') as f:
            for k, (g, lab_i) in enumerate(zip(split_idx, lab_all)):
                f.write(json.dumps({'row': int(g), 'caption': board_to_caption(lab_i)}) + '\n')
        lab = lab_all[idx]
        np.save(f'{OUT}/acts_{s}.npy', acts[s])          # FULL split: gen_verify needs the true train mean
        np.save(f'{OUT}/{s}_rows.npy', idx)              # trainer subsets to these rows
        agree = float((lab == Y[global_rows]).mean())
        print(f'{s}: {len(idx):,} rows, caption agrees with the game record {agree:.4f}')

    shutil.copy(f'{HERE}/sft_data/norm_stats.npz', f'{OUT}/norm_stats.npz')
    shutil.copy(f'{HERE}/sft_data/test_eval.npz', f'{OUT}/test_eval.npz')
    json.dump({'mode': MODE, 'teacher': 'frozen layer-5 ridge probe' if MODE == 'probe' else 'game record',
               'n_train': len(rows['train_rows']), 'n_val': len(rows['val_rows'])},
              open(f'{OUT}/manifest.json', 'w'), indent=2)
    print('written', OUT)


if __name__ == '__main__':
    main()
