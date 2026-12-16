"""Download external subject checkpoints, tokenizer/probes, and Lichess corpus.

Fetches:
  1. Karvonen's chess_llm_interpretability repo -> repo/ (meta.pkl + released L5 probe)
  2. Karvonen's 8-layer subject checkpoint     -> exp/data/ckpt8.pt
  3. Random-init 8-layer control checkpoint    -> exp/data/randominit8.pt
  4. Karvonen's lichess_100mb.csv corpus       -> exp/data/raw/lichess_100mb.csv
"""
import argparse
import os
import shutil
import subprocess
import sys
import zipfile

from paths import DATA_DIR, KARVONEN_REPO_DIR


def ensure_karvonen_repo(repo_dir):
    if (repo_dir / 'models' / 'meta.pkl').exists():
        print(f'[ok] Karvonen repo already present at {repo_dir}')
        return
    print(f'[fetch] Cloning adamkarvonen/chess_llm_interpretability -> {repo_dir}')
    subprocess.run(
        ['git', 'clone', '--depth', '1',
         'https://github.com/adamkarvonen/chess_llm_interpretability.git', str(repo_dir)],
        check=True,
    )


def download_hf_files(data_dir, skip_randominit=False):
    from huggingface_hub import hf_hub_download
    import torch

    data_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = data_dir / 'raw'
    raw_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dst = data_dir / 'ckpt8.pt'
    if not ckpt_dst.exists():
        print('[fetch] Downloading lichess_8layers_ckpt_no_optimizer.pt ->', ckpt_dst)
        src = hf_hub_download(
            repo_id='adamkarvonen/chess_llms',
            filename='lichess_8layers_ckpt_no_optimizer.pt',
        )
        shutil.copyfile(src, ckpt_dst)
    else:
        print(f'[ok] {ckpt_dst} already exists')

    rand_dst = data_dir / 'randominit8.pt'
    if not skip_randominit and not rand_dst.exists():
        try:
            print('[fetch] Downloading randominit_8layers_ckpt_no_optimizer.pt ->', rand_dst)
            src = hf_hub_download(
                repo_id='adamkarvonen/chess_llms',
                filename='randominit_8layers_ckpt_no_optimizer.pt',
            )
            shutil.copyfile(src, rand_dst)
        except Exception as exc:
            print(f'[fallback] Could not fetch randominit checkpoint ({exc}); generating local random-init weights')
            from gpt import GPT
            ck = torch.load(ckpt_dst, map_location='cpu', weights_only=False)
            torch.manual_seed(0)
            model = GPT(ck['model_args'])
            torch.save({'model': model.state_dict(), 'model_args': ck['model_args'], 'iter_num': 0}, rand_dst)
    elif rand_dst.exists():
        print(f'[ok] {rand_dst} already exists')

    csv_dst = raw_dir / 'lichess_100mb.csv'
    if not csv_dst.exists():
        zip_dst = data_dir / 'lichess_100mb.zip'
        if not zip_dst.exists():
            print('[fetch] Downloading lichess_100mb.zip from adamkarvonen/chess_games')
            src = hf_hub_download(
                repo_id='adamkarvonen/chess_games',
                repo_type='dataset',
                filename='lichess_100mb.zip',
            )
            shutil.copyfile(src, zip_dst)
        print('[extract] Unzipping', zip_dst, '->', raw_dir)
        with zipfile.ZipFile(zip_dst) as zf:
            zf.extractall(raw_dir)
    else:
        print(f'[ok] {csv_dst} already exists')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--skip-repo', action='store_true', help='skip cloning chess_llm_interpretability')
    ap.add_argument('--skip-hf', action='store_true', help='skip downloading HuggingFace checkpoints and corpus')
    ap.add_argument('--skip-randominit', action='store_true', help='skip randominit8.pt control checkpoint')
    args = ap.parse_args()

    if not args.skip_repo:
        ensure_karvonen_repo(KARVONEN_REPO_DIR)
    if not args.skip_hf:
        download_hf_files(DATA_DIR, skip_randominit=args.skip_randominit)
    print('Asset setup complete.')


if __name__ == '__main__':
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    main()
