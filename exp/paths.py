"""Portable repository paths with environment-variable overrides.

Defaults resolve relative to the repository root so scripts can be launched from
the root directory, exp/, or exp/sft/ without hardcoded local paths.
"""
import os
import pickle
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = Path(__file__).resolve().parent
SFT_DIR = EXP_DIR / 'sft'
DATA_DIR = Path(os.environ.get('CRANIOTOMY_DATA_DIR', EXP_DIR / 'data'))
RESULTS_DIR = Path(os.environ.get('CRANIOTOMY_RESULTS_DIR', EXP_DIR / 'results'))
KARVONEN_REPO_DIR = Path(os.environ.get('KARVONEN_REPO_DIR', PROJECT_ROOT / 'repo'))


def _first_existing(candidates):
    for p in candidates:
        if p and Path(p).exists():
            return Path(p)
    return None


def meta_path():
    """Return path to Karvonen's character tokenizer metadata (meta.pkl)."""
    env = os.environ.get('CRANIOTOMY_META')
    candidates = [
        env,
        KARVONEN_REPO_DIR / 'models' / 'meta.pkl',
        DATA_DIR / 'meta.pkl',
    ]
    found = _first_existing(candidates)
    if found is not None:
        return found
    raise FileNotFoundError(
        'Could not find meta.pkl. Run `python exp/download_assets.py` or clone '
        'https://github.com/adamkarvonen/chess_llm_interpretability into repo/ '
        '(or set CRANIOTOMY_META / KARVONEN_REPO_DIR).'
    )


def load_meta(path=None):
    """Lazily load Karvonen's meta.pkl dict (itos / stoi)."""
    target = Path(path) if path is not None else meta_path()
    with open(target, 'rb') as fh:
        return pickle.load(fh)


def released_probe_path(layer=5):
    """Return path to Karvonen's released linear piece probe for the given layer."""
    fname = f'tf_lens_lichess_8layers_ckpt_no_optimizer_chess_piece_probe_layer_{layer}.pth'
    env = os.environ.get('CRANIOTOMY_RELEASED_PROBE')
    candidates = [
        env,
        KARVONEN_REPO_DIR / 'linear_probes' / 'saved_probes' / fname,
        DATA_DIR / fname,
    ]
    found = _first_existing(candidates)
    if found is not None:
        return found
    raise FileNotFoundError(
        f'Could not find released probe {fname}. Run `python exp/download_assets.py` '
        'or clone https://github.com/adamkarvonen/chess_llm_interpretability into repo/ '
        '(or set CRANIOTOMY_RELEASED_PROBE / KARVONEN_REPO_DIR).'
    )


def stockfish_path():
    """Return path to the Stockfish binary (STOCKFISH_BIN, PATH, or exp/tools)."""
    env = os.environ.get('STOCKFISH_BIN')
    if env:
        return env
    which = shutil.which('stockfish')
    if which:
        return which
    return str(EXP_DIR / 'tools' / 'stockfish' / 'stockfish' / 'stockfish-ubuntu-x86-64-avx2')
