#!/bin/bash
# Does the reconstruction improve when the captions also carry the move and the
# evaluation? Same reconstructor, same data rows, richer text.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --job-name=recon_v2
#SBATCH --output=logs/%x_%j.log

set -ex
ROOT="${CRANIOTOMY_ROOT:-}"
if [ -z "$ROOT" ]; then
  if [ -n "${SLURM_SUBMIT_DIR:-}" ] && git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel)"
  elif [ -f "${SLURM_SUBMIT_DIR:-$PWD}/exp/sft/train.py" ]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
  elif [ -f "${SLURM_SUBMIT_DIR:-$PWD}/train.py" ]; then
    ROOT="$(cd "${SLURM_SUBMIT_DIR:-$PWD}/../.." && pwd)"
  else
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
  fi
fi
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
PY="${PYTHON:-python3}"
cd "$ROOT/exp/sft"
if [ -f runs/ar_v2/best/recon_head.pt ]; then
  $PY recon.py --skip_train --data sft_data_v2 --out runs/ar_v2 --n 2000
else
  $PY recon.py --data sft_data_v2 --out runs/ar_v2 --n 2000
fi
echo JOB_DONE
