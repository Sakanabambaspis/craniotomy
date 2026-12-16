#!/bin/bash
# CPU work on a GPU node (the account's QoS requires a GPU per job, but this needs no GPU).
# Subject's own greedy move for the rows the question-token experiment uses.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --job-name=labels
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
rm -f "$ROOT/exp/results/run2000/labels_move_part"*.npz "$ROOT/exp/results/run2000/labels_move.npz"
export PYTHONPATH="${PYTHONPATH:-}"
PY="${PYTHON:-python3}"
cd "$ROOT/exp"
$PY harvest_labels.py --part subject --workers 4 --threads 2 --rows results/run2000/labels_rows_requested.npy
echo JOB_DONE
