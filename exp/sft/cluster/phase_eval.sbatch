#!/bin/bash
# Phase-stratified ground-truth verification (no training): precision/recall per move
# range, the constant starting-position reference, and lift over it. One test pass per
# checkpoint. RUNS="run:model run:model ..." selects the checkpoints.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --job-name=phase_eval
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
for item in $RUNS; do
  run=${item%%:*}; model=${item#*:}
  $PY gen_verify.py --model Qwen/Qwen2.5-$model-Instruct --ckpt runs/$run --out runs/$run/verify_by_phase.json --n 2000
done
echo JOB_DONE
