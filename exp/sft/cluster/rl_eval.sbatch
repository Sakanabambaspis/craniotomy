#!/bin/bash
# Evaluation only (no training): for each round-trip-RL run, verify best_fve and final
# against ground truth and score the round trip. Test is opened once per checkpoint.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --job-name=rl_eval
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
for run in rl_grpo rl_sft_continue; do
  for ck in best_fve final; do
    [ -f runs/$run/verify_$ck.json ] || \
      $PY gen_verify.py --ckpt runs/$run/$ck --out runs/$run/verify_$ck.json --n 2000
    $PY recon.py --skip_train --out runs/ar_sft --av_ckpt runs/$run/$ck --n 2000
    mv runs/ar_sft/recon_metrics.json runs/$run/recon_$ck.json
  done
done
echo JOB_DONE
