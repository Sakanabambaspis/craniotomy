#!/bin/bash
# --mem=0 because these nodes report 1 MB to the scheduler
# Reconstructor (caption -> activation) + channel test + round trip on the 0.5B verbalizer.
# Also re-verifies the 0.5B verbalizer with the probe-caption reference line.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --job-name=recon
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
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${PYTHON:-python3}"
$PY -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
cd "$ROOT/exp/sft"
$PY gen_verify.py --ckpt runs/av_sft/best --out runs/av_sft/verify_metrics.json --n 2000
$PY recon.py --out runs/ar_sft --av_ckpt runs/av_sft/best --n 2000
echo JOB_DONE
