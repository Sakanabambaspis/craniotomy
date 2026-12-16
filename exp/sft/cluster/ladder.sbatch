#!/bin/bash
# 1.5B/3B run on gpu_8h, 7B on gpu_24h (partition given to sbatch); --mem=0: nodes report 1 MB to the scheduler
# One rung of the verbalizer capacity ladder: SFT + ground-truth verification.
# submit: SIZE=1.5B BS=8 ACC=1 NAME=av_sft_1p5b sbatch cluster/ladder.sbatch
#SBATCH --partition=gpu_24h        # override on the command line for gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=12:00:00
#SBATCH --job-name=ladder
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
$PY train.py --out runs/$NAME --model Qwen/Qwen2.5-$SIZE-Instruct --bs $BS --accum $ACC \
    --max_steps 3000 --eval_every 250 --epochs 6 $GRAD_CKPT
$PY gen_verify.py --model Qwen/Qwen2.5-$SIZE-Instruct --ckpt runs/$NAME/best \
    --out runs/$NAME/verify_metrics.json --n 2000
echo JOB_DONE
