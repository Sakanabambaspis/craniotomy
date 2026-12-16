#!/bin/bash
# Question-token verbalizer on caption set v2. ARM=treat: board + move + eval
# statements. ARM=ctrl: matched control, same architecture and steps, every
# question answered with the board caption. Then one ground-truth verification.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=05:00:00
#SBATCH --job-name=q_v2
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
cd "$ROOT/exp/sft"
FLAG=""; [ "$ARM" = ctrl ] && FLAG="--control"
DATA=${DATA:-sft_data_v2}
OUT=runs/q_v2_${ARM}$( [ "$DATA" = sft_data_v2 ] && echo '' || echo '_l7' )
$PY train.py --data $DATA --out $OUT --n_queries 4 --bs 8 --max_steps 3000 --eval_every 250 --epochs 6 $FLAG
$PY verify_v2.py --ckpt $OUT/best --out $OUT/verify.json --n 2000 --data $DATA $FLAG
echo JOB_DONE
