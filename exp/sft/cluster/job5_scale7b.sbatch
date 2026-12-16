#!/bin/bash
# Job 5: Clean 7B scale rung on PRO 6000 (matched bs=8, accum=1, 1 epoch on 50,205 rows).
#SBATCH --partition=gpu_24h
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=c_j5_7b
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

DATA=sft_data
STEPS=$($PY -c "import math; print(math.ceil(50205/8))")
OUT=runs/clean50k_7b

$PY train.py --data $DATA --out $OUT --model Qwen/Qwen2.5-7B-Instruct \
    --bs 8 --accum 1 --max_steps $STEPS --epochs 1 --eval_every 1000
$PY gen_verify.py --data $DATA --model Qwen/Qwen2.5-7B-Instruct --ckpt $OUT/best \
    --out $OUT/verify.json --save_claims $OUT/claims.jsonl --n 2000

rm -rf runs/ar_gate_j5 && mkdir -p runs/ar_gate_j5
cp -r runs/ar_sft/best runs/ar_gate_j5/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j5 \
    --av_model Qwen/Qwen2.5-7B-Instruct --av_ckpt $OUT/best --n 2000
mv runs/ar_gate_j5/recon_metrics.json $OUT/recon_clean.json

echo JOB_DONE
