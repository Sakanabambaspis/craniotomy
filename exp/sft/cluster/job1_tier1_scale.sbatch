#!/bin/bash
# Job 1: Tier 1 re-scoring (dual-probe + claims.jsonl + occupied-sq recon)
#        + Objective 3 Clean Scale Ladder (1.5B, 3B, 1 epoch on 50,205 rows).
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --job-name=c_j1_scale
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

# 1. Re-score existing clean50k arms with dual-probe + claims.jsonl + occupied-sq recon
for R in runs/clean50k runs/clean50k_grpo runs/clean50k_sft_continue; do
  CK=$R/best_fve
  [ -d "$R/best" ] && CK=$R/best
  $PY gen_verify.py --data $DATA --ckpt $CK --out $R/verify_v2metrics.json --save_claims $R/claims.jsonl --n 2000
  rm -rf runs/ar_gate_j1 && mkdir -p runs/ar_gate_j1
  cp -r runs/ar_sft/best runs/ar_gate_j1/best
  $PY recon.py --skip_train --data $DATA --out runs/ar_gate_j1 --av_ckpt $CK --n 2000
  mv runs/ar_gate_j1/recon_metrics.json $R/recon_occ.json
done

# 2. Clean 1.5B (50,205 rows x 1 epoch, bs=8, accum=1)
OUT1=runs/clean50k_1p5b
$PY train.py --data $DATA --out $OUT1 --model Qwen/Qwen2.5-1.5B-Instruct \
    --bs 8 --accum 1 --max_steps $STEPS --epochs 1 --eval_every 1000
$PY gen_verify.py --data $DATA --model Qwen/Qwen2.5-1.5B-Instruct --ckpt $OUT1/best \
    --out $OUT1/verify.json --save_claims $OUT1/claims.jsonl --n 2000
rm -rf runs/ar_gate_j1 && mkdir -p runs/ar_gate_j1
cp -r runs/ar_sft/best runs/ar_gate_j1/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j1 \
    --av_model Qwen/Qwen2.5-1.5B-Instruct --av_ckpt $OUT1/best --n 2000
mv runs/ar_gate_j1/recon_metrics.json $OUT1/recon_clean.json

# 3. Clean 3B (50,205 rows x 1 epoch, bs=4, accum=2, grad_ckpt)
STEPS3=$($PY -c "import math; print(math.ceil(50205/4))")
OUT3=runs/clean50k_3b
$PY train.py --data $DATA --out $OUT3 --model Qwen/Qwen2.5-3B-Instruct \
    --bs 4 --accum 2 --max_steps $STEPS3 --epochs 1 --eval_every 2000 --grad_ckpt
$PY gen_verify.py --data $DATA --model Qwen/Qwen2.5-3B-Instruct --ckpt $OUT3/best \
    --out $OUT3/verify.json --save_claims $OUT3/claims.jsonl --n 2000
rm -rf runs/ar_gate_j1 && mkdir -p runs/ar_gate_j1
cp -r runs/ar_sft/best runs/ar_gate_j1/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j1 \
    --av_model Qwen/Qwen2.5-3B-Instruct --av_ckpt $OUT3/best --n 2000
mv runs/ar_gate_j1/recon_metrics.json $OUT3/recon_clean.json

echo JOB_DONE
