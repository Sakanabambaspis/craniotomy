#!/bin/bash
# Job 3: Objective 4 Clean RL Headroom (warm5k -> Dr. GRPO vs SFT-continue) + clean50k Dr. GRPO.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --job-name=c_j3_rl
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
STEPS5K=$($PY -c "import math; print(math.ceil(5000/8))")

# 1. Weak warm-start (5,000 rows x 1 epoch, bs=8, accum=1)
$PY train.py --data $DATA --out runs/warm5k --max_rows 5000 --bs 8 --accum 1 --max_steps $STEPS5K --epochs 1 --eval_every 100
$PY gen_verify.py --data $DATA --ckpt runs/warm5k/best --out runs/warm5k/verify.json --save_claims runs/warm5k/claims.jsonl --n 2000
rm -rf runs/ar_gate_j3 && mkdir -p runs/ar_gate_j3
cp -r runs/ar_sft/best runs/ar_gate_j3/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j3 --av_ckpt runs/warm5k/best --n 2000
mv runs/ar_gate_j3/recon_metrics.json runs/warm5k/recon_clean.json

# 2. RL headroom test from warm5k: Dr. GRPO vs matched SFT-continue
$PY rl.py --mode grpo --no_std_norm --temperature 0.8 --data $DATA --out runs/warm5k_drgrpo \
    --ckpt runs/warm5k/best --recon runs/ar_sft/best --max_steps 800 --eval_every 100 --n_eval 512
$PY gen_verify.py --data $DATA --ckpt runs/warm5k_drgrpo/best_fve \
    --out runs/warm5k_drgrpo/verify.json --save_claims runs/warm5k_drgrpo/claims.jsonl --n 2000
rm -rf runs/ar_gate_j3 && mkdir -p runs/ar_gate_j3
cp -r runs/ar_sft/best runs/ar_gate_j3/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j3 --av_ckpt runs/warm5k_drgrpo/best_fve --n 2000
mv runs/ar_gate_j3/recon_metrics.json runs/warm5k_drgrpo/recon_best_fve.json

$PY rl.py --mode sft_continue --data $DATA --out runs/warm5k_sft_continue \
    --ckpt runs/warm5k/best --recon runs/ar_sft/best --max_steps 800 --eval_every 100 --n_eval 512
$PY gen_verify.py --data $DATA --ckpt runs/warm5k_sft_continue/best_fve \
    --out runs/warm5k_sft_continue/verify.json --save_claims runs/warm5k_sft_continue/claims.jsonl --n 2000
rm -rf runs/ar_gate_j3 && mkdir -p runs/ar_gate_j3
cp -r runs/ar_sft/best runs/ar_gate_j3/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j3 --av_ckpt runs/warm5k_sft_continue/best_fve --n 2000
mv runs/ar_gate_j3/recon_metrics.json runs/warm5k_sft_continue/recon_best_fve.json

# 3. Dr. GRPO from clean50k (fixes opening exactness regression?)
$PY rl.py --mode grpo --no_std_norm --temperature 0.7 --data $DATA --out runs/clean50k_drgrpo \
    --ckpt runs/clean50k/best --recon runs/ar_sft/best --max_steps 800 --eval_every 100 --n_eval 512
$PY gen_verify.py --data $DATA --ckpt runs/clean50k_drgrpo/best_fve \
    --out runs/clean50k_drgrpo/verify.json --save_claims runs/clean50k_drgrpo/claims.jsonl --n 2000
rm -rf runs/ar_gate_j3 && mkdir -p runs/ar_gate_j3
cp -r runs/ar_sft/best runs/ar_gate_j3/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j3 --av_ckpt runs/clean50k_drgrpo/best_fve --n 2000
mv runs/ar_gate_j3/recon_metrics.json runs/clean50k_drgrpo/recon_best_fve.json

echo JOB_DONE
