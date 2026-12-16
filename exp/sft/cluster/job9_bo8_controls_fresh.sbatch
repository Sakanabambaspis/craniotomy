#!/bin/bash
# Job 9: Best-of-8 controls (random-of-8, per-square majority-vote-of-8, oracle-of-8)
#        on the original 2,000-position test draw + fresh disjoint 2,000-position draw
#        from the remaining 8,483 held-out test vectors (sampling & scoring only).
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=c_j9_bo8ctrl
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

# 1. Original 2,000-position draw (seed=0): Best-of-8 with random/majority/oracle controls
$PY gen_verify.py --data $DATA --ckpt runs/clean50k/best \
    --rerank_n 8 --recon_ckpt runs/ar_sft/best \
    --out runs/clean50k/verify_rerank8_controls.json \
    --save_claims runs/clean50k/claims_rerank8.jsonl \
    --save_controls_claims_dir runs/clean50k --n 2000 --seed 0

$PY gen_verify.py --data $DATA --ckpt runs/nla_improved/best \
    --rerank_n 8 --recon_ckpt runs/ar_improved/best \
    --out runs/nla_improved/verify_rerank8_controls.json \
    --save_claims runs/nla_improved/claims_rerank8.jsonl \
    --save_controls_claims_dir runs/nla_improved --n 2000 --seed 0

$PY gen_verify.py --data $DATA --model Qwen/Qwen2.5-1.5B-Instruct --ckpt runs/nla_improved_1p5b/best \
    --rerank_n 8 --recon_ckpt runs/ar_improved/best \
    --out runs/nla_improved_1p5b/verify_rerank8_controls.json \
    --save_claims runs/nla_improved_1p5b/claims_rerank8.jsonl \
    --save_controls_claims_dir runs/nla_improved_1p5b --n 2000 --seed 0

# 2. Fresh disjoint 2,000-position draw from the remaining 8,483 held-out vectors
$PY gen_verify.py --data $DATA --ckpt runs/clean50k/best \
    --out runs/clean50k/verify_fresh2k.json \
    --save_claims runs/clean50k/claims_fresh2k.jsonl \
    --exclude_seed 0 --exclude_n 2000 --seed 1 --n 2000

$PY gen_verify.py --data $DATA --ckpt runs/nla_improved/best \
    --out runs/nla_improved/verify_fresh2k.json \
    --save_claims runs/nla_improved/claims_fresh2k.jsonl \
    --exclude_seed 0 --exclude_n 2000 --seed 1 --n 2000

$PY gen_verify.py --data $DATA --ckpt runs/nla_improved/best \
    --rerank_n 8 --recon_ckpt runs/ar_improved/best \
    --out runs/nla_improved/verify_fresh2k_rerank8.json \
    --save_claims runs/nla_improved/claims_fresh2k_rerank8.jsonl \
    --exclude_seed 0 --exclude_n 2000 --seed 1 --n 2000

$PY gen_verify.py --data $DATA --model Qwen/Qwen2.5-1.5B-Instruct --ckpt runs/nla_improved_1p5b/best \
    --rerank_n 8 --recon_ckpt runs/ar_improved/best \
    --out runs/nla_improved_1p5b/verify_fresh2k_rerank8.json \
    --save_claims runs/nla_improved_1p5b/claims_fresh2k_rerank8.jsonl \
    --exclude_seed 0 --exclude_n 2000 --seed 1 --n 2000

$PY stats_eval.py
echo JOB_DONE
