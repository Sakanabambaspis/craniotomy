#!/bin/bash
# Job 4: Secondary Objective — Improved NLA Architecture (MLP+RMSNorm P, K=32, full FT, 3 epochs)
#        + Improved Reconstructor (mean pool + MLP head, 3 epochs) + Best-of-8 Round-Trip Reranking.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --job-name=c_j4_imp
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
AR_STEPS=$($PY -c "import math; print(3 * math.ceil(50205/16))")
AV_STEPS=$($PY -c "import math; print(3 * math.ceil(50205/16))")

# 1. Improved Reconstructor (mean pool + MLP head, 3 epochs)
$PY recon.py --data $DATA --out runs/ar_improved --av_ckpt runs/clean50k/best \
    --pool mean --head_type mlp --bs 16 --accum 1 --epochs 3 --max_steps $AR_STEPS --eval_every 1000 --n 2000

# 2. Improved Verbalizer (0.5B full FT, MLP+RMSNorm P, K=32, 3 epochs)
$PY train.py --data $DATA --out runs/nla_improved \
    --proj mlp --K 32 --full_ft --bs 16 --accum 2 --epochs 3 --max_steps $AV_STEPS \
    --lr_p 1e-3 --lr_lm 5e-5 --eval_every 1000
$PY gen_verify.py --data $DATA --ckpt runs/nla_improved/best \
    --out runs/nla_improved/verify.json --save_claims runs/nla_improved/claims.jsonl --n 2000

rm -rf runs/ar_gate_j4 && mkdir -p runs/ar_gate_j4
cp -r runs/ar_improved/best runs/ar_gate_j4/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j4 --av_ckpt runs/nla_improved/best --n 2000
mv runs/ar_gate_j4/recon_metrics.json runs/nla_improved/recon_clean.json

# 3. Best-of-8 Round-Trip Reranking (pure NLA inference-time search)
$PY gen_verify.py --data $DATA --ckpt runs/nla_improved/best \
    --rerank_n 8 --recon_ckpt runs/ar_improved/best \
    --out runs/nla_improved/verify_rerank8.json --save_claims runs/nla_improved/claims_rerank8.jsonl --n 2000

$PY gen_verify.py --data $DATA --ckpt runs/clean50k/best \
    --rerank_n 8 --recon_ckpt runs/ar_sft/best \
    --out runs/clean50k/verify_rerank8.json --save_claims runs/clean50k/claims_rerank8.jsonl --n 2000

echo JOB_DONE
