#!/bin/bash
# Job 7: Clean ablation of nla_improved (3-epoch LoRA vs MLP+RMSNorm K=32 vs 1-ep full FT).
#SBATCH --partition=gpu_24h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=c_j7_abl
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/exp/sft

DATA=sft_data
STEPS1=$($PY -c "import math; print(math.ceil(50205/8))")
STEPS3=$($PY -c "import math; print(3 * math.ceil(50205/16))")
STEPS1_16=$($PY -c "import math; print(math.ceil(50205/16))")

# 1. 3-epoch LoRA (linear P, K=16)
$PY train.py --data $DATA --out runs/clean50k_3ep --bs 16 --accum 2 --epochs 3 --max_steps $STEPS3 --eval_every 1000
$PY gen_verify.py --data $DATA --ckpt runs/clean50k_3ep/best --out runs/clean50k_3ep/verify.json --save_claims runs/clean50k_3ep/claims.jsonl --n 2000

# 2. MLP+RMSNorm P, K=32, 1-epoch LoRA
$PY train.py --data $DATA --out runs/clean50k_mlp_k32 --proj mlp --K 32 --bs 8 --accum 1 --epochs 1 --max_steps $STEPS1 --eval_every 500
$PY gen_verify.py --data $DATA --ckpt runs/clean50k_mlp_k32/best --out runs/clean50k_mlp_k32/verify.json --save_claims runs/clean50k_mlp_k32/claims.jsonl --n 2000

# 3. Full FT, linear P, K=16, 1 epoch
$PY train.py --data $DATA --out runs/clean50k_fullft_1ep --full_ft --bs 16 --accum 2 --epochs 1 --max_steps $STEPS1_16 --lr_lm 5e-5 --eval_every 500
$PY gen_verify.py --data $DATA --ckpt runs/clean50k_fullft_1ep/best --out runs/clean50k_fullft_1ep/verify.json --save_claims runs/clean50k_fullft_1ep/claims.jsonl --n 2000

echo JOB_DONE
