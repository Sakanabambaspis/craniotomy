#!/bin/bash
# Job 2: Objective 2 Subject Dial (Layer 3) + Clean Question Tokens (L5 & fixed L7)
#        + Clean 24k Distillation Pair (probe vs truth).
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --job-name=c_j2_dial_q
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/exp/sft

STEPS50=$($PY -c "import math; print(math.ceil(50205/8))")
STEPS24=$($PY -c "import math; print(math.ceil(24000/8))")

# 1. Layer-3 subject-quality dial (50,205 rows, 1 epoch, bs=8, accum=1)
$PY train.py --data sft_data_l3 --out runs/clean50k_l3 --bs 8 --accum 1 --max_steps $STEPS50 --epochs 1 --eval_every 500
$PY gen_verify.py --data sft_data_l3 --ckpt runs/clean50k_l3/best --probe_layer 3 \
    --out runs/clean50k_l3/verify.json --save_claims runs/clean50k_l3/claims.jsonl --n 2000

# 2. Clean question-token arms (24k rows, 1 epoch, bs=8, accum=1)
$PY train.py --data sft_data_v2 --out runs/clean_q_v2_treat --n_queries 4 --bs 8 --accum 1 --max_steps $STEPS24 --epochs 1 --eval_every 500
$PY verify_v2.py --ckpt runs/clean_q_v2_treat/best --data sft_data_v2 --out runs/clean_q_v2_treat/verify.json --n 2000

$PY train.py --data sft_data_v2 --out runs/clean_q_v2_ctrl --n_queries 4 --control --bs 8 --accum 1 --max_steps $STEPS24 --epochs 1 --eval_every 500
$PY verify_v2.py --ckpt runs/clean_q_v2_ctrl/best --data sft_data_v2 --out runs/clean_q_v2_ctrl/verify.json --n 2000 --control

$PY train.py --data sft_data_v2_l7 --out runs/clean_q_v2_treat_l7 --n_queries 4 --bs 8 --accum 1 --max_steps $STEPS24 --epochs 1 --eval_every 500
$PY verify_v2.py --ckpt runs/clean_q_v2_treat_l7/best --data sft_data_v2_l7 --out runs/clean_q_v2_treat_l7/verify.json --n 2000

# 3. Clean 24k distillation pair (24k rows, 1 epoch, bs=8, accum=1)
$PY train.py --data sft_data_distill --out runs/clean_distill --bs 8 --accum 1 --max_steps $STEPS24 --epochs 1 --eval_every 500
$PY gen_verify.py --data sft_data_distill --ckpt runs/clean_distill/best \
    --out runs/clean_distill/verify.json --save_claims runs/clean_distill/claims.jsonl --n 2000

$PY train.py --data sft_data_gt24 --out runs/clean_gt24 --bs 8 --accum 1 --max_steps $STEPS24 --epochs 1 --eval_every 500
$PY gen_verify.py --data sft_data_gt24 --ckpt runs/clean_gt24/best \
    --out runs/clean_gt24/verify.json --save_claims runs/clean_gt24/claims.jsonl --n 2000

echo JOB_DONE
