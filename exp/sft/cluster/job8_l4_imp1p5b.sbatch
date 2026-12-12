#!/bin/bash
# Job 8: Layer-4 subject-quality dial + Improved 1.5B verbalizer + Best-of-8 reranking.
#SBATCH --partition=gpu_24h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=c_j8_l4_15b
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/exp/sft

# 1. Layer-4 subject dial (50,205 rows, 1 epoch, bs=8, accum=1)
STEPS1=$($PY -c "import math; print(math.ceil(50205/8))")
$PY train.py --data sft_data_l4 --out runs/clean50k_l4 --bs 8 --accum 1 --max_steps $STEPS1 --epochs 1 --eval_every 500
$PY gen_verify.py --data sft_data_l4 --ckpt runs/clean50k_l4/best --probe_layer 4 \
    --out runs/clean50k_l4/verify.json --save_claims runs/clean50k_l4/claims.jsonl --n 2000

# 2. Improved 1.5B (MLP+RMSNorm, K=32, full FT, 3 epochs) + Best-of-8 reranking
STEPS3=$($PY -c "import math; print(3 * math.ceil(50205/8))")
OUT=runs/nla_improved_1p5b
$PY train.py --data sft_data --out $OUT --model Qwen/Qwen2.5-1.5B-Instruct \
    --proj mlp --K 32 --full_ft --grad_ckpt --bs 8 --accum 4 --epochs 3 --max_steps $STEPS3 \
    --lr_p 1e-3 --lr_lm 3e-5 --eval_every 2000
$PY gen_verify.py --data sft_data --model Qwen/Qwen2.5-1.5B-Instruct --ckpt $OUT/best \
    --out $OUT/verify.json --save_claims $OUT/claims.jsonl --n 2000

rm -rf runs/ar_gate_j8 && mkdir -p runs/ar_gate_j8
cp -r runs/ar_improved/best runs/ar_gate_j8/best
$PY recon.py --skip_train --data sft_data --out runs/ar_gate_j8 \
    --av_model Qwen/Qwen2.5-1.5B-Instruct --av_ckpt $OUT/best --n 2000
mv runs/ar_gate_j8/recon_metrics.json $OUT/recon_clean.json

$PY gen_verify.py --data sft_data --model Qwen/Qwen2.5-1.5B-Instruct --ckpt $OUT/best \
    --rerank_n 8 --recon_ckpt runs/ar_improved/best \
    --out $OUT/verify_rerank8.json --save_claims $OUT/claims_rerank8.jsonl --n 2000

echo JOB_DONE
