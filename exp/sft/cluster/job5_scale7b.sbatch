#!/bin/bash
# Job 5: Clean 7B scale rung on PRO 6000 (matched bs=8, accum=1, 1 epoch on 50,205 rows).
#SBATCH --partition=gpu_24h
#SBATCH --gres=gpu:pro6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=c_j5_7b
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/exp/sft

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
