#!/bin/bash
# Distillation arm: verbalizer trained on captions written by the frozen probe,
# and its matched control trained on ground-truth captions over the same rows.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=05:00:00
#SBATCH --job-name=distill
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/exp/sft
DATA=${DATA:-sft_data_distill}
OUT=runs/av_$(basename $DATA)
$PY train.py --data $DATA --out $OUT --bs 8 --max_steps 3000 --eval_every 250 --epochs 6
$PY gen_verify.py --data $DATA --ckpt $OUT/best --out $OUT/verify.json --n 2000
echo JOB_DONE
