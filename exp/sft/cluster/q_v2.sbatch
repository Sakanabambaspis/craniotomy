#!/bin/bash
# Question-token verbalizer on caption set v2. ARM=treat: board + move + eval
# statements. ARM=ctrl: matched control, same architecture and steps, every
# question answered with the board caption. Then one ground-truth verification.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=05:00:00
#SBATCH --job-name=q_v2
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/exp/sft
FLAG=""; [ "$ARM" = ctrl ] && FLAG="--control"
DATA=${DATA:-sft_data_v2}
OUT=runs/q_v2_${ARM}$( [ "$DATA" = sft_data_v2 ] && echo '' || echo '_l7' )
$PY train.py --data $DATA --out $OUT --n_queries 4 --bs 8 --max_steps 3000 --eval_every 250 --epochs 6 $FLAG
$PY verify_v2.py --ckpt $OUT/best --out $OUT/verify.json --n 2000 --data $DATA $FLAG
echo JOB_DONE
