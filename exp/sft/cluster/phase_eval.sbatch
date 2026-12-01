#!/bin/bash
# Phase-stratified ground-truth verification (no training): precision/recall per move
# range, the constant starting-position reference, and lift over it. One test pass per
# checkpoint. RUNS="run:model run:model ..." selects the checkpoints.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --job-name=phase_eval
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/sft
for item in $RUNS; do
  run=${item%%:*}; model=${item#*:}
  $PY gen_verify.py --model Qwen/Qwen2.5-$model-Instruct --ckpt runs/$run --out runs/$run/verify_by_phase.json --n 2000
done
echo JOB_DONE
