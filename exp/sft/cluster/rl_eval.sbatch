#!/bin/bash
# Evaluation only (no training): for each round-trip-RL run, verify best_fve and final
# against ground truth and score the round trip. Test is opened once per checkpoint.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --job-name=rl_eval
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/sft
for run in rl_grpo rl_sft_continue; do
  for ck in best_fve final; do
    [ -f runs/$run/verify_$ck.json ] || \
      $PY gen_verify.py --ckpt runs/$run/$ck --out runs/$run/verify_$ck.json --n 2000
    $PY recon.py --skip_train --out runs/ar_sft --av_ckpt runs/$run/$ck --n 2000
    mv runs/ar_sft/recon_metrics.json runs/$run/recon_$ck.json
  done
done
echo JOB_DONE
