#!/bin/bash
# No-SFT arm: round-trip GRPO from the untuned LM with a random projection P.
# Same steps, sampling, reward and KL as rl.sbatch; only the initialisation differs.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=rl_nosft
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/sft
OUT=runs/rl_nosft
$PY rl.py --mode grpo --ckpt base --out $OUT --max_steps 800 --eval_every 50
for ck in best_fve final; do
  $PY gen_verify.py --ckpt $OUT/$ck --out $OUT/verify_$ck.json --n 2000
  $PY recon.py --skip_train --out runs/ar_sft --av_ckpt $OUT/$ck --n 2000
  mv runs/ar_sft/recon_metrics.json $OUT/recon_$ck.json
done
echo JOB_DONE
