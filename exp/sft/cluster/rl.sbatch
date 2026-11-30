#!/bin/bash
# Round-trip RL (MODE=grpo) or its matched control (MODE=sft_continue), then one
# ground-truth verification + round-trip evaluation each for best_fve and final.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=rl
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
$PY -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
cd $CRANIOTOMY_ROOT/craniotomy/sft
OUT=runs/rl_${MODE}
$PY rl.py --mode $MODE --out $OUT --max_steps 800 --eval_every 50
for ck in best_fve final; do
  $PY gen_verify.py --ckpt $OUT/$ck --out $OUT/verify_$ck.json --n 2000
  $PY recon.py --skip_train --out runs/ar_sft --av_ckpt $OUT/$ck --n 2000
  mv runs/ar_sft/recon_metrics.json $OUT/recon_$ck.json
done
echo JOB_DONE
