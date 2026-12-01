#!/bin/bash
# Does the reconstruction improve when the captions also carry the move and the
# evaluation? Same reconstructor, same data rows, richer text.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=04:00:00
#SBATCH --job-name=recon_v2
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/exp/sft
if [ -f runs/ar_v2/best/recon_head.pt ]; then
  $PY recon.py --skip_train --data sft_data_v2 --out runs/ar_v2 --n 2000
else
  $PY recon.py --data sft_data_v2 --out runs/ar_v2 --n 2000
fi
echo JOB_DONE
