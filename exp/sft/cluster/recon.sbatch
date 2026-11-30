#!/bin/bash
# --mem=0 because these nodes report 1 MB to the scheduler
# Reconstructor (caption -> activation) + channel test + round trip on the 0.5B verbalizer.
# Also re-verifies the 0.5B verbalizer with the probe-caption reference line.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --job-name=recon
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
export HF_HOME=$CRANIOTOMY_ROOT/craniotomy/hf
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
$PY -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
cd $CRANIOTOMY_ROOT/craniotomy/sft
$PY gen_verify.py --ckpt runs/av_sft/best --out runs/av_sft/verify_metrics.json --n 2000
$PY recon.py --out runs/ar_sft --av_ckpt runs/av_sft/best --n 2000
echo JOB_DONE
