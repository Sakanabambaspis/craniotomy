#!/bin/bash
# Launch AV SFT on one GPU (run inside srun/sbatch with --gres=gpu:1)
cd "$(dirname "$0")"
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
mkdir -p logs
nohup python train.py --out runs/av_sft "$@" > logs/train_$(date +%m%d_%H%M).log 2>&1 &
echo "launched, log: logs/$(ls -t logs | head -1)"
