#!/bin/bash
# Launch AV SFT on one GPU (run inside srun/sbatch with --gres=gpu:1)
cd "$(dirname "$0")"
if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
elif [ -f ../.venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source ../.venv/bin/activate
fi
export TOKENIZERS_PARALLELISM=false
mkdir -p logs
nohup "${PYTHON:-python3}" train.py --out runs/clean50k "$@" > "logs/train_$(date +%m%d_%H%M).log" 2>&1 &
echo "launched, log: logs/$(ls -t logs | head -1)"
