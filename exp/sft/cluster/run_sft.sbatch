#!/bin/bash
#SBATCH --partition=aist4010
#SBATCH --qos=aist4010
#SBATCH --account=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --job-name=av_sft
#SBATCH --output=logs/%x_%j.log

set -ex
export WORK="${WORK:-${TMPDIR:-/tmp}/${USER:-user}_${SLURM_JOB_ID:-$$}}"
export HF_HOME=$WORK/hf
export PIP_CACHE_DIR=$WORK/pip
export PYTHONPATH=$WORK/pylib
export TOKENIZERS_PARALLELISM=false
mkdir -p $WORK
curl -sS https://bootstrap.pypa.io/get-pip.py -o $WORK/get-pip.py
python3 $WORK/get-pip.py --target $WORK/pylib --no-warn-script-location
python3 -m pip install -q --target $WORK/pylib --upgrade torch transformers peft accelerate numpy
python3 -c "import torch; print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0))"
ROOT="${CRANIOTOMY_ROOT:-}"
if [ -z "$ROOT" ]; then
  if [ -n "${SLURM_SUBMIT_DIR:-}" ] && git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel >/dev/null 2>&1; then
    ROOT="$(git -C "$SLURM_SUBMIT_DIR" rev-parse --show-toplevel)"
  elif [ -f "${SLURM_SUBMIT_DIR:-$PWD}/exp/sft/train.py" ]; then
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
  elif [ -f "${SLURM_SUBMIT_DIR:-$PWD}/train.py" ]; then
    ROOT="$(cd "${SLURM_SUBMIT_DIR:-$PWD}/../.." && pwd)"
  else
    ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
  fi
fi
cd "$ROOT/exp/sft"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python3 train.py --out runs/av_sft --bs 8 --max_steps 3000 --eval_every 250 --epochs 6
python3 gen_verify.py --ckpt runs/av_sft/best --out runs/av_sft/verify_metrics.json
echo JOB_DONE
