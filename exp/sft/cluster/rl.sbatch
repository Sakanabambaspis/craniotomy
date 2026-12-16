#!/bin/bash
# Round-trip RL (MODE=grpo) or its matched control (MODE=sft_continue), then one
# ground-truth verification + round-trip evaluation each for best_fve and final.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=rl
#SBATCH --output=logs/%x_%j.log

set -ex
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
export HF_HOME="${HF_HOME:-$ROOT/.cache/huggingface}"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY="${PYTHON:-python3}"
$PY -c "import torch; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
cd "$ROOT/exp/sft"
OUT=runs/rl_${MODE}
$PY rl.py --mode $MODE --out $OUT --max_steps 800 --eval_every 50
for ck in best_fve final; do
  $PY gen_verify.py --ckpt $OUT/$ck --out $OUT/verify_$ck.json --n 2000
  $PY recon.py --skip_train --out runs/ar_sft --av_ckpt $OUT/$ck --n 2000
  mv runs/ar_sft/recon_metrics.json $OUT/recon_$ck.json
done
echo JOB_DONE
