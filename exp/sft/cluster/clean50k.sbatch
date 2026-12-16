#!/bin/bash
# Clean pipeline after the EOS / schedule / adapter fixes:
#   50,205 rows, one full epoch, verification, round-trip gate, then RL from that
#   checkpoint (GRPO and the matched SFT-continue control). The gate stops the
#   chain when the clean captions do not round-trip better than the mean.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=08:00:00
#SBATCH --job-name=clean50k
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
cd "$ROOT/exp/sft"

DATA=sft_data
OUT=runs/clean50k
STEPS=$($PY -c "import math; print(math.ceil(50205/8))")   # one full epoch at batch 8

# 1. supervised warm-up, 1 epoch, correct EOS and schedule
$PY train.py --data $DATA --out $OUT --bs 8 --accum 1 --max_steps $STEPS --epochs 1 --eval_every 500

# 2. board verification on the same 2,000 test positions as every other arm
$PY gen_verify.py --data $DATA --ckpt $OUT/best --out $OUT/verify.json --n 2000

# 3. round-trip gate: the clean captions must beat the mean activation, with the
#    period-correct text and the fixed scoring
rm -rf runs/ar_gate && mkdir -p runs/ar_gate
cp -r runs/ar_sft/best runs/ar_gate/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate --av_ckpt $OUT/best --n 2000
mv runs/ar_gate/recon_metrics.json $OUT/recon_clean.json
$PY -c "import json,sys; f=json.load(open('$OUT/recon_clean.json'))['av_caption']['fve']; print('GATE FVE', f); sys.exit(0 if f > 0 else 1)"

# 4. RL from the clean checkpoint: GRPO and the matched control, then one
#    verification and one round-trip evaluation per arm
for MODE in grpo sft_continue; do
  R=runs/clean50k_$MODE
  $PY rl.py --mode $MODE --data $DATA --out $R --ckpt $OUT/best \
      --recon runs/ar_sft/best --max_steps 800 --eval_every 100 --n_eval 512
  $PY gen_verify.py --data $DATA --ckpt $R/best_fve --out $R/verify.json --n 2000
  $PY recon.py --skip_train --data $DATA --out runs/ar_gate --av_ckpt $R/best_fve --n 2000
  mv runs/ar_gate/recon_metrics.json $R/recon_best_fve.json
done

echo JOB_DONE
