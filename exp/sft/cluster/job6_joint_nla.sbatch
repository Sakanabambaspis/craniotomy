#!/bin/bash
# Job 6: Joint / alternating NLA training (Dr. GRPO + reconstructor co-adaptation)
#        from warm5k and clean50k, starting from ar_improved/best.
#SBATCH --partition=gpu_24h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=06:00:00
#SBATCH --job-name=c_j6_joint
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

# 1. Joint NLA from weak warm-start (warm5k)
R1=runs/warm5k_joint
$PY rl.py --mode grpo --no_std_norm --joint_recon --temperature 0.8 \
    --data $DATA --out $R1 --ckpt runs/warm5k/best --recon runs/ar_improved/best \
    --max_steps 800 --eval_every 100 --n_eval 512
$PY gen_verify.py --data $DATA --ckpt $R1/best_fve --out $R1/verify.json --save_claims $R1/claims.jsonl --n 2000

rm -rf runs/ar_gate_j6 && mkdir -p runs/ar_gate_j6
cp -r runs/ar_improved/best runs/ar_gate_j6/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j6 --av_ckpt $R1/best_fve --n 2000
mv runs/ar_gate_j6/recon_metrics.json $R1/recon_fixed.json

rm -rf runs/ar_gate_j6 && mkdir -p runs/ar_gate_j6
cp -r $R1/best_recon runs/ar_gate_j6/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j6 --av_ckpt $R1/best_fve --n 2000
mv runs/ar_gate_j6/recon_metrics.json $R1/recon_coadapt.json

# 2. Joint NLA from clean50k
R2=runs/clean50k_joint
$PY rl.py --mode grpo --no_std_norm --joint_recon --temperature 0.7 \
    --data $DATA --out $R2 --ckpt runs/clean50k/best --recon runs/ar_improved/best \
    --max_steps 800 --eval_every 100 --n_eval 512
$PY gen_verify.py --data $DATA --ckpt $R2/best_fve --out $R2/verify.json --save_claims $R2/claims.jsonl --n 2000

rm -rf runs/ar_gate_j6 && mkdir -p runs/ar_gate_j6
cp -r runs/ar_improved/best runs/ar_gate_j6/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j6 --av_ckpt $R2/best_fve --n 2000
mv runs/ar_gate_j6/recon_metrics.json $R2/recon_fixed.json

rm -rf runs/ar_gate_j6 && mkdir -p runs/ar_gate_j6
cp -r $R2/best_recon runs/ar_gate_j6/best
$PY recon.py --skip_train --data $DATA --out runs/ar_gate_j6 --av_ckpt $R2/best_fve --n 2000
mv runs/ar_gate_j6/recon_metrics.json $R2/recon_coadapt.json

echo JOB_DONE
