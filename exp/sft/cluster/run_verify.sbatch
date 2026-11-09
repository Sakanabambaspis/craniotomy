#!/bin/bash
#SBATCH --partition=aist4010
#SBATCH --qos=aist4010
#SBATCH --account=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --job-name=av_verify
#SBATCH --output=/uac/y25/cluster_user/craniotomy/logs/verify_%j.log

set -ex
export WORK=/tmp/cluster_user_vfy_${SLURM_JOB_ID}
export HF_HOME=$WORK/hf
export PIP_CACHE_DIR=$WORK/pip
export PYTHONPATH=$WORK/pylib
export TOKENIZERS_PARALLELISM=false
mkdir -p $WORK
curl -sS https://bootstrap.pypa.io/get-pip.py -o $WORK/get-pip.py
python3 $WORK/get-pip.py --target $WORK/pylib --no-warn-script-location
python3 -m pip install -q --target $WORK/pylib --upgrade torch transformers peft accelerate numpy
cd /uac/y25/cluster_user/craniotomy/sft
python3 gen_verify.py --ckpt runs/av_sft/best --out runs/av_sft/verify_metrics.json --n 2000
echo VERIFY_DONE
