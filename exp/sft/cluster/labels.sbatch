#!/bin/bash
# CPU work on a GPU node (the account's QoS requires a GPU per job, but this needs no GPU).
# Subject's own greedy move for the rows the question-token experiment uses.
#SBATCH --partition=gpu_8h
#SBATCH --gres=gpu:rtx3090:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=0
#SBATCH --time=03:00:00
#SBATCH --job-name=labels
#SBATCH --output=$CRANIOTOMY_ROOT/craniotomy/logs/%x_%j.log

set -ex
rm -f $CRANIOTOMY_ROOT/craniotomy/exp/results/run2000/labels_move_part*.npz $CRANIOTOMY_ROOT/craniotomy/exp/results/run2000/labels_move.npz
export PYTHONPATH=$CRANIOTOMY_ROOT/craniotomy/pylib   # python-chess
PY=$CRANIOTOMY_ROOT/envs/verl3090/bin/python
cd $CRANIOTOMY_ROOT/craniotomy/exp
$PY harvest_labels.py --part subject --workers 4 --threads 2 --rows results/run2000/labels_rows_requested.npy
echo JOB_DONE
