#!/bin/bash
# Cluster setup + launch for the AV SFT. Run from the uploaded sft bundle dir.
# Usage: bash cluster_setup.sh          (sets up venv + deps)
#        bash launch_train.sh           (starts training under nohup)
set -e
cd "$(dirname "$0")"

PY=python3
$PY -m venv .venv 2>/dev/null || true
.venv/bin/pip -q install --upgrade pip
# CUDA build of torch; adjust the index URL if the cluster CUDA differs (audit first!)
.venv/bin/pip -q install torch --index-url https://download.pytorch.org/whl/cu121 \
  || .venv/bin/pip -q install torch
.venv/bin/pip -q install transformers peft accelerate numpy
.venv/bin/python - <<'EOF'
import torch, transformers, peft
print('env OK:', torch.__version__, 'cuda', torch.cuda.is_available(),
      '| transformers', transformers.__version__, '| peft', peft.__version__)
assert torch.cuda.is_available(), 'NO GPU VISIBLE - check SLURM/gres allocation'
EOF
