#!/bin/bash
# Environment setup for AV SFT / RL / evaluation. Run from exp/sft/.
# Usage: bash cluster_setup.sh          (sets up .venv + deps from ../../requirements.txt)
#        bash launch_train.sh           (starts training under nohup)
set -e
cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
$PY -m venv .venv 2>/dev/null || true
.venv/bin/pip -q install --upgrade pip
# Install CUDA PyTorch if needed (override TORCH_INDEX_URL for your cluster CUDA version)
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"
.venv/bin/pip -q install torch --index-url "$TORCH_INDEX_URL" \
  || .venv/bin/pip -q install torch
.venv/bin/pip -q install -r ../../requirements.txt
.venv/bin/python - <<'EOF'
import torch, transformers, peft, chess
print('env OK:', torch.__version__, 'cuda', torch.cuda.is_available(),
      '| transformers', transformers.__version__, '| peft', peft.__version__)
EOF
