#!/usr/bin/env bash
# One command for the sentence-level (continuous) experiment on LIBRAS-EQT-UECE. Linux / macOS.
#
#   bash scripts/run_continuous.sh                      # smoke test, then all splits
#   bash scripts/run_continuous.sh --splits official    # extra arguments go to `python -m continuous.train`
#
# Needs data/uece/Landmarks.zip (or its extracted folder). The 61 KB annotation files are fetched automatically.
# Everything printed also goes to results/_continuous.log; the results are in results/continuous_uece.json.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results
LOG=results/_continuous.log
{
  echo "== $(date -Is)  commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')"
  nvidia-smi --query-gpu=name,memory.total,driver_version,temperature.gpu --format=csv 2>/dev/null || echo "nvidia-smi not found"
  python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"
  echo "== 1/2 smoke test on synthetic data (about a minute)"
  python -m continuous.synthetic --device auto --epochs 30
  echo "== 2/2 training on LIBRAS-EQT-UECE"
  python -m continuous.train "$@"
  echo "== done $(date -Is)"
} 2>&1 | tee -a "$LOG"
