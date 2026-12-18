#!/usr/bin/env bash
# Second round of the sentence-level experiment on LIBRAS-EQT-UECE. Linux / macOS, one command:
#
#   bash scripts/run_continuous_round2.sh                          # everything below
#   bash scripts/run_continuous_round2.sh --max-cpu-temp 95        # extra arguments go to every training run
#   EXPERIMENTS="base concat" bash scripts/run_continuous_round2.sh  # only some of the training experiments
#
# 1. smoke test on synthetic data (about 2 minutes)
# 2. diagnostics of the first round's saved models (data/uece/runs/*.pt): every prediction, error types,
#    confusions, copies of training sentences, hand detection per signer. No training, a few minutes.
# 3. stage 2 on perfect pseudo-glosses (meaning matching). No GPU.
# 4. training experiments, each on three "unseen" folds (new sentences) and the official split:
#      base    the first round's model and settings (new folds, augmentation now on the GPU)
#      concat  + recordings joined into new sequences, + time masking
#      gloss   + concat/masking, targets are pseudo-glosses (continuous/gloss.py) instead of Portuguese words
#      conv    + concat/masking, local context (convolutions) instead of the bidirectional GRU
#    then diagnostics of each, and stage 2 on the gloss predictions.
#
# Results: results/continuous/ (send the whole folder) and the log results/_continuous_round2.log.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f .venv/bin/activate ]; then source .venv/bin/activate; fi
mkdir -p results/continuous
LOG=results/_continuous_round2.log
EXPERIMENTS=${EXPERIMENTS:-"base concat gloss conv"}
AUG="--concat-prob 0.5 --time-mask 0.5"
{
  echo "== $(date -Is)  commit $(git rev-parse --short HEAD 2>/dev/null || echo '?')  experiments: $EXPERIMENTS  extra: $*"
  nvidia-smi --query-gpu=name,memory.total,driver_version,temperature.gpu --format=csv 2>/dev/null || echo "nvidia-smi not found"
  python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available())"

  echo "== 1/4 smoke test on synthetic data"
  python -m continuous.synthetic --device auto --epochs 30

  echo "== 2/4 diagnostics of the first round"
  if ls data/uece/runs/*.pt >/dev/null 2>&1; then
    python -m continuous.diagnose --from-checkpoints data/uece/runs --tag round1 --hands
  else
    echo "no first-round checkpoints in data/uece/runs; skipped"
  fi

  echo "== 3/4 stage 2 on perfect pseudo-glosses"
  python -m continuous.stage2 --oracle --backend intent

  echo "== 4/4 training experiments: $EXPERIMENTS"
  for exp in $EXPERIMENTS; do
    case $exp in
      base)   opts="" ;;
      concat) opts="$AUG" ;;
      gloss)  opts="$AUG --target gloss" ;;
      conv)   opts="$AUG --context conv" ;;
      *) echo "unknown experiment $exp"; exit 1 ;;
    esac
    echo "== $(date -Is)  experiment $exp"
    python -m continuous.train --tag "$exp" --splits unseen3,official $opts "$@"
    python -m continuous.diagnose "results/continuous/$exp"
    if [ "$exp" = gloss ]; then
      for f in results/continuous/gloss/*.predictions.jsonl; do
        python -m continuous.stage2 "$f" --backend intent
      done
    fi
  done
  echo "== done $(date -Is)"
} 2>&1 | tee -a "$LOG"
