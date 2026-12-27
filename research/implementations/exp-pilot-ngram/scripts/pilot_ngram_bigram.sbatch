#!/bin/bash
#SBATCH --job-name=ngram-bigram-pilot
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=ngram-bigram-pilot-%j.log

set -euo pipefail

ROOT=/leonardo_work/IscrC_TBSP/egnald
cd "$ROOT/miniple-ngram-pilot"

export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONUNBUFFERED=1

PYTHON="$ROOT/miniple-ngram-pilot/.venv/bin/python"
DATA="$ROOT/miniple-looped-review/data/ultrafineweb_3b"
OUT="experiments/exp-ngram-bigram/pilot_500steps"

test -x "$PYTHON"
test -d "$DATA"
test ! -e "$OUT"

mkdir -p "$OUT"

git rev-parse HEAD > "$OUT/git_commit.txt"
git diff --binary > "$OUT/code_changes.patch"
nvidia-smi > "$OUT/gpu_info.txt"

# Verify GPU availability
"$PYTHON" -c '
import torch
assert torch.cuda.is_available(), "CUDA unavailable"
print("GPU:", torch.cuda.get_device_name(0))
'

# Run Gianmaria's correctness tests
"$PYTHON" -m unittest discover \
  -s tests -p 'test_ngram.py' -v

# Run the actual GPU pilot
"$PYTHON" -u train.py \
  --data-dir "$DATA" \
  --out-dir "$OUT" \
  --ple-dim 64 \
  --ngram-order 2 \
  --ngram-vocab-size 131071 \
  --ngram-dim 64 \
  --ngram-hashes 2 \
  --ngram-inject ple \
  --stage1-tokens 2100000000 \
  --decay-tokens 900000000 \
  --mix-start-tokens 1500000000 \
  --micro-batch 20 \
  --grad-accum 4 \
  --seq-len 2048 \
  --lr 7.5e-4 \
  --muon-lr 1e-3 \
  --weight-decay 0.2 \
  --grad-clip 0.2 \
  --warmup-tokens 10000000 \
  --attn flash \
  --loss-backend liger \
  --dtype bf16 \
  --device cuda \
  --sampled-softmax pr360 \
  --full-softmax-at-decay \
  --compile \
  --compile-mode max-autotune-no-cudagraphs \
  --grad-checkpointing \
  --log-interval 10 \
  --eval-interval 250 \
  --eval-sequences 128 \
  --save-interval 0 \
  --pilot-steps 500 \
  --seed 1337 \
  2>&1 | tee "$OUT/train.log"

