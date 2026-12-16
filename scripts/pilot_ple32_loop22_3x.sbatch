#!/bin/bash
#SBATCH --job-name=ple32-loop22-3x-pilot
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=ple32-loop22-3x-pilot-%j.log

set -euo pipefail

ROOT=/leonardo_work/IscrC_TBSP/egnald
cd "$ROOT/miniple-ple32-loop22-3x"

export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONUNBUFFERED=1

PYTHON="$ROOT/miniple-looped-review/.venv/bin/python"
DATA="$ROOT/miniple-looped-review/data/ultrafineweb_3b"
OUT="experiments/exp-ple32-loop22-3x/pilot_500steps"

if [[ -e "$OUT" ]]; then
    echo "Output already exists: $OUT"
    exit 1
fi

mkdir -p "$OUT"
exec 9>"$OUT/job.lock"
flock -n 9 || exit 1

git rev-parse HEAD > "$OUT/git_commit.txt"
git diff --binary > "$OUT/code_changes.patch"
nvidia-smi > "$OUT/gpu_info.txt"

"$PYTHON" -u train.py \
  --data-dir "$DATA" \
  --out-dir "$OUT" \
  --n-layers 22 \
  --d-ff 2944 \
  --ple-dim 32 \
  --attention-pattern GGLLLGLLLGLLLGLLLGLLLL \
  --loop-start 8 \
  --loop-end 14 \
  --loop-repeats 3 \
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
