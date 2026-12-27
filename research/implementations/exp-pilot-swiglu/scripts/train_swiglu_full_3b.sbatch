#!/bin/bash
#SBATCH --job-name=miniple-swiglu-3b
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=swiglu-full-%j.log

set -euo pipefail

cd /leonardo_work/IscrC_TBSP/egnald/miniple-swiglu-pilot

export OMP_NUM_THREADS=8
export TORCHINDUCTOR_COMPILE_THREADS=8
export PYTHONUNBUFFERED=1

out_dir="/leonardo_scratch/fast/IscrC_TBSP/egnald/miniple-swiglu/full_3b_seed1337"

# Never overwrite an earlier experiment.
if [[ -e "$out_dir" ]]; then
    echo "ERROR: Output directory already exists: $out_dir"
    exit 1
fi

mkdir -p "$out_dir"

# Save reproducibility information.
git rev-parse HEAD > "$out_dir/commit.txt"
git status --short > "$out_dir/git_status.txt"
git diff --binary > "$out_dir/worktree.patch"
cp scripts/train_swiglu_full_3b.sbatch "$out_dir/"

echo "Starting full 3B-token SwiGLU training."

.venv/bin/python -u train.py \
  --data-dir data/ultrafineweb_3b \
  --out-dir "$out_dir" \
  --stage1-tokens 2100000000 \
  --decay-tokens 900000000 \
  --mix-start-tokens 1500000000 \
  --micro-batch 20 \
  --grad-accum 4 \
  --seq-len 2048 \
  --ffn-type swiglu \
  --d-ff 2048 \
  --lr 7.5e-4 \
  --muon-lr 1e-3 \
  --muon-momentum 0.95 \
  --muon-ns-steps 5 \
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
  --log-interval 100 \
  --eval-interval 250 \
  --eval-sequences 128 \
  --save-interval 1000 \
  --seed 1337

echo "FULL SWIGLU TRAINING COMPLETE"
