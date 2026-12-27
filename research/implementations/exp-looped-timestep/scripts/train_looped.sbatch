#!/bin/bash
#SBATCH --job-name=miniple-looped
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=looped-train-%j.log

# PREPARED ONLY, DO NOT SUBMIT before reviewing test results, hardware policy,
# identical combined_10m control, and 3B-token GPU allocation.
set -euo pipefail
cd /leonardo_work/IscrC_TBSP/egnald/miniple-looped-review
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONUNBUFFERED=1

out_dir="experiments/exp-looped/middle_stack_2x_10m"
if [[ -e "$out_dir" ]]; then
  echo "Output directory already exists; refusing to overwrite: $out_dir" >&2
  exit 1
fi
mkdir -p "$out_dir"
exec 9>"$out_dir/job.lock"
flock -n 9 || exit 1

git rev-parse HEAD > "$out_dir/git_commit.txt"
git status --porcelain --untracked-files=no > "$out_dir/git_status.txt"
nvidia-smi > "$out_dir/gpu_info.txt"
.venv/bin/python -m pip freeze > "$out_dir/environment.txt"

.venv/bin/python -u train.py \
  --data-dir data/ultrafineweb_3b \
  --out-dir "$out_dir" \
  --stage1-tokens 2100000000 \
  --decay-tokens 900000000 \
  --mix-start-tokens 1500000000 \
  --micro-batch 20 \
  --grad-accum 4 \
  --seq-len 2048 \
  --lr 7.5e-4 \
  --muon-lr 1e-3 \
  --muon-momentum 0.95 \
  --muon-ns-steps 5 \
  --weight-decay 0.2 \
  --grad-clip 0.2 \
  --warmup-tokens 10000000 \
  --loop-start 6 \
  --loop-end 12 \
  --loop-repeats 2 \
  --attn flash \
  --loss-backend liger \
  --dtype bf16 \
  --device cuda \
  --sampled-softmax pr360 \
  --full-softmax-at-decay \
  --compile \
  --grad-checkpointing \
  --compile-mode max-autotune-no-cudagraphs \
  --log-interval 10 \
  --eval-interval 250 \
  --eval-sequences 128 \
  --save-interval 1000 \
  --seed 1337 \
  2>&1 | tee "$out_dir/train.log"
