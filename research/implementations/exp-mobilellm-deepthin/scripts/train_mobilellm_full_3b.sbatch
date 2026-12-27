#!/bin/bash
#SBATCH --job-name=mobilellm-full
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=18:00:00
#SBATCH --output=runs/mobilellm_full_3b/slurm-%j.out

set -euo pipefail

cd /leonardo_work/IscrC_TBSP/egnald/miniple-mobilellm-deepthin

export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONUNBUFFERED=1

OUT_DIR="runs/mobilellm_full_3b"

DATA_DIR=""
for d in data/ultrafineweb_3b ../*/data/ultrafineweb_3b; do
    if [[ -f "$d/metadata.json" ]]; then
        DATA_DIR="$(realpath "$d")"
        break
    fi
done

if [[ -z "$DATA_DIR" ]]; then
    echo "ERROR: Prepared dataset not found"
    exit 1
fi

exec 9>"$OUT_DIR/job.lock"
flock -n 9 || exit 1

if [[ -f "$OUT_DIR/metrics.jsonl" ]]; then
    echo "ERROR: Existing training metrics found"
    exit 1
fi

git rev-parse HEAD > "$OUT_DIR/git_commit.txt"
git diff --binary > "$OUT_DIR/uncommitted_changes.patch"
nvidia-smi > "$OUT_DIR/gpu_info.txt"
.venv/bin/python -m pip freeze > "$OUT_DIR/environment.txt"

.venv/bin/python -u train.py \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --ffn-type swiglu \
  --d-ff 1536 \
  --n-layers 30 \
  --d-model 576 \
  --n-heads 9 \
  --n-kv-heads 3 \
  --ple-dim 20 \
  --attention-pattern GGLLLGLLLGLLLGLLLGLLLGLLLGLLLG \
  --grad-checkpointing \
  --stage1-tokens 2100000000 \
  --decay-tokens 900000000 \
  --mix-start-tokens 1500000000 \
  --micro-batch 20 \
  --grad-accum 4 \
  --seq-len 2048 \
  --lr 6e-4 \
  --muon-lr 8e-4 \
  --warmup-tokens 10000000 \
  --weight-decay 0.1 \
  --grad-clip 1.0 \
  --attn flash \
  --loss-backend liger \
  --dtype bf16 \
  --sampled-softmax pr360 \
  --full-softmax-at-decay \
  --compile \
  --compile-mode max-autotune-no-cudagraphs \
  --eval-interval 250 \
  --eval-sequences 128 \
  --save-interval 1000 \
  --log-interval 10 \
  --seed 1337
