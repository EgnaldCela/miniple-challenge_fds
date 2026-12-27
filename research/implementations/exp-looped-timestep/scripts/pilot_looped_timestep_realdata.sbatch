#!/bin/bash
#SBATCH --job-name=miniple-timestep-realdata
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=timestep-realdata-%j.log

set -euo pipefail
cd /leonardo_work/IscrC_TBSP/egnald/miniple-timestep-review

export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONUNBUFFERED=1

out_dir="/leonardo_scratch/fast/IscrC_TBSP/egnald/miniple-timestep/pilot_realdata_10steps"

if [[ -e "$out_dir" ]]; then
    echo "Output already exists; refusing overwrite"
    exit 1
fi

mkdir -p "$out_dir"
git rev-parse HEAD > "$out_dir/git_commit.txt"
git diff -- model.py muon.py train.py > "$out_dir/source_patch.diff"
git status --short > "$out_dir/git_status.txt"
cp scripts/pilot_looped_timestep_realdata.sbatch "$out_dir/"
nvidia-smi > "$out_dir/gpu_info.txt"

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
  --loop-timestep-scaling \
  --attn flash \
  --loss-backend liger \
  --dtype bf16 \
  --device cuda \
  --sampled-softmax pr360 \
  --full-softmax-at-decay \
  --compile \
  --compile-mode max-autotune-no-cudagraphs \
  --grad-checkpointing \
  --log-interval 1 \
  --eval-interval 10 \
  --eval-sequences 128 \
  --save-interval 0 \
  --pilot-steps 10 \
  --seed 1337 \
  2>&1 | tee "$out_dir/train.log"
