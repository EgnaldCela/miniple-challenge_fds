#!/bin/bash
#SBATCH --job-name=miniple-loop-ckpt
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=looped-ckpt-%j.log

set -euo pipefail

cd /leonardo_work/IscrC_TBSP/egnald/miniple-looped-review

export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONUNBUFFERED=1

nvidia-smi

.venv/bin/python -u scripts/pilot_looped_ckpt.py \
  --micro-batch 20 \
  --seq-len 2048 \
  --grad-accum 4 \
  --compile \
  --grad-checkpointing

echo "CHECKPOINTING PILOT COMPLETED"
