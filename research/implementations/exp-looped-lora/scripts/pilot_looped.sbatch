#!/bin/bash
#SBATCH --job-name=miniple-loop-pilot
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=looped-pilot-%j.log

set -euo pipefail
cd /leonardo_work/IscrC_TBSP/egnald/miniple-looped-review
export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONUNBUFFERED=1
nvidia-smi
# First run a modest smoke test. To test exact training microbatch and compilation,
# change only the next command to use --micro-batch 20 --seq-len 2048
# --grad-accum 4 --compile, after reviewing memory and GPU allocation.
.venv/bin/python -u scripts/pilot_looped.py
.venv/bin/python -u scripts/test_looped_cache.py
