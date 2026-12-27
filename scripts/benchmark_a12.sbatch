#!/bin/bash
#SBATCH --job-name=bench-a12
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=bench-a12-%j.log

set -euo pipefail

ROOT=/leonardo_work/IscrC_TBSP/egnald
SCRATCH=/leonardo_scratch/fast/IscrC_TBSP/egnald

cd "$ROOT/miniple-ple32-loop23"

export HF_HOME="$SCRATCH/miniple-eval/hf-cache"
export HF_DATASETS_CACHE="$HF_HOME/datasets"
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

PYTHON="$SCRATCH/miniple-eval/venv/bin/python"
CHECKPOINT="experiments/exp-ple32-loop23/full_3b/final_l3_mix.pt"
DATA="$ROOT/miniple-looped-review/data/ultrafineweb_3b"
OUT="experiments/exp-ple32-loop23/full_3b/benchmark_full.json"

test -x "$PYTHON"
test -s "$CHECKPOINT"
test -d "$DATA"
test -f scripts/evaluate.py

mkdir -p "$(dirname "$OUT")"

if [[ -e "$OUT" ]]; then
    echo "Refusing to overwrite existing result: $OUT"
    exit 1
fi

"$PYTHON" -u scripts/evaluate.py \
    --checkpoint "$CHECKPOINT" \
    --data-dir "$DATA" \
    --out "$OUT" \
    --batch-size 8

echo "A12 BENCHMARKS COMPLETED"
