#!/bin/bash
#SBATCH --job-name=no-ple-depth
#SBATCH --account=IscrC_TBSP
#SBATCH --partition=boost_usr_prod
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=24:00:00

set -euo pipefail

ROOT=/leonardo_work/IscrC_TBSP/egnald
SCRATCH=/leonardo_scratch/fast/IscrC_TBSP/egnald

cd "$SCRATCH/miniple-no-ple-depth"

PYTHON="$ROOT/miniple-looped-review/.venv/bin/python"
DATA="$ROOT/miniple-looped-review/data/ultrafineweb_3b"
OUT="$SCRATCH/no-ple-depth-results/full_3b"

export OMP_NUM_THREADS=4
export TORCHINDUCTOR_COMPILE_THREADS=4
export PYTHONUNBUFFERED=1
export TORCHINDUCTOR_CACHE_DIR="$SCRATCH/no-ple-depth-results/cache"
export TRITON_CACHE_DIR="$SCRATCH/no-ple-depth-results/triton"

nvidia-smi

echo "===== GPU SANITY TEST ====="

"$PYTHON" -u - <<'PY'
import torch
from model import MiniPLE, MiniPLEConfig

cfg = MiniPLEConfig(
    attn_backend="flash",
    loss_backend="liger",
    gradient_checkpointing=True,
)

model = MiniPLE(cfg).cuda().train()

assert model.num_parameters() == 144544336
assert len(model.blocks) == 26
assert cfg.ple_dim == 0

x = torch.randint(0, cfg.vocab_size, (20, 2048), device="cuda")
y = torch.randint(0, cfg.vocab_size, (20, 2048), device="cuda")

with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(x, y, return_logits=False)

assert torch.isfinite(loss).item()
loss.backward()

for name, p in model.named_parameters():
    assert p.grad is not None, name
    assert torch.isfinite(p.grad).all().item(), name

print("Parameters:", model.num_parameters())
print("Loss:", loss.item())
print("Peak GPU GiB:", torch.cuda.max_memory_allocated()/2**30)
print("GPU SANITY TEST PASSED")
PY

echo "===== FULL TRAINING ====="

"$PYTHON" -u train.py \
    --data-dir "$DATA" \
    --out-dir "$OUT" \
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
    --grad-checkpointing \
    --compile \
    --compile-mode max-autotune-no-cudagraphs \
    --log-interval 10 \
    --eval-interval 250 \
    --eval-sequences 128 \
    --save-interval 1000 \
    --seed 1337

echo "TRAINING COMPLETE"
