"""Single-update whole-model GPU smoke test. NOT a 3B-token experiment.

Run only within a Slurm GPU allocation, after full CPU correctness tests pass:
  .venv/bin/python -u scripts/pilot_looped.py

Uses synthetic tokens to avoid changing/copying the professor's dataset.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--compile", action="store_true", help="exercise real training compiler path")
    parser.add_argument("--grad-checkpointing", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.seq_len <= 2048 or args.micro_batch < 1 or args.grad_accum < 1:
        parser.error("Require 1 <= seq-len <= 2048 and positive batches/accumulation")
    if not torch.cuda.is_available():
        raise SystemExit("GPU smoke test requires an allocated CUDA GPU")
    torch.manual_seed(1337)
    torch.cuda.manual_seed_all(1337)
    torch.set_float32_matmul_precision("high")
    cfg = MiniPLEConfig(loop_start=6, loop_end=12, loop_repeats=2,
                        attn_backend="flash", loss_backend="liger",
                        gradient_checkpointing=args.grad_checkpointing)
    model = MiniPLE(cfg).cuda().train()
    count = model.num_parameters()
    assert count == 146_496_016, count
    assert len(model.execution_plan) == 24
    optimizer = MuonAdamW(model, lr=7.5e-4, muon_lr=1e-3,
                          weight_decay=0.2, betas=(0.9, 0.95),
                          momentum=0.95, ns_steps=5, compile_ns=args.compile)
    forward_model = model
    if args.compile:
        from train import compile_training_model
        forward_model = compile_training_model(model, "max-autotune-no-cudagraphs")
    inputs = torch.randint(cfg.vocab_size, (args.micro_batch, args.seq_len), device="cuda")
    targets = torch.randint(cfg.vocab_size, (args.micro_batch, args.seq_len), device="cuda")
    torch.cuda.synchronize()
    start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    print(f"Starting smoke update: B={args.micro_batch} T={args.seq_len} "
          f"accum={args.grad_accum} compile={args.compile}", flush=True)
    for _ in range(args.grad_accum):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = forward_model(inputs, targets) / args.grad_accum
        if not torch.isfinite(loss).item():
            raise RuntimeError("Nonfinite pilot loss")
        loss.backward()
    preclip_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.2,
                                                  error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    print(json.dumps({
        "status": "single_optimizer_step_passed",
        "note": "synthetic-token smoke test; not an evaluation result",
        "parameters": count,
        "unique_blocks": len(model.blocks),
        "executed_blocks": len(model.execution_plan),
        "pilot_batch": args.micro_batch,
        "pilot_sequence_length": args.seq_len,
        "pilot_grad_accum": args.grad_accum,
        "compiled": args.compile,
        "grad_checkpointing": args.grad_checkpointing,
        "pilot_loss": float(loss.detach()),
        "preclip_global_gradient_norm": float(preclip_norm),
        "seconds": time.perf_counter() - start,
        "peak_cuda_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_cuda_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }, indent=2))


if __name__ == "__main__":
    main()
