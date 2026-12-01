"""GPU test: looped model full-prefix vs token-by-token cached logits.

Uses random initialized weights and synthetic tokens; not an evaluation result.
This catches invalid loop-cache slot mapping before running expensive training.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from model import MiniPLE, MiniPLEConfig


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA required: cached path uses FlashAttention")
    torch.manual_seed(1337)
    cfg = MiniPLEConfig(loop_start=6, loop_end=12, loop_repeats=2,
                        attn_backend="flash", loss_backend="liger")
    model = MiniPLE(cfg).to(device="cuda", dtype=torch.bfloat16).eval()
    ids = torch.randint(cfg.vocab_size, (1, 8), device="cuda", dtype=torch.long)
    shape = (1, cfg.max_seq_len, cfg.n_kv_heads, cfg.head_dim)
    caches = [(torch.empty(shape, device="cuda", dtype=torch.bfloat16),
               torch.empty(shape, device="cuda", dtype=torch.bfloat16))
              for _ in model.execution_plan]
    lengths = torch.zeros(1, device="cuda", dtype=torch.int32)
    assert len(caches) == 24
    errors = []
    with torch.inference_mode():
        # Full forward uses the same FP16/BF16 weights but no KV cache.
        full = model(ids, return_logits=True)["logits"].float()
        for position in range(ids.shape[1]):
            cached = model.forward_cached(ids[:, position:position + 1], caches, lengths).float()
            ref = full[:, position, :]
            errors.append((cached - ref).abs().max().item())
    maximum_error = max(errors)
    result = {
        "executions": len(model.execution_plan),
        "positions": int(ids.shape[1]),
        "max_abs_logit_differences_by_position": errors,
        "max_abs_difference": maximum_error,
        "note": "compare exact prefix behavior; BF16 kernels can differ numerically",
    }
    print(json.dumps(result, indent=2))
    # Most BF16 kernels are quite close; if this trips, investigate before training.
    if maximum_error > 0.25:
        raise RuntimeError("Cached vs full logits disagree by more than 0.25; investigate")


if __name__ == "__main__":
    main()
