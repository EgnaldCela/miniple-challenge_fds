#!/usr/bin/env python3
"""CPU correctness tests for MiniPLE middle-stack timestep scaling.

Run from the new timestep worktree with its linked Python virtualenv.
"""
from dataclasses import replace

import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW


def main():
    torch.set_num_threads(2)
    cfg = MiniPLEConfig(
        vocab_size=128,
        max_seq_len=16,
        n_layers=4,
        d_model=64,
        d_ff=128,
        n_heads=2,
        n_kv_heads=1,
        head_dim=16,
        ple_dim=8,
        local_window=4,
        attention_pattern='GLLG',
        loop_start=1,
        loop_end=3,
        loop_repeats=2,
        attn_backend='sdpa',
        loss_backend='chunked',
    )

    torch.manual_seed(1337)
    baseline = MiniPLE(cfg)
    initial_rng = torch.get_rng_state().clone()
    torch.manual_seed(1337)
    conditioned = MiniPLE(replace(cfg, loop_timestep_scaling=True))
    conditioned_rng = torch.get_rng_state().clone()

    assert torch.equal(initial_rng, conditioned_rng), 'Conditioned init changed base RNG'
    expected_added = 2 * 2 * cfg.d_model
    assert conditioned.num_parameters() - baseline.num_parameters() == expected_added
    assert conditioned.loop_mlp_scales.shape == (2, 2, 64)
    assert torch.equal(conditioned.loop_mlp_scales, torch.ones_like(conditioned.loop_mlp_scales))
    assert len(conditioned.execution_plan) == len(baseline.execution_plan) == 6
    assert all(
        torch.equal(v, conditioned.state_dict()[k])
        for k, v in baseline.state_dict().items()
    ), 'Shared weights changed with scaling enabled'

    tokens = torch.arange(16, dtype=torch.long).reshape(1, 16) % cfg.vocab_size
    baseline.eval()
    conditioned.eval()
    with torch.no_grad():
        original = baseline._decoder(tokens)
        changed = conditioned._decoder(tokens)
    torch.testing.assert_close(original, changed, rtol=0, atol=0)

    # Existing zero-initialized MLP output projection is an identity path at step 0.
    # Set matched nonzero MLP output weights to test the scale gradients.
    with torch.no_grad():
        for i, (a, b) in enumerate(zip(baseline.blocks, conditioned.blocks)):
            torch.manual_seed(2000 + i)
            a.mlp.fc2.weight.normal_(std=0.01)
            b.mlp.fc2.weight.copy_(a.mlp.fc2.weight)

    # Check that both visits get gradients through activation checkpointing.
    conditioned.cfg.gradient_checkpointing = True
    conditioned.train()
    conditioned.zero_grad(set_to_none=True)
    loss = conditioned._decoder(tokens).square().mean()
    loss.backward()
    grad = conditioned.loop_mlp_scales.grad
    assert grad is not None and torch.isfinite(grad).all()
    totals = [float(grad[i].abs().sum()) for i in range(2)]
    assert all(x > 0 for x in totals), f'Missing iteration gradient: {totals}'

    opt = MuonAdamW(
        conditioned, lr=7.5e-4, muon_lr=1e-3, weight_decay=0.2,
        betas=(0.9, 0.95), momentum=0.95, ns_steps=5, compile_ns=False,
    )
    scale_id = id(conditioned.loop_mlp_scales)
    adamw_ids = {id(p) for p in opt.param_groups[1]['params']}
    muon_ids = {id(p) for p in opt.param_groups[0]['params']}
    assert scale_id in adamw_ids and scale_id not in muon_ids

    print('PASS: unchanged shared weights, exact initial outputs and RNG,', flush=True)
    print(f'      {expected_added} extra tiny-model params, iteration gradients {totals},', flush=True)
    print('      timestep scale optimized by AdamW; checkpointed backward works.')


if __name__ == '__main__':
    main()
