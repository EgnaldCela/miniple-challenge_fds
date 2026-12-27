"""Lightweight CPU checks for rank-8 per-iteration LoRA on a tiny MiniPLE."""
from dataclasses import replace
import torch
from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW

cfg = MiniPLEConfig(
    vocab_size=128, max_seq_len=16, n_layers=4, d_model=64, d_ff=128,
    n_heads=2, n_kv_heads=1, head_dim=16, ple_dim=8, local_window=4,
    attention_pattern='GLLG', loop_start=1, loop_end=3, loop_repeats=2,
    attn_backend='sdpa', loss_backend='chunked'
)
torch.manual_seed(1337)
control = MiniPLE(cfg)
torch.manual_seed(1337)
model = MiniPLE(replace(cfg, loop_lora_rank=8, loop_lora_alpha=8.0))

# Zero LoRA outputs should exactly preserve initial shared-model behavior.
for key, value in control.state_dict().items():
    torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)

added = sum(p.numel() for n, p in model.named_parameters() if n.startswith('loop_adapters.'))
assert added == 4 * 8 * ((64 + 64) + (32 + 64) + (64 + 128) + (128 + 64)), added
for group in model.loop_adapters:
    for adapter in group:
        for component in (adapter.qkv, adapter.out, adapter.fc1, adapter.fc2):
            assert torch.count_nonzero(component.b.weight) == 0

inputs = torch.randint(128, (2, 8))
control.eval()
model.eval()
with torch.no_grad():
    torch.testing.assert_close(control._decoder(inputs), model._decoder(inputs), atol=1e-6, rtol=1e-6)

opt = MuonAdamW(model, lr=7.5e-4, muon_lr=1e-3, weight_decay=0.2, betas=(0.9, 0.95))
assert all(not n.startswith('loop_adapters.') for n in opt.param_groups[0]['param_names'])
assert any(n.startswith('loop_adapters.') for n in opt.param_groups[1]['param_names'])

model.train()
model.cfg.gradient_checkpointing = True
model.zero_grad(set_to_none=True)
model._decoder(inputs)[..., 0].mean().backward()
assert model.loop_adapters[0][0].fc2.b.weight.grad is not None
assert model.loop_adapters[0][0].fc2.b.weight.grad.abs().sum() > 0
print('PASS: identical initial shared weights/output, 19,456 added toy params,')
print('      LoRA in AdamW, backward through gradient checkpointing works.')
