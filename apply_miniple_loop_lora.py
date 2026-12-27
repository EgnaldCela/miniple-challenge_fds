#!/usr/bin/env python3
"""Apply a scoped loop-specific LoRA patch to a clean MiniPLE looped worktree.

Does not alter existing checkpoint or experiment files. Assertions prevent silent drift.
"""
from pathlib import Path
import argparse
import difflib

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--apply", action="store_true", help="Write the validated patch (default: diff preview only)")
args = parser.parse_args()

FILES = [Path('model.py'), Path('muon.py'), Path('train.py')]
for path in FILES:
    if not path.is_file():
        raise SystemExit(f'Missing source file: {path}. Run this inside miniple-lora-review.')
changes = {p: p.read_text() for p in FILES}

def replace_once(path, old, new):
    s = changes[path]
    count = s.count(old)
    if count != 1:
        raise SystemExit(f'Refusing to change {path}: expected one anchor, found {count}: {old[:90]!r}')
    changes[path] = s.replace(old, new, 1)

m = Path('model.py')
replace_once(m,
    '    loop_repeats: int = 1\n',
    '    loop_repeats: int = 1\n'
    '    loop_lora_rank: int = 0  # 0 preserves the original looped model\n'
    '    loop_lora_alpha: float = 8.0\n')
replace_once(m,
    '        if self.loop_repeats < 1:\n',
    '        if self.loop_lora_rank < 0:\n'
    '            raise ValueError("loop_lora_rank must be nonnegative")\n'
    '        if self.loop_lora_rank > 0 and (self.loop_repeats <= 1 or self.loop_lora_alpha <= 0):\n'
    '            raise ValueError("LoRA needs loop_repeats > 1 and positive alpha")\n'
    '        if self.loop_repeats < 1:\n')

replace_once(m,
    '\n\nclass MiniPLEBlock(nn.Module):',
    '''

class LowRankDelta(nn.Module):
    """One trainable low-rank correction; initial effective delta is zero."""

    def __init__(self, d_in: int, d_out: int, rank: int, alpha: float):
        super().__init__()
        self.a = nn.Linear(d_in, rank, bias=False)
        self.b = nn.Linear(rank, d_out, bias=False)
        self.scale = alpha / rank

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.b(self.a(x)) * self.scale


class LoopBlockAdapters(nn.Module):
    """Four projection adapters for one visit to a repeated block."""

    def __init__(self, cfg: MiniPLEConfig):
        super().__init__()
        r, alpha = cfg.loop_lora_rank, cfg.loop_lora_alpha
        self.qkv = LowRankDelta(cfg.d_model, (cfg.n_heads + 2 * cfg.n_kv_heads) * cfg.head_dim, r, alpha)
        self.out = LowRankDelta(cfg.n_heads * cfg.head_dim, cfg.d_model, r, alpha)
        self.fc1 = LowRankDelta(cfg.d_model, cfg.d_ff, r, alpha)
        self.fc2 = LowRankDelta(cfg.d_ff, cfg.d_model, r, alpha)


class MiniPLEBlock(nn.Module):''')

replace_once(m,
    '    def forward(self, x: torch.Tensor, local_mask: Optional[torch.Tensor],\n                kv_cache=None, cache_lengths=None) -> torch.Tensor:',
    '    def forward(self, x: torch.Tensor, local_mask: Optional[torch.Tensor],\n'
    '                kv_cache=None, cache_lengths=None, loop_lora=None) -> torch.Tensor:')
replace_once(m,
    '        qkv = self.qkv_proj(h)\n',
    '        qkv = self.qkv_proj(h)\n'
    '        if loop_lora is not None:\n'
    '            qkv = qkv + loop_lora.qkv(h)\n')
replace_once(m,
    '            return self.out_proj(out.reshape(b, t, self.q_width))',
    '            out = out.reshape(b, t, self.q_width)\n'
    '            projected = self.out_proj(out)\n'
    '            return projected if loop_lora is None else projected + loop_lora.out(out)')
replace_once(m,
    '        return self.out_proj(out)\n\n\nclass ReLU2MLP',
    '        projected = self.out_proj(out)\n'
    '        return projected if loop_lora is None else projected + loop_lora.out(out)\n\n\nclass ReLU2MLP')
replace_once(m,
    '''    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc1(self.norm(x))
        h = F.relu(h).square()
        return self.fc2(h)
''',
    '''    def forward(self, x: torch.Tensor, loop_lora=None) -> torch.Tensor:
        normed = self.norm(x)
        h = self.fc1(normed)
        if loop_lora is not None:
            h = h + loop_lora.fc1(normed)
        h = F.relu(h).square()
        out = self.fc2(h)
        return out if loop_lora is None else out + loop_lora.fc2(h)
''')
replace_once(m,
    '''        kv_cache=None,
        cache_lengths=None,
    ) -> torch.Tensor:
        x = x + self.attn(x, local_mask, kv_cache, cache_lengths).to(x.dtype)
        x = x + self.mlp(x).to(x.dtype)
''',
    '''        kv_cache=None,
        cache_lengths=None,
        loop_lora=None,
    ) -> torch.Tensor:
        x = x + self.attn(x, local_mask, kv_cache, cache_lengths, loop_lora).to(x.dtype)
        x = x + self.mlp(x, loop_lora).to(x.dtype)
''')
replace_once(m,
    '''        # Each entry is an index into self.blocks, not a new block/parameter.
''',
    '''        # Each repetition gets independent low-rank corrections, not duplicate blocks.
        # Do not shift the seeded initialization of existing shared weights.
        with torch.random.fork_rng(devices=[]):
            self.loop_adapters = nn.ModuleList([
                nn.ModuleList([
                    LoopBlockAdapters(cfg)
                    for _ in range(cfg.loop_end - cfg.loop_start)
                ])
                for _ in range(cfg.loop_repeats)
            ]) if cfg.loop_lora_rank > 0 else nn.ModuleList()
        # Each entry is an index into self.blocks, not a new block/parameter.
''')
replace_once(m,
    '''        self.apply(self._init_weights)
        self._zero_init_residual_projections()
''',
    '''        self.apply(self._init_weights)
        self._zero_init_residual_projections()
        # self.apply() reinitializes all Linear weights; zero LoRA B *afterwards*.
        for module in self.loop_adapters.modules():
            if isinstance(module, LowRankDelta):
                nn.init.zeros_(module.b.weight)
''')
replace_once(m,
    '''            layer_ple = layer_ples[block_index]
            if self.cfg.gradient_checkpointing and self.training:
                x = checkpoint(block, x, layer_ple, mask, use_reentrant=False)
            else:
                x = block(x, layer_ple, mask,
                          kv_cache[execution_index] if kv_cache is not None else None,
                          cache_lengths)
''',
    '''            layer_ple = layer_ples[block_index]
            loop_lora = None
            if self.cfg.loop_lora_rank > 0:
                loop_size = self.cfg.loop_end - self.cfg.loop_start
                loop_offset = execution_index - self.cfg.loop_start
                if 0 <= loop_offset < loop_size * self.cfg.loop_repeats:
                    repetition, local_index = divmod(loop_offset, loop_size)
                    loop_lora = self.loop_adapters[repetition][local_index]
            if self.cfg.gradient_checkpointing and self.training:
                x = checkpoint(block, x, layer_ple, mask, use_reentrant=False,
                               loop_lora=loop_lora)
            else:
                x = block(x, layer_ple, mask,
                          kv_cache[execution_index] if kv_cache is not None else None,
                          cache_lengths, loop_lora)
''')

mu = Path('muon.py')
replace_once(mu,
    '            if id(p) in excluded or p.ndim < 2:\n',
    '            if id(p) in excluded or p.ndim < 2 or name.startswith("loop_adapters."):\n')

tr = Path('train.py')
replace_once(tr,
    '''    p.add_argument("--loop-repeats", type=int, default=1,
                   help="total traversals of the middle stack; 1 = no loop")
''',
    '''    p.add_argument("--loop-repeats", type=int, default=1,
                   help="total traversals of the middle stack; 1 = no loop")
    p.add_argument("--loop-lora-rank", type=int, default=0,
                   help="rank of loop-specific QKV/attention/MLP adapters; 0 = disabled")
    p.add_argument("--loop-lora-alpha", type=float, default=8.0,
                   help="LoRA scaling numerator")
''')
replace_once(tr,
    '''        if (cfg.loop_start, cfg.loop_end, cfg.loop_repeats) != (
                args.loop_start, args.loop_end, args.loop_repeats):
            raise ValueError("Resume looping configuration mismatch")
''',
    '''        if (cfg.loop_start, cfg.loop_end, cfg.loop_repeats) != (
                args.loop_start, args.loop_end, args.loop_repeats):
            raise ValueError("Resume looping configuration mismatch")
        if (cfg.loop_lora_rank, cfg.loop_lora_alpha) != (
                args.loop_lora_rank, args.loop_lora_alpha):
            raise ValueError("Resume LoRA configuration mismatch")
''')
replace_once(tr,
    '''                            loop_start=args.loop_start, loop_end=args.loop_end,
                            loop_repeats=args.loop_repeats)
''',
    '''                            loop_start=args.loop_start, loop_end=args.loop_end,
                            loop_repeats=args.loop_repeats,
                            loop_lora_rank=args.loop_lora_rank,
                            loop_lora_alpha=args.loop_lora_alpha)
''')

# Validate syntax before writing anything, so anchor problems leave all files alone.
for p, source in changes.items():
    compile(source, str(p), 'exec')

if not args.apply:
    for p, proposed in changes.items():
        current = p.read_text()
        print(''.join(difflib.unified_diff(
            current.splitlines(keepends=True), proposed.splitlines(keepends=True),
            fromfile=str(p), tofile=str(p) + ' (proposed)'
        )))
    print('DRY RUN ONLY: nothing has been changed. Rerun with --apply to write.')
else:
    for p, source in changes.items():
        p.write_text(source)
        print(f'Updated {p}')
    print('Patch applied; inspect git diff before running tests.')
