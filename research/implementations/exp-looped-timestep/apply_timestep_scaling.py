#!/usr/bin/env python3
"""Guarded, reviewable timestep-scaling patch for MiniPLE looped-stack worktree.

Usage (Python >= 3.10):
  python apply_timestep_scaling.py          # dry-run, prints unified diffs
  python apply_timestep_scaling.py --apply  # verifies all anchors, then writes

Only model.py and train.py are changed; optimizer already routes 1D vectors to AdamW.
"""
from __future__ import annotations

import argparse
import difflib
from pathlib import Path


def replace_once(text: str, old: str, new: str, path: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f"Expected exactly one occurrence in {path}, got {count}: {old[:110]!r}")
    return text.replace(old, new, 1)


def change_model(original: str) -> str:
    name = 'model.py'
    s = original

    s = replace_once(s,
        '    loop_repeats: int = 1\n',
        '    loop_repeats: int = 1\n'
        '    # Enable learned per-pass scaling of the MLP residual in the repeated stack.\n'
        '    loop_timestep_scaling: bool = False\n', name)

    s = replace_once(s,
        '        if self.loop_repeats < 1:\n'
        '            raise ValueError("loop_repeats must be >= 1")\n',
        '        if self.loop_repeats < 1:\n'
        '            raise ValueError("loop_repeats must be >= 1")\n'
        '        if self.loop_timestep_scaling and self.loop_repeats < 2:\n'
        '            raise ValueError("timestep scaling requires loop_repeats >= 2")\n', name)

    # Keep default-off models parameter/state_dict compatible and preserve base RNG.
    s = replace_once(s,
        '        self.final_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)\n',
        '        # New parameters are allocated ONLY when enabled, and torch.ones\n'
        '        # consumes no random numbers. Shape: [pass, block-in-loop, width].\n'
        '        self.loop_mlp_scales = (\n'
        '            nn.Parameter(torch.ones(cfg.loop_repeats, cfg.loop_end - cfg.loop_start, cfg.d_model))\n'
        '            if cfg.loop_timestep_scaling else None\n'
        '        )\n'
        '        self.final_norm = nn.RMSNorm(cfg.d_model, eps=cfg.rms_eps)\n', name)

    s = replace_once(s,
        '        kv_cache=None,\n'
        '        cache_lengths=None,\n'
        '    ) -> torch.Tensor:\n'
        '        x = x + self.attn(x, local_mask, kv_cache, cache_lengths).to(x.dtype)\n'
        '        x = x + self.mlp(x).to(x.dtype)\n'
        '        x = x + self.ple(x, ple).to(x.dtype)\n',
        '        kv_cache=None,\n'
        '        cache_lengths=None,\n'
        '        mlp_scale: Optional[torch.Tensor] = None,\n'
        '    ) -> torch.Tensor:\n'
        '        x = x + self.attn(x, local_mask, kv_cache, cache_lengths).to(x.dtype)\n'
        '        mlp_update = self.mlp(x)\n'
        '        if mlp_scale is not None:\n'
        '            mlp_update = mlp_update * mlp_scale.to(dtype=mlp_update.dtype)\n'
        '        x = x + mlp_update.to(x.dtype)\n'
        '        x = x + self.ple(x, ple).to(x.dtype)\n', name)

    s = replace_once(s,
        '            # Reuse the same layer-specific PLE for both visits: no extra params.\n'
        '            layer_ple = layer_ples[block_index]\n'
        '            if self.cfg.gradient_checkpointing and self.training:\n'
        '                x = checkpoint(block, x, layer_ple, mask, use_reentrant=False)\n'
        '            else:\n'
        '                x = block(x, layer_ple, mask,\n'
        '                          kv_cache[execution_index] if kv_cache is not None else None,\n'
        '                          cache_lengths)\n',
        '            # Reuse the same layer-specific PLE for both visits: no extra params.\n'
        '            layer_ple = layer_ples[block_index]\n'
        '            mlp_scale = None\n'
        '            if self.loop_mlp_scales is not None:\n'
        '                span = self.cfg.loop_end - self.cfg.loop_start\n'
        '                offset = execution_index - self.cfg.loop_start\n'
        '                if 0 <= offset < span * self.cfg.loop_repeats:\n'
        '                    pass_idx, layer_idx = divmod(offset, span)\n'
        '                    mlp_scale = self.loop_mlp_scales[pass_idx, layer_idx]\n'
        '            if self.cfg.gradient_checkpointing and self.training:\n'
        '                # Pass scale as an explicit tensor argument to checkpoint.\n'
        '                # Avoid closures that capture a changing `block` variable.\n'
        '                x = checkpoint(block, x, layer_ple, mask, None, None, mlp_scale,\n'
        '                               use_reentrant=False)\n'
        '            else:\n'
        '                x = block(x, layer_ple, mask,\n'
        '                          kv_cache[execution_index] if kv_cache is not None else None,\n'
        '                          cache_lengths, mlp_scale=mlp_scale)\n', name)

    return s


def change_train(original: str) -> str:
    name = 'train.py'
    s = original
    s = replace_once(s,
        '    p.add_argument("--eval-interval", type=int, default=250)\n',
        '    p.add_argument("--loop-timestep-scaling", action="store_true",\n'
        '                   help="learn per-iteration MLP residual scales in repeated blocks")\n'
        '    p.add_argument("--eval-interval", type=int, default=250)\n', name)

    s = replace_once(s,
        '            raise ValueError("Resume looping configuration mismatch")\n',
        '            raise ValueError("Resume looping configuration mismatch")\n'
        '        if cfg.loop_timestep_scaling != args.loop_timestep_scaling:\n'
        '            raise ValueError("Resume timestep-scaling configuration mismatch")\n', name)

    s = replace_once(s,
        '                            loop_repeats=args.loop_repeats)\n',
        '                            loop_repeats=args.loop_repeats,\n'
        '                            loop_timestep_scaling=args.loop_timestep_scaling)\n', name)
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()

    transforms = {'model.py': change_model, 'train.py': change_train}
    revised = {}
    for filename, transform in transforms.items():
        p = Path(filename)
        if not p.is_file():
            raise FileNotFoundError(f"Missing {filename}; run from miniple-timestep-review")
        original = p.read_text()
        updated = transform(original)
        compile(updated, filename, 'exec')
        revised[p] = (original, updated)

    # Do all validation before writing anything.
    if args.apply:
        for p, (_, updated) in revised.items():
            p.write_text(updated)
            print('Updated:', p)
        print('Patch applied; inspect git diff and run CPU tests.')
    else:
        for p, (original, updated) in revised.items():
            diff = difflib.unified_diff(
                original.splitlines(keepends=True),
                updated.splitlines(keepends=True),
                fromfile=str(p), tofile=f'{p} (proposed)'
            )
            print(''.join(diff), end='')
        print('\nDRY RUN ONLY: nothing has been changed. Rerun with --apply to write.')


if __name__ == '__main__':
    main()
