"""CPU correctness tests for the MiniPLE middle-stack looping experiment.

Copy this file into your repository's tests/ directory AFTER applying the patch.
Run: .venv/bin/python -m unittest tests/test_looped_architecture.py -v
"""
from __future__ import annotations

from dataclasses import asdict
import math
import unittest

import torch

from model import MiniPLE, MiniPLEConfig


def tiny_cfg(repeats: int = 2) -> MiniPLEConfig:
    return MiniPLEConfig(
        vocab_size=128, max_seq_len=12, n_layers=6,
        d_model=32, d_ff=64, n_heads=2, n_kv_heads=1, head_dim=8,
        local_window=4, attention_pattern="GLLGLG", ple_dim=8,
        attn_backend="sdpa", loss_backend="chunked", ce_chunk_size=32,
        loop_start=2, loop_end=4, loop_repeats=repeats,
    )


class LoopedArchitectureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_execution_order_is_middle_stack_not_layerwise(self):
        model = MiniPLE(tiny_cfg(2))
        self.assertEqual(model.execution_plan, (0, 1, 2, 3, 2, 3, 4, 5))
        self.assertEqual(MiniPLE(tiny_cfg(1)).execution_plan, tuple(range(6)))

    def test_parameter_count_and_state_dict_are_unchanged(self):
        direct = MiniPLE(tiny_cfg(1))
        looped = MiniPLE(tiny_cfg(2))
        self.assertEqual(direct.num_parameters(), looped.num_parameters())
        self.assertEqual(list(direct.state_dict()), list(looped.state_dict()))
        looped.load_state_dict(direct.state_dict(), strict=True)
        self.assertEqual(len(looped.blocks), 6)
        self.assertEqual(len(looped.execution_plan), 8)

    def test_decoder_equals_explicit_unroll(self):
        torch.manual_seed(12)
        model = MiniPLE(tiny_cfg(2)).eval()
        input_ids = torch.randint(0, model.cfg.vocab_size, (2, 7))
        with torch.no_grad():
            embedded = model._cast_embedding_activation(model.token_embedding(input_ids))
            x = embedded * math.sqrt(model.cfg.d_model)
            ples = model._build_ple(input_ids, embedded).unbind(dim=2)
            mask = model.local_mask[:7, :7]
            for block_id in (0, 1, 2, 3, 2, 3, 4, 5):
                x = model.blocks[block_id](x, ples[block_id], mask)
            expected = model.final_norm(x).to(x.dtype)
            actual = model._decoder(input_ids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-6)

    def test_repeated_blocks_share_parameters_and_receive_gradients(self):
        torch.manual_seed(13)
        model = MiniPLE(tiny_cfg(2)).train()
        input_ids = torch.randint(0, model.cfg.vocab_size, (2, 6))
        target_ids = torch.randint(0, model.cfg.vocab_size, (2, 6))
        seen = []
        handle = model.blocks[2].register_forward_hook(lambda *_: seen.append(1))
        try:
            loss = model(input_ids, target_ids)
        finally:
            handle.remove()
        self.assertEqual(len(seen), 2)
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        weight = model.blocks[2].ple.out_proj.weight
        self.assertIsNotNone(weight.grad)
        self.assertTrue(torch.isfinite(weight.grad).all().item())
        self.assertGreater(weight.grad.abs().sum().item(), 0.0)

    def test_future_tokens_do_not_change_prefix_logits(self):
        torch.manual_seed(14)
        model = MiniPLE(tiny_cfg(2)).eval()
        tokens = torch.randint(0, model.cfg.vocab_size, (1, 7))
        altered = tokens.clone()
        altered[:, 5:] = (altered[:, 5:] + 1) % model.cfg.vocab_size
        with torch.no_grad():
            logits = model(tokens, return_logits=True)["logits"]
            logits_changed = model(altered, return_logits=True)["logits"]
        torch.testing.assert_close(logits[:, :5], logits_changed[:, :5], rtol=0, atol=1e-5)

    def test_cache_slots_require_distinct_executions(self):
        model = MiniPLE(tiny_cfg(2)).eval()
        tokens = torch.randint(0, model.cfg.vocab_size, (1, 3))
        with self.assertRaisesRegex(ValueError, "KV cache count"):
            model._decoder(tokens, kv_cache=[None] * 6,
                           cache_lengths=torch.zeros(1, dtype=torch.int32))

    def test_config_round_trip_and_old_checkpoint_fallback(self):
        config = tiny_cfg(2)
        loaded = MiniPLEConfig.from_checkpoint(asdict(config))
        self.assertEqual((loaded.loop_start, loaded.loop_end, loaded.loop_repeats), (2, 4, 2))
        old = asdict(MiniPLEConfig())
        for field in ("loop_start", "loop_end", "loop_repeats"):
            old.pop(field)
        restored = MiniPLEConfig.from_checkpoint(old)
        self.assertEqual(restored.loop_repeats, 1)

    def test_invalid_loop_interval_rejected(self):
        for start, end, repeats in ((0, 7, 2), (4, 4, 2), (-1, 3, 2), (1, 4, 0)):
            with self.subTest(start=start, end=end, repeats=repeats):
                with self.assertRaises(ValueError):
                    tiny = tiny_cfg(repeats)
                    tiny.loop_start, tiny.loop_end = start, end
                    tiny.validate()


if __name__ == "__main__":
    unittest.main()
