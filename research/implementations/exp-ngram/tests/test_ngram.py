import unittest
import torch

from model import MiniPLE, MiniPLEConfig
from muon import MuonAdamW


def small_cfg(**overrides) -> MiniPLEConfig:
    base = dict(
        vocab_size=256,
        max_seq_len=64,
        n_layers=2,
        d_model=64,
        d_ff=128,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        local_window=16,
        attention_pattern="GL",
        ple_dim=16,
        attn_backend="sdpa",
        loss_backend="chunked",
        ngram_order=3,
        ngram_vocab_size=1021,
        ngram_dim=16,
        ngram_num_hashes=2,
        ngram_inject="ple",
        ngram_max_infer_batch=8,
    )
    base.update(overrides)
    return MiniPLEConfig(**base)


class TestCausalNGram(unittest.TestCase):
    def test_causality(self):
        torch.manual_seed(0)
        model = MiniPLE(small_cfg()).eval()
        # Non-zero proj so n-gram branch actively contributes.
        torch.nn.init.normal_(model.ngram.proj.weight, std=0.05)

        x1 = torch.randint(0, 256, (2, 16))
        x2 = x1.clone()
        x2[:, 9] = (x2[:, 9] + 1) % 256

        with torch.no_grad():
            l1 = model(x1, return_logits=True)["logits"]
            l2 = model(x2, return_logits=True)["logits"]

        torch.testing.assert_close(l1[:, :9], l2[:, :9], atol=0.0, rtol=0.0)
        self.assertGreater((l1[:, 9:] - l2[:, 9:]).abs().max().item(), 1e-4)

    def test_history_chunk_equivalence(self):
        torch.manual_seed(1)
        model = MiniPLE(small_cfg()).eval()
        torch.nn.init.normal_(model.ngram.proj.weight, std=0.05)

        seq = torch.randint(0, 256, (2, 11))
        full_ref = model._prepend_ngram_history(seq, cache_lengths=None)
        ref_out = model.ngram(full_ref, torch.float32)

        # Simulate KVGenerator: prefill chunks of 4, 4, 2, then 1-token decode.
        lengths = torch.zeros(2, dtype=torch.int32)
        pieces = []
        for start, end in ((0, 4), (4, 8), (8, 10), (10, 11)):
            chunk = seq[:, start:end]
            full_c = model._prepend_ngram_history(chunk, cache_lengths=lengths)
            pieces.append(model.ngram(full_c, torch.float32))
            lengths.add_(end - start)
        cached_out = torch.cat(pieces, dim=1)
        torch.testing.assert_close(ref_out, cached_out, atol=1e-6, rtol=1e-6)

        # Simulate a second generate() call after lengths.zero_().
        lengths.zero_()
        seq2 = torch.randint(0, 256, (2, 5))
        ref2 = model.ngram(model._prepend_ngram_history(seq2, None), torch.float32)
        got2 = model.ngram(model._prepend_ngram_history(seq2, lengths), torch.float32)
        torch.testing.assert_close(ref2, got2, atol=1e-6, rtol=1e-6)

    def test_muon_gradients_and_checkpoint_compat(self):
        torch.manual_seed(2)
        model = MiniPLE(small_cfg())
        opt = MuonAdamW(model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95))
        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))

        loss = model(x, y)
        loss.backward()
        self.assertIsNotNone(model.ngram.proj.weight.grad)
        self.assertTrue(torch.isfinite(model.ngram.proj.weight.grad).all())
        opt.step()
        opt.zero_grad(set_to_none=True)

        # Second step ensures ngram.embedding receives non-zero grads once proj != 0.
        loss2 = model(x, y)
        loss2.backward()
        self.assertGreater(model.ngram.embedding.weight.grad.abs().sum().item(), 0.0)

        # Legacy v2 config dict without n-gram keys must still load cleanly.
        legacy = MiniPLEConfig.from_checkpoint({"architecture_version": 2})
        self.assertEqual(legacy.ngram_vocab_size, 0)

    def test_protocol_parameter_band(self):
        # Verify full-scale candidate stays strictly within ±10% band.
        cfg = MiniPLEConfig(ngram_order=2, ngram_vocab_size=131_071, ngram_dim=64, ngram_num_hashes=2)
        inv = MiniPLE(cfg).parameter_inventory()
        self.assertGreaterEqual(inv["total_parameters"], 131_846_415)
        self.assertLessEqual(inv["total_parameters"], 161_145_617)
        self.assertEqual(inv["total_parameters"], 154_958_352)


if __name__ == "__main__":
    unittest.main()