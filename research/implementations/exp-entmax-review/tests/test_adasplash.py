"""Correctness and compliance checks for the optional AdaSplash attention path.

The tests that need Triton/CUDA are skipped on CPU-only machines; the
reference-math, parameter-inventory, causality, and configuration tests run
everywhere. Set TRITON_INTERPRET=1 with a CPU Triton installation to exercise
the kernels without a GPU.
"""
from __future__ import annotations

import gc
import math
import os
from dataclasses import asdict
from pathlib import Path
import sys
import unittest

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from adasplash_attn import (  # noqa: E402
    TRITON_AVAILABLE,
    adasplash_attention,
    reference_entmax_attention,
)
from model import MiniPLE, MiniPLEConfig  # noqa: E402
from muon import MuonAdamW  # noqa: E402

BASELINE_PARAMS = 146_496_016
ADASPLASH_PARAMS = 146_495_872
ADASPLASH_GLOBAL_PARAMS = 146_495_968
PARAM_BAND = (131_846_415, 161_145_617)


def _tiny_config(**overrides):
    values = dict(
        vocab_size=64,
        max_seq_len=16,
        n_layers=2,
        d_model=32,
        d_ff=64,
        n_heads=2,
        n_kv_heads=1,
        head_dim=16,
        local_window=4,
        attention_pattern="GL",
        ple_dim=8,
        attn_backend="sdpa",
        loss_backend="chunked",
    )
    values.update(overrides)
    return MiniPLEConfig(**values)


class EntmaxReferenceTests(unittest.TestCase):
    def test_chunked_reference_matches_full_matrix(self):
        torch.manual_seed(0)
        for dtype in (torch.float32, torch.float64):
            q = torch.randn(2, 37, 4, 16, dtype=dtype)
            k = torch.randn(2, 37, 2, 16, dtype=dtype)
            v = torch.randn(2, 37, 2, 16, dtype=dtype)
            for window_left in (-1, 7):
                with self.subTest(dtype=dtype, window_left=window_left):
                    chunked = reference_entmax_attention(
                        q, k, v, alpha=1.5, n_iter=8,
                        window_left=window_left, query_chunk_size=13,
                    )
                    full = reference_entmax_attention(
                        q, k, v, alpha=1.5, n_iter=8,
                        window_left=window_left, query_chunk_size=0,
                    )
                    atol = 1e-12 if dtype == torch.float64 else 2e-6
                    self.assertLess((chunked - full).abs().max().item(), atol)

    def test_reference_gradients_are_correct(self):
        torch.manual_seed(0)
        q = torch.randn(1, 6, 2, 4, dtype=torch.float64, requires_grad=True)
        k = torch.randn(1, 6, 1, 4, dtype=torch.float64, requires_grad=True)
        v = torch.randn(1, 6, 1, 4, dtype=torch.float64, requires_grad=True)

        def attention(qq, kk, vv):
            return reference_entmax_attention(
                qq, kk, vv, alpha=1.5, n_iter=8,
                window_left=4, query_chunk_size=0,
            )

        self.assertTrue(torch.autograd.gradcheck(
            attention, (q, k, v), eps=1e-6, atol=2e-5, rtol=2e-4,
        ))

    def test_future_keys_and_values_do_not_change_prefix(self):
        torch.manual_seed(0)
        q = torch.randn(1, 16, 4, 16, dtype=torch.float64)
        k = torch.randn(1, 16, 2, 16, dtype=torch.float64)
        v = torch.randn(1, 16, 2, 16, dtype=torch.float64)
        future = 10
        k2, v2 = k.clone(), v.clone()
        k2[:, future:] = torch.randn_like(k2[:, future:])
        v2[:, future:] = torch.randn_like(v2[:, future:])

        for window_left in (-1, 7):
            with self.subTest(window_left=window_left):
                out1 = reference_entmax_attention(
                    q, k, v, alpha=1.5, n_iter=8,
                    window_left=window_left, query_chunk_size=0,
                )
                out2 = reference_entmax_attention(
                    q, k2, v2, alpha=1.5, n_iter=8,
                    window_left=window_left, query_chunk_size=0,
                )
                self.assertEqual(
                    (out1[:, :future] - out2[:, :future]).abs().max().item(), 0.0
                )

    def test_cpu_wrapper_matches_reference(self):
        torch.manual_seed(0)
        q = torch.randn(2, 19, 4, 16)
        k = torch.randn(2, 19, 2, 16)
        v = torch.randn(2, 19, 2, 16)
        wrapped = adasplash_attention(q, k, v, alpha=1.5, n_iter=5, window_left=5)
        reference = reference_entmax_attention(
            q, k, v, alpha=1.5, n_iter=5, window_left=5, query_chunk_size=0,
        )
        self.assertEqual((wrapped - reference).abs().max().item(), 0.0)

    def test_invalid_parameters_are_rejected(self):
        q = torch.randn(1, 4, 1, 16)
        for alpha, n_iter in ((1.0, 3), (2.01, 3), (1.5, 0), (1.75, 3)):
            with self.subTest(alpha=alpha, n_iter=n_iter):
                with self.assertRaises(ValueError):
                    reference_entmax_attention(q, q, q, alpha=alpha, n_iter=n_iter)


class ModelIntegrationTests(unittest.TestCase):
    @staticmethod
    def _sink_count(model):
        return sum(
            block.attn.sink_logits.numel()
            for block in model.blocks
            if block.attn.sink_logits is not None
        )

    def test_full_model_parameter_inventory(self):
        cases = (
            (MiniPLEConfig(), BASELINE_PARAMS, 144),
            (MiniPLEConfig(attn_type="adasplash"), ADASPLASH_PARAMS, 0),
            (
                MiniPLEConfig(attn_type="adasplash", adasplash_global_only=True),
                ADASPLASH_GLOBAL_PARAMS,
                12 * 8,
            ),
        )
        for cfg, expected, expected_sinks in cases:
            with self.subTest(attn_type=cfg.attn_type,
                              global_only=cfg.adasplash_global_only):
                model = MiniPLE(cfg)
                try:
                    count = model.num_parameters()
                    self.assertEqual(count, expected)
                    self.assertGreaterEqual(count, PARAM_BAND[0])
                    self.assertLessEqual(count, PARAM_BAND[1])
                    self.assertEqual(self._sink_count(model), expected_sinks)
                finally:
                    del model
                    gc.collect()

    def test_optimizer_still_covers_every_parameter(self):
        model = MiniPLE(_tiny_config(attn_type="adasplash"))
        optimizer = MuonAdamW(
            model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95)
        )
        self.assertEqual(len(optimizer.param_groups), 2)
        grouped = {
            id(p) for group in optimizer.param_groups for p in group["params"]
        }
        expected = {id(p) for p in model.parameters() if p.requires_grad}
        self.assertEqual(grouped, expected)
        self.assertEqual(
            sum(p.numel() for group in optimizer.param_groups for p in group["params"]),
            model.num_parameters(),
        )

    def test_config_roundtrip_and_legacy_defaults(self):
        cfg = MiniPLEConfig(
            attn_type="adasplash",
            entmax_alpha=1.75,
            entmax_n_iter=5,
            adasplash_global_only=True,
        )
        restored = MiniPLEConfig.from_checkpoint(asdict(cfg))
        for key in ("attn_type", "entmax_alpha", "entmax_n_iter",
                    "adasplash_global_only"):
            self.assertEqual(getattr(restored, key), getattr(cfg, key))

        legacy = asdict(MiniPLEConfig())
        for key in ("attn_type", "entmax_alpha", "entmax_n_iter",
                    "adasplash_global_only"):
            legacy.pop(key)
        restored_legacy = MiniPLEConfig.from_checkpoint(legacy)
        self.assertEqual(restored_legacy.attn_type, "softmax_sink")
        self.assertEqual(restored_legacy.entmax_alpha, 1.5)
        self.assertEqual(restored_legacy.entmax_n_iter, 3)
        self.assertFalse(restored_legacy.adasplash_global_only)

    def test_invalid_config_is_rejected(self):
        for kwargs in (
            dict(attn_type="not-an-attention"),
            dict(attn_type="adasplash", entmax_alpha=1.0),
            dict(attn_type="adasplash", entmax_alpha=2.5),
            dict(attn_type="adasplash", entmax_n_iter=0),
            dict(attn_type="adasplash", entmax_alpha=1.75, entmax_n_iter=3),
        ):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    MiniPLEConfig(**kwargs).validate()

    def test_full_model_causality_with_nonzero_residuals(self):
        # The supplied model zero-initializes attn.out_proj and mlp.fc2, which
        # would hide an attention future-leak. Randomize those projections so
        # the test actually exercises the attention path.
        for global_only in (False, True):
            with self.subTest(global_only=global_only):
                cfg = _tiny_config(
                    attn_type="adasplash",
                    entmax_n_iter=5,
                    adasplash_global_only=global_only,
                )
                torch.manual_seed(0)
                model = MiniPLE(cfg).eval()
                with torch.no_grad():
                    for block in model.blocks:
                        block.attn.out_proj.weight.normal_(0.0, 0.02)
                        block.mlp.fc2.weight.normal_(0.0, 0.02)

                x1 = torch.randint(0, cfg.vocab_size, (1, 16))
                x2 = x1.clone()
                x2[:, 10:] = torch.randint(0, cfg.vocab_size, (1, 6))
                with torch.no_grad():
                    logits1 = model(x1, return_logits=True)["logits"]
                    logits2 = model(x2, return_logits=True)["logits"]
                self.assertEqual(
                    (logits1[:, :10] - logits2[:, :10]).abs().max().item(), 0.0
                )

    def test_state_dict_roundtrip_preserves_logits(self):
        torch.manual_seed(0)
        cfg = _tiny_config(attn_type="adasplash")
        source = MiniPLE(cfg).eval()
        restored = MiniPLE(cfg).eval()
        restored.load_state_dict(source.state_dict(), strict=True)
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        with torch.no_grad():
            a = source(x, return_logits=True)["logits"]
            b = restored(x, return_logits=True)["logits"]
        self.assertEqual((a - b).abs().max().item(), 0.0)

    def test_one_training_step_is_finite(self):
        torch.manual_seed(0)
        cfg = _tiny_config(attn_type="adasplash")
        model = MiniPLE(cfg)
        optimizer = MuonAdamW(
            model, lr=6e-4, muon_lr=8e-4, weight_decay=0.1, betas=(0.9, 0.95)
        )
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        y = torch.randint(0, cfg.vocab_size, (2, 16))
        loss = model(x, y)
        self.assertTrue(math.isfinite(loss.item()))
        loss.backward()
        self.assertIsNotNone(model.blocks[0].attn.qkv_proj.weight.grad)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        self.assertTrue(math.isfinite(float(grad_norm)))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        for parameter in model.parameters():
            self.assertTrue(torch.isfinite(parameter).all().item())

    def test_next_token_loss_still_matches_shifted_targets(self):
        torch.manual_seed(0)
        cfg = _tiny_config(attn_type="adasplash")
        model = MiniPLE(cfg)
        x = torch.randint(0, cfg.vocab_size, (2, 16))
        y = torch.randint(0, cfg.vocab_size, (2, 16))
        loss = model(x, y)
        logits = model(x, return_logits=True)["logits"]
        direct = F.cross_entropy(logits.reshape(-1, cfg.vocab_size).float(), y.reshape(-1))
        self.assertAlmostEqual(loss.item(), direct.item(), places=5)

    def test_cached_decoding_is_rejected_clearly(self):
        cfg = _tiny_config(attn_type="adasplash")
        model = MiniPLE(cfg).eval()
        x = torch.randn(1, 8, cfg.d_model)
        with self.assertRaisesRegex(RuntimeError, "Cached decoding"):
            model.blocks[0].attn(x, None, kv_cache=(None, None), cache_lengths=None)


@unittest.skipUnless(
    torch.cuda.is_available() and TRITON_AVAILABLE,
    "requires CUDA and Triton",
)
class TritonKernelTests(unittest.TestCase):
    def _check_case(self, batch, seq_len, heads, kv_heads, head_dim, window_left):
        torch.manual_seed(1337)
        device = torch.device("cuda")
        q = torch.randn(batch, seq_len, heads, head_dim, device=device,
                        dtype=torch.bfloat16, requires_grad=True)
        k = torch.randn(batch, seq_len, kv_heads, head_dim, device=device,
                        dtype=torch.bfloat16, requires_grad=True)
        v = torch.randn(batch, seq_len, kv_heads, head_dim, device=device,
                        dtype=torch.bfloat16, requires_grad=True)

        out = adasplash_attention(
            q, k, v, alpha=1.5, n_iter=3, window_left=window_left
        )
        grad_out = torch.randn_like(out)
        dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)

        qr = q.detach().float().requires_grad_(True)
        kr = k.detach().float().requires_grad_(True)
        vr = v.detach().float().requires_grad_(True)
        out_ref = reference_entmax_attention(
            qr, kr, vr, alpha=1.5, n_iter=8,
            window_left=window_left, query_chunk_size=0,
        )
        dqr, dkr, dvr = torch.autograd.grad(
            out_ref, (qr, kr, vr), grad_out.float()
        )

        torch.testing.assert_close(
            out.float(), out_ref, atol=3e-2, rtol=5e-2,
            msg=f"forward mismatch (window={window_left})",
        )
        for name, got, expected in (
            ("dq", dq.float(), dqr),
            ("dk", dk.float(), dkr),
            ("dv", dv.float(), dvr),
        ):
            torch.testing.assert_close(
                got, expected, atol=4e-2, rtol=6e-2,
                msg=f"{name} mismatch (window={window_left})",
            )

    def test_triton_matches_reference_forward_and_backward(self):
        self._check_case(2, 70, 4, 2, 32, -1)
        self._check_case(2, 64, 4, 2, 32, 7)
        self._check_case(1, 64, 8, 2, 64, -1)


@unittest.skipUnless(TRITON_AVAILABLE, "requires Triton")
class TritonInterpreterTests(unittest.TestCase):
    def test_kernels_match_reference_on_cpu_interpreter(self):
        if torch.cuda.is_available():
            self.skipTest("CUDA test covers the kernels on this machine")
        if os.environ.get("TRITON_INTERPRET") != "1":
            self.skipTest("set TRITON_INTERPRET=1 to run Triton on CPU")

        from adasplash_attn import _AdaSplashAttention  # noqa: WPS433

        cases = (
            (17, 2, 1, 16, 5),
            (70, 2, 1, 16, -1),
            (70, 4, 1, 16, 7),
        )
        for seq_len, heads, kv_heads, head_dim, window_left in cases:
            with self.subTest(seq_len=seq_len, heads=heads, window_left=window_left):
                torch.manual_seed(0)
                q = torch.randn(1, seq_len, heads, head_dim,
                                dtype=torch.float32, requires_grad=True)
                k = torch.randn(1, seq_len, kv_heads, head_dim,
                                dtype=torch.float32, requires_grad=True)
                v = torch.randn(1, seq_len, kv_heads, head_dim,
                                dtype=torch.float32, requires_grad=True)
                out = _AdaSplashAttention.apply(q, k, v, 1.5, 3, window_left)
                grad_out = torch.randn_like(out)
                dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)

                qr = q.detach().clone().requires_grad_(True)
                kr = k.detach().clone().requires_grad_(True)
                vr = v.detach().clone().requires_grad_(True)
                out_ref = reference_entmax_attention(
                    qr, kr, vr, alpha=1.5, n_iter=8,
                    window_left=window_left, query_chunk_size=0,
                )
                dqr, dkr, dvr = torch.autograd.grad(out_ref, (qr, kr, vr), grad_out)

                torch.testing.assert_close(out, out_ref, atol=2e-4, rtol=2e-3)
                torch.testing.assert_close(dq, dqr, atol=3e-4, rtol=3e-3)
                torch.testing.assert_close(dk, dkr, atol=3e-4, rtol=3e-3)
                torch.testing.assert_close(dv, dvr, atol=3e-4, rtol=3e-3)

    def test_interpreter_alpha_sweep(self):
        if torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") != "1":
            self.skipTest("interpreter-only check")
        from adasplash_attn import _AdaSplashAttention  # noqa: WPS433

        for alpha, n_iter in ((1.25, 3), (1.5, 3), (1.75, 5), (2.0, 5)):
            with self.subTest(alpha=alpha, n_iter=n_iter):
                torch.manual_seed(0)
                q = torch.randn(1, 19, 2, 16, dtype=torch.float32, requires_grad=True)
                k = torch.randn(1, 19, 1, 16, dtype=torch.float32, requires_grad=True)
                v = torch.randn(1, 19, 1, 16, dtype=torch.float32, requires_grad=True)
                out = _AdaSplashAttention.apply(q, k, v, alpha, n_iter, 5)
                grad_out = torch.randn_like(out)
                dq, dk, dv = torch.autograd.grad(out, (q, k, v), grad_out)

                qr = q.detach().clone().requires_grad_(True)
                kr = k.detach().clone().requires_grad_(True)
                vr = v.detach().clone().requires_grad_(True)
                out_ref = reference_entmax_attention(
                    qr, kr, vr, alpha=alpha, n_iter=12,
                    window_left=5, query_chunk_size=0,
                )
                dqr, dkr, dvr = torch.autograd.grad(out_ref, (qr, kr, vr), grad_out)

                torch.testing.assert_close(out, out_ref, atol=1e-5, rtol=1e-4)
                torch.testing.assert_close(dq, dqr, atol=2e-5, rtol=2e-4)
                torch.testing.assert_close(dk, dkr, atol=2e-5, rtol=2e-4)
                torch.testing.assert_close(dv, dvr, atol=2e-5, rtol=2e-4)

    def test_interpreter_kernel_is_causal(self):
        if torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") != "1":
            self.skipTest("interpreter-only check")
        from adasplash_attn import _AdaSplashAttention  # noqa: WPS433

        torch.manual_seed(0)
        q = torch.randn(1, 70, 2, 16)
        k = torch.randn(1, 70, 1, 16)
        v = torch.randn(1, 70, 1, 16)
        k2, v2 = k.clone(), v.clone()
        k2[:, 40:] = torch.randn_like(k2[:, 40:])
        v2[:, 40:] = torch.randn_like(v2[:, 40:])
        with torch.no_grad():
            out1 = _AdaSplashAttention.apply(q, k, v, 1.5, 3, -1)
            out2 = _AdaSplashAttention.apply(q, k2, v2, 1.5, 3, -1)
        self.assertEqual((out1[:, :40] - out2[:, :40]).abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
