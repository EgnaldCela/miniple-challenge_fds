"""Alpha-entmax (AdaSplash) causal attention for MiniPLE.

This is a compact, self-contained adaptation of the dense (block-mask-free)
AdaSplash forward/backward algorithms from

    Nuno Goncalves, Marcos Treviso, Andre F. T. Martins.
    "AdaSplash: Adaptive Sparse Flash Attention." ICML 2025.
    arXiv:2502.12082v2, https://github.com/deep-spin/adasplash

The implementation adds the pieces MiniPLE needs and the reference kernels do
not provide out of the box:

* grouped-query attention (Hq query heads share Hkv key/value heads),
* a causal mask and an optional sliding-window mask, applied inside the
  threshold (tau) root-finding loop as well as in the output pass,
* a pure-PyTorch reference used on CPU and by the correctness tests.

The Triton path is used only for CUDA FP16/BF16 inputs. The reference path is
chunked over queries so that CPU evaluation does not materialize the whole
[B, H, T, T] score matrix at once.

Math notes
----------
For alpha > 1, alpha-entmax maps scores s to

    p = [(alpha - 1) * s - tau]_+ ** (1 / (alpha - 1)),

where tau is chosen so that sum(p) = 1. Writing z = (alpha - 1) * s and
u = p ** (2 - alpha), the Jacobian with respect to s is

    dp/ds = diag(u) - u u^T / ||u||_1.

The backward kernels compute dS = u * (dP - delta) with
delta_i = sum_j u_ij dP_ij / sum_j u_ij, then multiply by the attention
score scale when forming dQ and dK. No softmax normalizer or sink parameter
is involved.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

try:  # Triton ships with the Linux CUDA PyTorch wheel; CPU-only installs lack it.
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised on CPU-only development machines
    triton = None
    tl = None
    TRITON_AVAILABLE = False


def _check_entmax_args(alpha: float, n_iter: int) -> None:
    if not math.isfinite(alpha) or not (1.0 < alpha <= 2.0):
        raise ValueError(f"alpha must be finite and in (1.0, 2.0], got {alpha}")
    if n_iter < 1:
        raise ValueError(f"n_iter must be >= 1, got {n_iter}")
    # The hybrid Halley update is well behaved for alpha <= 1.5. Above that,
    # the second derivative grows quickly near zero and three iterations leave
    # a visible threshold error; five iterations recover float32 accuracy in
    # our tests. (AdaSplash-2 likewise recommends switching away from Halley
    # for alpha > 1.5.)
    if alpha > 1.5 and n_iter < 5:
        raise ValueError(
            f"alpha={alpha} requires n_iter >= 5 with the Halley solver; got {n_iter}"
        )


def reference_entmax_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: float = 1.5,
    n_iter: int = 5,
    window_left: int = -1,
    dropout_p: float = 0.0,
    query_chunk_size: int = 128,
) -> torch.Tensor:
    """Exact-enough alpha-entmax attention in PyTorch.

    Inputs use the FlashAttention layout q [B, T, Hq, D], k/v [B, T, Hkv, D].
    The function is differentiable and is used as the CPU fallback and as the
    reference oracle for the Triton kernels. ``query_chunk_size <= 0`` disables
    chunking (useful for small exact comparisons).
    """
    _check_entmax_args(alpha, n_iter)
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be [B, T, H, D] tensors")
    if q.shape[:2] != k.shape[:2] or q.shape[:2] != v.shape[:2]:
        raise ValueError("q, k, v must share batch and sequence dimensions")
    if q.shape[3] != k.shape[3] or q.shape[3] != v.shape[3]:
        raise ValueError("q, k, v must share head_dim")
    if q.shape[2] % k.shape[2] != 0:
        raise ValueError("query heads must be divisible by KV heads")

    b, t, hq, d = q.shape
    hkv = k.shape[2]
    kv_repeat = hq // hkv
    work_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32

    qf = q.to(work_dtype).transpose(1, 2)  # [B, Hq, T, D]
    kf = k.to(work_dtype).transpose(1, 2).repeat_interleave(kv_repeat, dim=1)
    vf = v.to(work_dtype).transpose(1, 2).repeat_interleave(kv_repeat, dim=1)

    scale = d ** -0.5
    r = 1.0 / (alpha - 1.0)
    chunk = t if query_chunk_size is None or query_chunk_size <= 0 else min(
        int(query_chunk_size), t
    )
    outputs = []

    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        q_chunk = qf[:, :, start:end]  # [B, Hq, Q, D]
        scores = torch.matmul(q_chunk, kf.transpose(-2, -1)) * scale

        positions_q = torch.arange(start, end, device=q.device)[:, None]
        positions_k = torch.arange(t, device=q.device)[None, :]
        valid = positions_k <= positions_q
        if window_left >= 0:
            valid = valid & ((positions_q - positions_k) <= window_left)

        # Mask before the threshold search: future/out-of-window keys must not
        # influence tau. Invalid entries are replaced by -inf for the maximum
        # and excluded explicitly from every f/f'/f'' accumulation.
        s_scaled = (alpha - 1.0) * scores
        s_scaled = s_scaled.masked_fill(~valid[None, None, :, :], float("-inf"))

        n_valid = valid.sum(dim=-1).to(work_dtype).clamp_min(1.0)[None, None, :]
        s_max = s_scaled.max(dim=-1).values  # [B, Hq, Q]
        tau_lo = s_max - 1.0
        tau_hi = s_max - torch.pow(n_valid, 1.0 - alpha)
        tau = 0.5 * (tau_lo + tau_hi)

        for _ in range(n_iter):
            diff = torch.where(
                valid[None, None, :, :],
                s_scaled - tau.unsqueeze(-1),
                torch.full((), -1.0, device=q.device, dtype=work_dtype),
            )
            pos = diff > 0.0
            d_pos = torch.clamp(diff, min=0.0)
            p = torch.where(pos, torch.pow(d_pos, r), torch.zeros_like(d_pos))
            f = p.sum(dim=-1) - 1.0

            tau_lo = torch.where(f < 0.0, tau_lo, tau)
            tau_hi = torch.where(f < 0.0, tau, tau_hi)

            # Clamp away from zero before the derivative powers: for
            # alpha > 1.5 the exponent r-2 is negative.
            safe_pos = torch.clamp(d_pos, min=1e-30)
            dp = torch.where(pos, torch.pow(safe_pos, r - 1.0), torch.zeros_like(d_pos))
            d2p = torch.where(pos, torch.pow(safe_pos, r - 2.0), torch.zeros_like(d_pos))
            df = -r * dp.sum(dim=-1)
            d2f = r * (r - 1.0) * d2p.sum(dim=-1)

            denom = 2.0 * df * df - f * d2f
            denom = torch.where(
                denom.abs() < 1e-12,
                torch.full((), 1e-12, device=q.device, dtype=work_dtype),
                denom,
            )
            tau_h = tau - (2.0 * f * df) / denom
            in_bounds = (tau_h >= tau_lo) & (tau_h <= tau_hi)
            tau = torch.where(in_bounds, tau_h, 0.5 * (tau_lo + tau_hi))

        final_diff = torch.where(
            valid[None, None, :, :],
            s_scaled - tau.unsqueeze(-1),
            torch.zeros((), device=q.device, dtype=work_dtype),
        )
        probs = torch.pow(torch.clamp(final_diff, min=0.0), r)
        if dropout_p > 0.0:
            probs = F.dropout(probs, p=dropout_p, training=True)
        outputs.append(torch.matmul(probs, vf))

    out = torch.cat(outputs, dim=2).transpose(1, 2).contiguous()
    return out.to(q.dtype)


if TRITON_AVAILABLE:

    @triton.jit
    def _adasplash_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, Out_ptr, Tau_ptr,
        stride_qb, stride_qt, stride_qh, stride_qd,
        stride_kb, stride_kt, stride_kh, stride_kd,
        stride_vb, stride_vt, stride_vh, stride_vd,
        stride_ob, stride_ot, stride_oh, stride_od,
        stride_tb, stride_th, stride_tt,
        T, scale, alpha, r_exp,
        WINDOW_LEFT: tl.constexpr,
        KV_REPEAT: tl.constexpr,
        N_ITER: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        off_b = tl.program_id(1)
        off_hq = tl.program_id(2)
        off_hkv = off_hq // KV_REPEAT

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T

        q_ptrs = (Q_ptr + off_b * stride_qb + offs_m[:, None] * stride_qt
                  + off_hq * stride_qh + offs_d[None, :] * stride_qd)
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        min_q = pid_m * BLOCK_M
        max_q = tl.minimum((pid_m + 1) * BLOCK_M, T)
        if WINDOW_LEFT >= 0:
            start_n = (tl.maximum(min_q - WINDOW_LEFT, 0) // BLOCK_N) * BLOCK_N
        else:
            start_n = 0
        end_n = tl.cdiv(max_q, BLOCK_N) * BLOCK_N

        alpha_m1 = alpha - 1.0

        # Pass 1: row-wise maximum of the scaled, valid scores.
        s_max = tl.full([BLOCK_M], -1e30, dtype=tl.float32)
        for start_j in range(start_n, end_n, BLOCK_N):
            offs_n = start_j + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            k_ptrs = (K_ptr + off_b * stride_kb + offs_n[None, :] * stride_kt
                      + off_hkv * stride_kh + offs_d[:, None] * stride_kd)
            k_t = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)

            qk = tl.dot(q, k_t).to(tl.float32) * (scale * alpha_m1)
            valid = (offs_n[None, :] <= offs_m[:, None]) & mask_n[None, :] & mask_m[:, None]
            if WINDOW_LEFT >= 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW_LEFT)
            qk = tl.where(valid, qk, -1e30)
            s_max = tl.maximum(s_max, tl.max(qk, axis=1))

        if WINDOW_LEFT >= 0:
            n_valid = tl.minimum(offs_m + 1, WINDOW_LEFT + 1)
        else:
            n_valid = offs_m + 1
        n_valid = tl.maximum(n_valid.to(tl.float32), 1.0)

        tau_lo = s_max - 1.0
        tau_hi = s_max - tl.exp((1.0 - alpha) * tl.log(n_valid))
        tau = 0.5 * (tau_lo + tau_hi)

        # Passes 2..(N_ITER+1): hybrid Halley-bisection refinement of tau.
        for _ in range(N_ITER):
            f_acc = tl.zeros([BLOCK_M], dtype=tl.float32)
            df_acc = tl.zeros([BLOCK_M], dtype=tl.float32)
            d2f_acc = tl.zeros([BLOCK_M], dtype=tl.float32)

            for start_j in range(start_n, end_n, BLOCK_N):
                offs_n = start_j + tl.arange(0, BLOCK_N)
                mask_n = offs_n < T
                k_ptrs = (K_ptr + off_b * stride_kb + offs_n[None, :] * stride_kt
                          + off_hkv * stride_kh + offs_d[:, None] * stride_kd)
                k_t = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)

                qk = tl.dot(q, k_t).to(tl.float32) * (scale * alpha_m1)
                valid = ((offs_n[None, :] <= offs_m[:, None])
                         & mask_n[None, :] & mask_m[:, None])
                if WINDOW_LEFT >= 0:
                    valid = valid & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW_LEFT)

                diff = qk - tau[:, None]
                pos = valid & (diff > 0.0)
                d_pos = tl.where(pos, diff, 0.0)
                safe = tl.maximum(d_pos, 1e-20)

                p = tl.where(pos, tl.exp(r_exp * tl.log(safe)), 0.0)
                dp = tl.where(pos, tl.exp((r_exp - 1.0) * tl.log(safe)), 0.0)
                d2p = tl.where(pos, tl.exp((r_exp - 2.0) * tl.log(safe)), 0.0)

                f_acc += tl.sum(p, axis=1)
                df_acc += tl.sum(dp, axis=1)
                d2f_acc += tl.sum(d2p, axis=1)

            f_val = f_acc - 1.0
            df_val = -r_exp * df_acc
            d2f_val = r_exp * (r_exp - 1.0) * d2f_acc

            tau_lo = tl.where(f_val < 0.0, tau_lo, tau)
            tau_hi = tl.where(f_val < 0.0, tau, tau_hi)

            denom = 2.0 * df_val * df_val - f_val * d2f_val
            denom = tl.where(tl.abs(denom) < 1e-12, 1e-12, denom)
            tau_h = tau - (2.0 * f_val * df_val) / denom
            in_bounds = (tau_h >= tau_lo) & (tau_h <= tau_hi)
            tau = tl.where(in_bounds, tau_h, 0.5 * (tau_lo + tau_hi))

        # Final pass: O = P V.
        acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)
        for start_j in range(start_n, end_n, BLOCK_N):
            offs_n = start_j + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            k_ptrs = (K_ptr + off_b * stride_kb + offs_n[None, :] * stride_kt
                      + off_hkv * stride_kh + offs_d[:, None] * stride_kd)
            v_ptrs = (V_ptr + off_b * stride_vb + offs_n[:, None] * stride_vt
                      + off_hkv * stride_vh + offs_d[None, :] * stride_vd)
            k_t = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

            qk = tl.dot(q, k_t).to(tl.float32) * (scale * alpha_m1)
            valid = ((offs_n[None, :] <= offs_m[:, None])
                     & mask_n[None, :] & mask_m[:, None])
            if WINDOW_LEFT >= 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW_LEFT)

            diff = qk - tau[:, None]
            pos = valid & (diff > 0.0)
            d_pos = tl.where(pos, diff, 0.0)
            safe = tl.maximum(d_pos, 1e-20)
            p = tl.where(pos, tl.exp(r_exp * tl.log(safe)), 0.0)
            acc += tl.dot(p.to(v.dtype), v)

        out_ptrs = (Out_ptr + off_b * stride_ob + offs_m[:, None] * stride_ot
                    + off_hq * stride_oh + offs_d[None, :] * stride_od)
        tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=mask_m[:, None])

        tau_ptrs = (Tau_ptr + off_b * stride_tb + off_hq * stride_th
                    + offs_m * stride_tt)
        tl.store(tau_ptrs, tau, mask=mask_m)

    @triton.jit
    def _adasplash_bwd_delta_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, Tau_ptr, Delta_ptr,
        stride_qb, stride_qt, stride_qh, stride_qd,
        stride_kb, stride_kt, stride_kh, stride_kd,
        stride_vb, stride_vt, stride_vh, stride_vd,
        stride_dob, stride_dot, stride_doh, stride_dod,
        stride_tb, stride_th, stride_tt,
        T, scale, alpha, r_exp,
        WINDOW_LEFT: tl.constexpr,
        KV_REPEAT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """delta_i = sum_j u_ij (dO_i . V_j) / sum_j u_ij."""
        pid_m = tl.program_id(0)
        off_b = tl.program_id(1)
        off_hq = tl.program_id(2)
        off_hkv = off_hq // KV_REPEAT

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T

        q_ptrs = (Q_ptr + off_b * stride_qb + offs_m[:, None] * stride_qt
                  + off_hq * stride_qh + offs_d[None, :] * stride_qd)
        do_ptrs = (dO_ptr + off_b * stride_dob + offs_m[:, None] * stride_dot
                   + off_hq * stride_doh + offs_d[None, :] * stride_dod)
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
        tau = tl.load(Tau_ptr + off_b * stride_tb + off_hq * stride_th
                      + offs_m * stride_tt, mask=mask_m, other=0.0)

        min_q = pid_m * BLOCK_M
        max_q = tl.minimum((pid_m + 1) * BLOCK_M, T)
        if WINDOW_LEFT >= 0:
            start_n = (tl.maximum(min_q - WINDOW_LEFT, 0) // BLOCK_N) * BLOCK_N
        else:
            start_n = 0
        end_n = tl.cdiv(max_q, BLOCK_N) * BLOCK_N

        alpha_m1 = alpha - 1.0
        num = tl.zeros([BLOCK_M], dtype=tl.float32)
        den = tl.zeros([BLOCK_M], dtype=tl.float32)

        for start_j in range(start_n, end_n, BLOCK_N):
            offs_n = start_j + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            k_ptrs = (K_ptr + off_b * stride_kb + offs_n[None, :] * stride_kt
                      + off_hkv * stride_kh + offs_d[:, None] * stride_kd)
            v_ptrs = (V_ptr + off_b * stride_vb + offs_n[None, :] * stride_vt
                      + off_hkv * stride_vh + offs_d[:, None] * stride_vd)
            k_t = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)
            v_t = tl.load(v_ptrs, mask=mask_n[None, :], other=0.0)

            qk = tl.dot(q, k_t).to(tl.float32) * (scale * alpha_m1)
            valid = ((offs_n[None, :] <= offs_m[:, None])
                     & mask_n[None, :] & mask_m[:, None])
            if WINDOW_LEFT >= 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW_LEFT)

            diff = qk - tau[:, None]
            pos = valid & (diff > 0.0)
            d_pos = tl.where(pos, diff, 0.0)
            safe = tl.maximum(d_pos, 1e-20)
            u = tl.where(pos, tl.exp((r_exp - 1.0) * tl.log(safe)), 0.0)

            dp = tl.dot(do, v_t).to(tl.float32)
            num += tl.sum(u * dp, axis=1)
            den += tl.sum(u, axis=1)

        delta = num / tl.maximum(den, 1e-12)
        tl.store(Delta_ptr + off_b * stride_tb + off_hq * stride_th
                 + offs_m * stride_tt, delta, mask=mask_m)

    @triton.jit
    def _adasplash_bwd_dq_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, Tau_ptr, Delta_ptr, dQ_ptr,
        stride_qb, stride_qt, stride_qh, stride_qd,
        stride_kb, stride_kt, stride_kh, stride_kd,
        stride_vb, stride_vt, stride_vh, stride_vd,
        stride_dob, stride_dot, stride_doh, stride_dod,
        stride_tb, stride_th, stride_tt,
        T, scale, alpha, r_exp,
        WINDOW_LEFT: tl.constexpr,
        KV_REPEAT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        off_b = tl.program_id(1)
        off_hq = tl.program_id(2)
        off_hkv = off_hq // KV_REPEAT

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < T

        q_ptrs = (Q_ptr + off_b * stride_qb + offs_m[:, None] * stride_qt
                  + off_hq * stride_qh + offs_d[None, :] * stride_qd)
        do_ptrs = (dO_ptr + off_b * stride_dob + offs_m[:, None] * stride_dot
                   + off_hq * stride_doh + offs_d[None, :] * stride_dod)
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
        tau = tl.load(Tau_ptr + off_b * stride_tb + off_hq * stride_th
                      + offs_m * stride_tt, mask=mask_m, other=0.0)
        delta = tl.load(Delta_ptr + off_b * stride_tb + off_hq * stride_th
                        + offs_m * stride_tt, mask=mask_m, other=0.0)

        min_q = pid_m * BLOCK_M
        max_q = tl.minimum((pid_m + 1) * BLOCK_M, T)
        if WINDOW_LEFT >= 0:
            start_n = (tl.maximum(min_q - WINDOW_LEFT, 0) // BLOCK_N) * BLOCK_N
        else:
            start_n = 0
        end_n = tl.cdiv(max_q, BLOCK_N) * BLOCK_N

        alpha_m1 = alpha - 1.0
        dq_acc = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for start_j in range(start_n, end_n, BLOCK_N):
            offs_n = start_j + tl.arange(0, BLOCK_N)
            mask_n = offs_n < T
            k_ptrs = (K_ptr + off_b * stride_kb + offs_n[:, None] * stride_kt
                      + off_hkv * stride_kh + offs_d[None, :] * stride_kd)
            v_ptrs = (V_ptr + off_b * stride_vb + offs_n[None, :] * stride_vt
                      + off_hkv * stride_vh + offs_d[:, None] * stride_vd)
            k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
            v_t = tl.load(v_ptrs, mask=mask_n[None, :], other=0.0)

            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * (scale * alpha_m1)
            valid = ((offs_n[None, :] <= offs_m[:, None])
                     & mask_n[None, :] & mask_m[:, None])
            if WINDOW_LEFT >= 0:
                valid = valid & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW_LEFT)

            diff = qk - tau[:, None]
            pos = valid & (diff > 0.0)
            d_pos = tl.where(pos, diff, 0.0)
            safe = tl.maximum(d_pos, 1e-20)
            u = tl.where(pos, tl.exp((r_exp - 1.0) * tl.log(safe)), 0.0)

            dp = tl.dot(do, v_t).to(tl.float32)
            ds = u * (dp - delta[:, None])
            dq_acc += tl.dot(ds.to(k.dtype), k)

        dq_acc *= scale
        dq_ptrs = (dQ_ptr + off_b * stride_qb + offs_m[:, None] * stride_qt
                   + off_hq * stride_qh + offs_d[None, :] * stride_qd)
        tl.store(dq_ptrs, dq_acc.to(dQ_ptr.dtype.element_ty), mask=mask_m[:, None])

    @triton.jit
    def _adasplash_bwd_dkv_kernel(
        Q_ptr, K_ptr, V_ptr, dO_ptr, Tau_ptr, Delta_ptr, dK_ptr, dV_ptr,
        stride_qb, stride_qt, stride_qh, stride_qd,
        stride_kb, stride_kt, stride_kh, stride_kd,
        stride_vb, stride_vt, stride_vh, stride_vd,
        stride_dob, stride_dot, stride_doh, stride_dod,
        stride_tb, stride_th, stride_tt,
        T, scale, alpha, r_exp,
        WINDOW_LEFT: tl.constexpr,
        KV_REPEAT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        off_b = tl.program_id(1)
        off_hkv = tl.program_id(2)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, BLOCK_D)
        mask_n = offs_n < T

        k_ptrs = (K_ptr + off_b * stride_kb + offs_n[:, None] * stride_kt
                  + off_hkv * stride_kh + offs_d[None, :] * stride_kd)
        v_ptrs = (V_ptr + off_b * stride_vb + offs_n[:, None] * stride_vt
                  + off_hkv * stride_vh + offs_d[None, :] * stride_vd)
        k = tl.load(k_ptrs, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        min_k = pid_n * BLOCK_N
        max_k = tl.minimum((pid_n + 1) * BLOCK_N - 1, T - 1)
        start_m = (min_k // BLOCK_M) * BLOCK_M
        if WINDOW_LEFT >= 0:
            end_m = tl.minimum(
                T, tl.cdiv(max_k + WINDOW_LEFT + 1, BLOCK_M) * BLOCK_M
            )
        else:
            end_m = T

        alpha_m1 = alpha - 1.0
        dk_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, BLOCK_D], dtype=tl.float32)

        for rep in range(KV_REPEAT):
            off_hq = off_hkv * KV_REPEAT + rep
            for start_i in range(start_m, end_m, BLOCK_M):
                offs_m = start_i + tl.arange(0, BLOCK_M)
                mask_m = offs_m < T

                q_ptrs = (Q_ptr + off_b * stride_qb + offs_m[:, None] * stride_qt
                          + off_hq * stride_qh + offs_d[None, :] * stride_qd)
                do_ptrs = (dO_ptr + off_b * stride_dob + offs_m[:, None] * stride_dot
                           + off_hq * stride_doh + offs_d[None, :] * stride_dod)
                q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)
                do = tl.load(do_ptrs, mask=mask_m[:, None], other=0.0)
                tau = tl.load(Tau_ptr + off_b * stride_tb + off_hq * stride_th
                              + offs_m * stride_tt, mask=mask_m, other=0.0)
                delta = tl.load(Delta_ptr + off_b * stride_tb + off_hq * stride_th
                                + offs_m * stride_tt, mask=mask_m, other=0.0)

                qk = tl.dot(q, tl.trans(k)).to(tl.float32) * (scale * alpha_m1)
                valid = ((offs_n[None, :] <= offs_m[:, None])
                         & mask_m[:, None] & mask_n[None, :])
                if WINDOW_LEFT >= 0:
                    valid = valid & ((offs_m[:, None] - offs_n[None, :]) <= WINDOW_LEFT)

                diff = qk - tau[:, None]
                pos = valid & (diff > 0.0)
                d_pos = tl.where(pos, diff, 0.0)
                safe = tl.maximum(d_pos, 1e-20)
                p = tl.where(pos, tl.exp(r_exp * tl.log(safe)), 0.0)
                u = tl.where(pos, tl.exp((r_exp - 1.0) * tl.log(safe)), 0.0)

                dp = tl.dot(do, tl.trans(v)).to(tl.float32)
                ds = u * (dp - delta[:, None])

                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q)
                dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do)

        dk_acc *= scale
        dk_ptrs = (dK_ptr + off_b * stride_kb + offs_n[:, None] * stride_kt
                   + off_hkv * stride_kh + offs_d[None, :] * stride_kd)
        dv_ptrs = (dV_ptr + off_b * stride_vb + offs_n[:, None] * stride_vt
                   + off_hkv * stride_vh + offs_d[None, :] * stride_vd)
        tl.store(dk_ptrs, dk_acc.to(dK_ptr.dtype.element_ty), mask=mask_n[:, None])
        tl.store(dv_ptrs, dv_acc.to(dV_ptr.dtype.element_ty), mask=mask_n[:, None])

    class _AdaSplashAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, alpha: float, n_iter: int, window_left: int):
            _check_entmax_args(alpha, n_iter)
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()
            b, t, hq, d = q.shape
            hkv = k.shape[2]
            if hq % hkv != 0:
                raise ValueError("query heads must be divisible by KV heads")
            if d not in {16, 32, 64, 128}:
                raise ValueError(
                    f"AdaSplash Triton kernels require head_dim in {{16, 32, 64, 128}}, got {d}"
                )
            kv_repeat = hq // hkv
            scale = d ** -0.5
            r_exp = 1.0 / (alpha - 1.0)

            out = torch.empty_like(q)
            tau = torch.empty((b, hq, t), device=q.device, dtype=torch.float32)

            block_m = 64
            block_n = 64
            grid = (triton.cdiv(t, block_m), b, hq)
            _adasplash_fwd_kernel[grid](
                q, k, v, out, tau,
                *q.stride(), *k.stride(), *v.stride(), *out.stride(), *tau.stride(),
                t, scale, alpha, r_exp,
                WINDOW_LEFT=window_left,
                KV_REPEAT=kv_repeat,
                N_ITER=n_iter,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=d,
                num_warps=4,
                num_stages=2,
            )
            ctx.save_for_backward(q, k, v, tau)
            ctx.alpha = float(alpha)
            ctx.window_left = int(window_left)
            return out

        @staticmethod
        def backward(ctx, grad_out):
            q, k, v, tau = ctx.saved_tensors
            grad_out = grad_out.contiguous()
            b, t, hq, d = q.shape
            hkv = k.shape[2]
            kv_repeat = hq // hkv
            scale = d ** -0.5
            r_exp = 1.0 / (ctx.alpha - 1.0)

            delta = torch.empty_like(tau)
            dq = torch.empty_like(q)
            dk = torch.empty_like(k)
            dv = torch.empty_like(v)

            block_m = 64
            block_n = 64
            grid_q = (triton.cdiv(t, block_m), b, hq)
            _adasplash_bwd_delta_kernel[grid_q](
                q, k, v, grad_out, tau, delta,
                *q.stride(), *k.stride(), *v.stride(), *grad_out.stride(), *tau.stride(),
                t, scale, ctx.alpha, r_exp,
                WINDOW_LEFT=ctx.window_left,
                KV_REPEAT=kv_repeat,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=d,
                num_warps=4,
            )
            _adasplash_bwd_dq_kernel[grid_q](
                q, k, v, grad_out, tau, delta, dq,
                *q.stride(), *k.stride(), *v.stride(), *grad_out.stride(), *tau.stride(),
                t, scale, ctx.alpha, r_exp,
                WINDOW_LEFT=ctx.window_left,
                KV_REPEAT=kv_repeat,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=d,
                num_warps=4,
            )
            grid_kv = (triton.cdiv(t, block_n), b, hkv)
            _adasplash_bwd_dkv_kernel[grid_kv](
                q, k, v, grad_out, tau, delta, dk, dv,
                *q.stride(), *k.stride(), *v.stride(), *grad_out.stride(), *tau.stride(),
                t, scale, ctx.alpha, r_exp,
                WINDOW_LEFT=ctx.window_left,
                KV_REPEAT=kv_repeat,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
                BLOCK_D=d,
                num_warps=4,
            )
            return dq, dk, dv, None, None, None


@torch.compiler.disable
def adasplash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: float = 1.5,
    n_iter: int = 3,
    window_left: int = -1,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Causal GQA alpha-entmax attention.

    On CUDA BF16/FP16 this dispatches to the Triton kernels. Other placements
    and dtypes use the PyTorch reference (chunked over queries). CUDA dropout
    is deliberately rejected rather than silently falling back to a slow
    quadratic reference during a full training run.
    """
    _check_entmax_args(alpha, n_iter)
    if dropout_p > 0.0:
        if q.is_cuda:
            raise RuntimeError(
                "AdaSplash Triton path does not implement dropout; set dropout=0.0"
            )
        return reference_entmax_attention(
            q, k, v, alpha=alpha, n_iter=max(n_iter, 5),
            window_left=window_left, dropout_p=dropout_p,
        )

    if q.is_cuda:
        if not TRITON_AVAILABLE:
            raise RuntimeError(
                "AdaSplash on CUDA requires Triton (installed by the PyTorch CUDA "
                "wheel). Run scripts/install.sh on the Linux GPU machine."
            )
        if q.dtype == torch.float32:
            return reference_entmax_attention(
                q, k, v, alpha=alpha, n_iter=max(n_iter, 5),
                window_left=window_left, dropout_p=0.0,
            )
        return _AdaSplashAttention.apply(q, k, v, float(alpha), int(n_iter), int(window_left))

    return reference_entmax_attention(
        q, k, v, alpha=alpha, n_iter=max(n_iter, 5),
        window_left=window_left, dropout_p=0.0,
    )
