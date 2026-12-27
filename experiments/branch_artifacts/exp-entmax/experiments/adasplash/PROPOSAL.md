# AdaSplash (alpha-entmax) — Track A experiment proposal

Status: **implementation and CPU correctness checks complete; no GPU training run has been started.**
Do not read this file as a result. The candidate and ablation rows below are planned, not measured.

## Code revision

Implementation currently lives in the uncommitted working tree:
`adasplash_attn.py`, `tests/test_adasplash.py`, and edits to `model.py`,
`train.py`, `inference.py`, `scripts/train.sh`, and `docs/SETUP.md`. Record the
final commit hash/diff in the report before launching the GPU run.

## Research question

Does replacing the baseline's dense softmax attention (plus learned zero-value
sink) with alpha-entmax attention lower full-vocabulary next-token CE at the
same 2,999,910,400-token budget, starting from random weights?

## Hypothesis and mechanism

Softmax assigns nonzero probability to every visible key. Alpha-entmax
(`alpha > 1`) assigns exact zeros to scores below a data-dependent threshold,
so attention mass can concentrate on a few relevant keys. If the baseline's
learned sink is compensating for softmax's dense allocation, then exact sparse
normalization may learn a better model from the same data. The primary risk is
that sparse attention loses useful long-range context, especially on the six
global/NoPE layers.

## Control and treatment

- **Control:** the unchanged baseline run in `experiments/baseline/`
  (softmax + learned sink, seeded 1337). Its final frozen-validation CE is
  `3.0084682926535606` at step 18,310 / 2,999,910,400 tokens. Its data
  fingerprint (`fa8e5650...5e7680`) and model configuration are recorded in
  `experiments/baseline/metrics.jsonl`.
- **Candidate:** identical recipe, data, schedule, batch geometry, seed, and
  token budget; only `attn_type` changes to `adasplash` with `alpha=1.5`,
  `n_iter=3`, applied to every layer. Sinks are removed on those layers.
- **Ablation:** global-only alpha-entmax (softmax + sink remains on the 12
  local/windowed layers), matching the ModernBERT setting in the AdaSplash
  paper. This tests whether the effect comes from the global layers or from
  local attention too.

One main factor changes in the primary comparison; the ablation changes the
placement of the same factor.

## Parameters

| Model | Total = trainable | Sinks | Within 131,846,415–161,145,617? |
|---|---:|---:|---|
| Baseline softmax+sink | 146,496,016 | 144 | yes |
| AdaSplash, all layers | 146,495,872 | 0 | yes |
| AdaSplash, global only | 146,495,968 | 96 | yes |

The model is dense (no experts or auxiliary heads); active-per-token equals the
total. The only parameter delta is the removed sink logits. All values were
checked by `tests/test_adasplash.py` with the real 18-layer configuration.

## Data and protocol

- Same reconstructed corpus and prepared files as the control; reuse the
  control's data fingerprint. Do not change bytes, tokenizer, context (2048),
  mixture, ordering, or validation stream.
- Exact budget: 18,310 updates x 163,840 tokens = 2,999,910,400 predicted
  targets. Validation every 250 updates and at the exact final budget.
- Primary metric: full-vocabulary next-token CE over the frozen 128 x 2048
  validation targets. Perplexity is `exp(CE)`. Task suite: HellaSwag
  `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm`, no
  `--limit`.
- Seed 1337. One seed is a preliminary observation; repeats require allocated
  GPU budget.

## Commands

```bash
# Control (already completed as experiments/baseline; rerun only if the
# prepared bytes or code path differ)
GPU_ID=0 OUT_DIR=runs/control_3b bash scripts/train.sh

# Candidate: all-layer alpha-entmax, changing only the attention activation
GPU_ID=0 OUT_DIR=runs/adasplash_a15 ATTN_TYPE=adasplash bash scripts/train.sh

# Ablation: alpha-entmax only on global layers
GPU_ID=0 OUT_DIR=runs/adasplash_global ATTN_TYPE=adasplash \
  ADASPLASH_GLOBAL_ONLY=1 bash scripts/train.sh
```

Resume with the same `ATTN_TYPE`/`ADASPLASH_GLOBAL_ONLY` values; the trainer
rejects a mismatch with the checkpoint.

## Correctness checks performed (CPU)

| Check | Result |
|---|---|
| Alpha-entmax reference vs 200-iteration bisection / finite differences (float64) | pass; gradient matches the analytic Jacobian to ~1e-16 |
| Chunked reference vs full `[B,H,T,T]` reference (float32/float64, GQA, window) | pass |
| `torch.autograd.gradcheck` of the reference attention | pass |
| Full-model causality with non-zero residual projections (both attention modes) | pass (exact zero prefix change) |
| Next-token loss equals direct shifted-target CE | pass |
| Parameter inventory and optimizer coverage | pass: 146,496,016 / 146,495,872 / 146,495,968 |
| One optimizer step (forward, backward, Muon+AdamW) finite | pass |
| State-dict round-trip preserves logits | pass |
| Triton kernels vs reference on CPU Triton interpreter: forward and dQ/dK/dV, T=17/70, full/window, GQA 2:1 and 4:1 | pass (atol 2e-4 / 3e-4) |
| Triton interpreter future-token perturbation leaves prefix unchanged | pass |
| CUDA/Triton test on the actual 3090 | **not run yet** (no GPU in this environment) |
| `scripts/verify_artifacts.py --checkpoints none` | pass |
| `check_starter.py` parser defaults + launcher mock (UTF-8/POSIX) | pass; full Windows run is blocked by path/shebang handling, run it on Linux |

## Risks and limitations

- Alpha is fixed at 1.5 from random initialization, following the paper's GPT-2
  experiment. The paper anneals alpha for ModernBERT continuous pretraining; if
  the pilot diverges, an annealed schedule is the first follow-up. With the
  Halley solver, alpha > 1.5 requires at least five iterations (the code
  enforces this); alpha = 1.5 and the suggested 1.25 ablation use three.
- The Triton kernels are dense-tiled (no block mask). At T=2048 the paper's
  block-sparse variant is not expected to help, but the extra QK passes may
  make attention slower than FlashAttention-2. Track A is equal-token, so this
  affects cost, not the primary metric; measure and report it.
- Cached KV decoding is not implemented for AdaSplash. The frozen loss scorer
  and the four multiple-choice benchmarks use full forward passes and work;
  `scripts/generate.py` intentionally refuses AdaSplash checkpoints.
- A single seed cannot establish a robust win. The control's and candidate's
  runs must use the same prepared bytes and the same code path around the
  modification.
- The existing baseline predates the added attention dispatch. Its default
  `softmax_sink` path is unchanged by this patch, but a matched control rerun on
  the final code revision is the cleanest audit.

## Experiment ledger

| Run | Change / hypothesis | Seed | Tokens | GPU-hours | Result / status | Next decision |
|---|---|---:|---:|---:|---|---|
| control | Baseline softmax+sink, reconstructed corpus | 1337 | 2,999,910,400 | not recorded; run README reports 03:58:59 training duration | **Completed**: final CE 3.0084682926535606 | Reference for A/B |
| candidate | All-layer alpha-entmax, alpha=1.5, n_iter=3 | 1337 | 2,999,910,400 | not yet measured | **Planned; not run** | Run after GPU correctness + bounded pilot |
| ablation | Global-only alpha-entmax | 1337 | 2,999,910,400 | not yet measured | **Planned; not run** | Decide whether local layers help |

## Primary references

- N. Goncalves, M. Treviso, A. F. T. Martins. "AdaSplash: Adaptive Sparse
  Flash Attention." ICML 2025, arXiv:2502.12082v2.
  Code: https://github.com/deep-spin/adasplash
- N. M. T. Goncalves et al. "AdaSplash-2: Faster Differentiable Sparse
  Attention." arXiv:2604.15180v1 (2026). Considered but not implemented: its
  histogram/block-sparse machinery targets long contexts (4K–128K); at
  T=2048 the dense hybrid is the appropriate first experiment.
