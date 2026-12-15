# Experiment: Looped MiniPLE — Repeated Middle Transformer Stack

**Track:** A — Lower validation loss at the same training-token budget  
**Branch:** `exp/looped-middle-stack`  
**Status:** Full 3B-token training completed

## 1. Research Question

Can repeatedly applying a shared subset of Transformer layers improve
language modeling performance without increasing the number of unique
model parameters?

We investigate whether additional computational depth, obtained through
weight sharing, improves MiniPLE's next-token prediction performance.

## 2. Hypothesis

Our hypothesis is that repeatedly applying the same middle Transformer
blocks allows the model to progressively refine its hidden representations.

We expect:

- Lower validation cross-entropy at the same training-token budget.
- No increase in unique model parameters.
- Higher computational cost per token due to repeated layer execution.
- Potential improvements in downstream language understanding benchmarks.

This is primarily a quality experiment, not a compute-efficiency experiment.

## 3. Motivation and Related Work

The experiment is motivated by research on recurrent computation and
parameter sharing in Transformers.

### Universal Transformers

Dehghani et al., "Universal Transformers" (2018).
https://arxiv.org/abs/1807.03819

Introduces repeated transformations of token representations through
shared computation.

### ALBERT

Lan et al., "ALBERT: A Lite BERT for Self-supervised Learning of
Language Representations" (2019).
https://arxiv.org/abs/1909.11942

Investigates cross-layer parameter sharing to reduce model size.

### How to Loop Your Transformer

"How to Loop Your Transformer: Loop Scaling, Specialization,
and Parallel Inference" (2026).
https://arxiv.org/abs/2610.40325

Studies different looping configurations, their computational costs,
and the trade-off between model quality and repeated computation.

Our experiment uses a repeated middle stack within MiniPLE rather
than reproducing any of these architectures exactly.

## 4. Architecture

### Original MiniPLE

- Transformer blocks: 18
- Hidden dimension: 640
- FFN dimension: 3072
- PLE dimension: 64
- Query heads: 8
- KV heads: 2
- Context length: 2048
- Reference parameter count: 146,496,016

### Proposed Modification

We repeat the middle six Transformer blocks twice.

Zero-based block execution:

Original:
  [0-5] -> [6-11] -> [12-17]

Looped:
  [0-5] -> [6-11] -> [6-11] -> [12-17]

Configuration:

- loop_start = 6
- loop_end = 12 (exclusive)
- loop_repeats = 2

The architecture contains 18 unique blocks but executes 24 blocks
during each forward pass.

The repeated blocks share the same learned parameters.

## 5. Implementation Changes

Files modified or introduced:

- `model.py`: configurable repeated middle-stack execution.
- `train.py`: looping arguments and configuration handling.
- `inference.py`: support for the modified execution sequence.
- `tests/test_looped_architecture.py`: architectural correctness tests.
- `scripts/test_looped_cache.py`: inference/cache checks.
- `scripts/pilot_looped.py`: initial pilot.
- `scripts/pilot_looped.sbatch`: pilot execution.
- `scripts/pilot_looped_realdata.sbatch`: real-data integration pilot.
- `scripts/train_looped.sbatch`: full training configuration.

The implementation keeps the original parameter tensors and changes
the order in which the Transformer blocks are executed.

## 6. Experimental Setup

| Setting | Value |
|---|---|
| Training tokens | 2,999,910,400 |
| Optimizer updates | 18,310 |
| Microbatch size | 20 |
| Gradient accumulation | 4 |
| Tokens per update | 163,840 |
| Context length | 2048 |
| Seed | 1337 |
| AdamW learning rate | 7.5e-4 |
| Muon learning rate | 1e-3 |
| Weight decay | 0.2 |
| Gradient clipping | 0.2 |
| Warmup tokens | 10,000,000 |
| Precision | BF16 |
| Attention backend | FlashAttention |
| Loss backend | Liger |
| Gradient checkpointing | Enabled |

Training uses the original MiniPLE data-mixture schedule and
PR360 sampled-softmax training objective.

Validation uses ordinary full-vocabulary next-token cross-entropy.

Data fingerprint:
`fa8e5650b88e23082ed2a4e43d74e29b6fb923cbce3fc48f92b428721f5e7680`

## 7. Results

### Completed Full Training

The model completed all 18,310 updates and consumed exactly
2,999,910,400 predicted training tokens.

There are 74 validation records in the training log.

| Step | Tokens | Validation CE |
|---|---:|---:|
| 18,000 | 2,949,120,000 | 2.984916 |
| 18,250 | 2,990,080,000 | 2.978938 |
| 18,310 | 2,999,910,400 | **2.978514** |

The final validation cross-entropy is **2.978514**.

### Comparison With Optimized Control

A previously reported optimized standard MiniPLE run achieved
approximately 2.99847 validation CE.

If confirmed under matched conditions, this would correspond to
an improvement of approximately 0.01996 CE.

**Important:** The control value and matching conditions still need
verification against the original control metrics.

The looped experiment also changes optimizer hyperparameters relative
to the original course baseline. Therefore, a comparison against the
unchanged course baseline alone does not isolate the effect of looping.

### Downstream Benchmarks

HellaSwag, PIQA, ARC-Easy and ARC-Challenge evaluations were performed
during experimentation. Their raw results must be located and verified
before publishing the final benchmark comparison.

## 8. Interpretation

The completed run demonstrates that the looped architecture can
successfully train for the full Track A token budget.

The final development validation CE is promising.

However, increasing the number of executed layers also increases
computation per token. This improvement should not be interpreted
as a training-speed improvement.

A controlled comparison with the same optimizer, data, seed, and
validation protocol is required to attribute the improvement to
the repeated Transformer stack.

## 9. Limitations

- Only one completed looped seed is documented here.
- The matched-control comparison needs final verification.
- Repeating blocks increases computation and potentially inference latency.
- The official protocol specifies one RTX 3090; alternative Leonardo
  GPUs must be disclosed.
- Public validation is a development set, not a secret test set.
- Downstream benchmark raw results remain to be verified and uploaded.

## 10. Reproducibility

Full training script:
`scripts/train_looped.sbatch`

Full training metrics:
`experiments/exp-looped/middle_stack_2x_10m/metrics.jsonl`

Final checkpoint on Leonardo:
`experiments/exp-looped/middle_stack_2x_10m/final_l3_mix.pt`

The checkpoint should remain in appropriate artifact storage rather
than being committed directly to GitHub.

Keep the exact model configuration, optimizer settings, training
metrics, hardware details, environment, and source revision.

## 11. Next Steps

1. Verify the matched optimized control.
2. Upload and inspect the four downstream benchmark results.
3. Quantify additional GPU computation and training time.
4. Investigate loop-specific LoRA and timestep scaling separately.
5. Produce a final controlled comparison and research report.

## 12. Course Guidelines

- [Experimental Protocol](../docs/PROTOCOL.md)
- [Track Requirements](../docs/TRACKS.md)
- [Deliverables](../docs/DELIVERABLES.md)

All results must follow the professor's experimental protocol.
