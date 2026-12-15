# A10 — PLE32 + Looped Transformer

**Track:** A — Lower validation loss at a fixed training-token budget  
**Status:** Completed  
**Architecture:** 22-layer MiniPLE with repeated middle stack  
**Seed:** 1337

## 1. Research Question

Can middle-stack weight sharing improve language modeling quality
when combined with a deeper, parameter-efficient MiniPLE architecture?

## 2. Hypothesis

Increasing executed computational depth through repeated Transformer
blocks can improve representation refinement without increasing the
number of unique model parameters.

We hypothesize that looping will complement PLE capacity reallocation
and improve validation cross-entropy relative to the 22-layer PLE32
control.

## 3. Architecture

| Property | PLE-Depth control | A10 |
|---|---:|---:|
| Unique Transformer layers | 22 | 22 |
| Executed Transformer blocks | 22 | 28 |
| Hidden dimension | 640 | 640 |
| FFN dimension | 2944 | 2944 |
| PLE dimension | 32 | 32 |
| Unique parameters | 146,364,528 | 146,364,528 |
| Loop repetitions | 1 | 2 |

A10 repeats blocks 8–13 (zero-based indexing) twice as a complete
middle stack, reusing their parameters.

Execution order:

    0...7 -> 8...13 -> 8...13 -> 14...21

The architecture increases the number of executed blocks by 27.3%
without increasing unique model parameters. This is not a
compute-matched comparison.

## 4. Experimental Setup

Both models were trained from random initialization.

| Setting | Value |
|---|---|
| Training tokens | 2,999,910,400 |
| Optimizer updates | 18,310 |
| Microbatch | 20 |
| Gradient accumulation | 4 |
| Context length | 2048 |
| AdamW learning rate | 0.00075 |
| Muon learning rate | 0.001 |
| Weight decay | 0.2 |
| Gradient clipping | 0.2 |
| Warmup tokens | 10,000,000 |
| Random seed | 1337 |
| Precision | BF16 |
| Attention | FlashAttention |
| Loss backend | Liger |
| Sampled softmax | PR360, full vocabulary during cooldown |

Data fingerprint:

    fa8e5650b88e23082ed2a4e43d74e29b6fb923cbce3fc48f92b428721f5e7680

The control and treatment used identical training hyperparameters,
data fingerprint, token budget, and seed. A10 used gradient
checkpointing, whereas the PLE-Depth control did not.

## 5. Correctness Checks

- 37 existing unit tests passed.
- Verified 22 unique layers and 28 block executions.
- Verified 146,364,528 unique parameters.
- Verified shared middle-stack execution order.
- Completed a 10-step real-data GPU pilot.
- Confirmed finite gradients and decreasing pilot training loss.
- Confirmed successful validation and checkpoint creation.

The 10-step pilot is an engineering check, not a model-quality result.

## 6. Final Validation Results

Full-vocabulary next-token cross-entropy on the frozen L2
validation reference, after exactly 3B training-token exposures.

| Model | Final CE |
|---|---:|
| Original MiniPLE | 3.008468 |
| PLE-Depth control | 2.975927 |
| A10 — PLE32 + Looping | **2.958952** |

A10 improves upon PLE-Depth by 0.016975 nats per token.

Relative to the original MiniPLE baseline, the improvement is
approximately 0.049516 nats per token.

A10 achieved the best validation CE among our completed experiments.

## 7. Downstream Benchmarks

All evaluations are zero-shot, with the original benchmark
revisions and the same evaluation pipeline.

| Benchmark | Original | PLE-Depth | A10 |
|---|---:|---:|---:|
| HellaSwag (acc_norm) | 32.82% | 34.07% | **34.35%** |
| PIQA (acc) | 64.20% | 64.64% | 64.64% |
| ARC-Easy (acc) | 53.41% | 54.84% | **54.92%** |
| ARC-Challenge (acc_norm) | 25.51% | **27.65%** | 25.09% |
| Unweighted mean | 43.99% | **45.30%** | 44.75% |

A10 has stronger validation CE but does not uniformly improve
downstream accuracy. ARC-Challenge is notably lower than for
PLE-Depth. These single-run benchmark differences should not
be interpreted as statistically established regressions.

## 8. Interpretation

The controlled experiment supports the hypothesis that repeating
middle Transformer blocks can improve next-token prediction
without increasing unique parameter count.

However, the repeated execution increases training and inference
computation. Therefore, this result demonstrates a quality
improvement at fixed parameters and tokens, not fixed FLOPs.

The downstream results indicate that lower validation CE does
not necessarily imply better multiple-choice benchmark accuracy.

## 9. Limitations

- Only one random seed was evaluated.
- The frozen validation set is a development set, not a private test set.
- Additional executed blocks increase computation.
- Gradient checkpointing settings differ from the control.
- The course protocol specifies one RTX 3090; training on Leonardo
  must be disclosed and approved if required.
- The generality of the improvement beyond the current dataset
  and training budget remains unknown.

## 10. Reproducibility

Full training:

    sbatch scripts/train_ple32_loop22_full.sbatch

Full downstream evaluation:

    sbatch scripts/benchmark_a10.sbatch

Training metrics:

    experiments/exp-ple32-loop22/full_3b/metrics.jsonl

Benchmark results:

    experiments/exp-ple32-loop22/full_3b/benchmark_full.json

Checkpoint integrity:

    experiments/exp-ple32-loop22/full_3b/checkpoint.sha256

The checkpoint is stored separately on Leonardo and is not
included in the Git repository.

Training Slurm elapsed time: 07:28:09.
Benchmark Slurm elapsed time: 00:06:47.

## 11. Related Work

- Dehghani et al. (2018), Universal Transformers.
  https://arxiv.org/abs/1807.03819

- Lan et al. (2019), ALBERT: A Lite BERT for
  Self-supervised Learning of Language Representations.
  https://arxiv.org/abs/1909.11942

## 12. Conclusion

A10 achieved validation CE 2.958952, improving by 0.016975
over its matched 22-layer PLE-Depth control while maintaining
the same number of unique parameters and training-token exposures.

The gain is promising but comes at additional execution cost
and does not consistently translate into improved downstream
benchmark accuracy.
