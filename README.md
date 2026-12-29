# MiniPLE Challenge — Improving Language Modeling at a Fixed Token Budget

**Foundations of Data Science · Sapienza University of Rome**

Egnald Çela · Claudia Di Carlo · Martina Monetti · Gianmaria Romano

## Overview

This project investigates architectural and optimization improvements
to MiniPLE, a compact language model with approximately 146.5 million
parameters.

Our primary objective is Track A: improving language modeling quality
under a fixed training budget of 2,999,910,400 tokens.

Starting from the original MiniPLE architecture, we investigate how
model capacity can be redistributed across transformer depth,
feed-forward networks, per-layer embeddings and repeated block
executions. We also evaluate alternative attention mechanisms,
training objectives, normalization strategies and optimizer settings.

Our best configuration achieves a mean validation cross-entropy
of 2.950853 across three seeds, corresponding to a 1.92% reduction
relative to our reproduced baseline.

## Main contributions

- **Parameter redistribution:** reducing per-layer embedding dimensions
  and reallocating the available parameter budget to transformer depth.
- **Looped Transformers:** increasing effective computational depth
  through repeated execution of shared middle transformer blocks.
- **Combined architecture:** integrating reduced PLE dimensions,
  increased physical depth and middle-stack looping.
- **Training optimization:** investigating learning rates, warmup,
  weight decay, gradient clipping and sampled-softmax scheduling.
- **Architectural ablations:** evaluating attention patterns, SwiGLU,
  MobileLLM-inspired architectures, n-gram embeddings, LoRA,
  timestep modulation, Entmax and Soft-MTP.
- **PLE removal:** investigating whether additional transformer layers
  can compensate for the complete removal of per-layer embeddings.
- **Multiseed evaluation:** repeating the strongest configuration
  with three random seeds.

## Experimental protocol

| Setting | Value |
|---|---|
| Primary track | A — Quality at equal tokens |
| Reference parameters | 146,496,016 |
| Allowed parameter band | 131,846,415–161,145,617 |
| Training token budget | 2,999,910,400 |
| Optimizer updates | 18,310 |
| Effective batch size | 163,840 tokens |
| Microbatch size | 20 sequences |
| Gradient accumulation | 4 |
| Context length | 2,048 |
| Vocabulary size | 32,768 |
| Validation sequences | 128 |
| Validation interval | 250 updates |
| Primary metric | Full-vocabulary next-token cross-entropy |
| Initial seed | 1337 |
| Additional seeds | 1338, 1339 |

The primary comparison uses our reproduced baseline on the
reconstructed training corpus. The historical instructor reference
is reported separately because it used different training slices.

Experiments were conducted using several computing environments,
including NVIDIA A100 GPUs on the Leonardo supercomputer at CINECA.
This hardware differs from the default RTX 3090 specified in the
assignment protocol. Hardware-specific timing results must therefore
be interpreted within their respective environments.

We make no Track C speedup claim.

## Final architecture

The strongest evaluated configuration combines:

| Component | Configuration |
|---|---|
| Unique transformer blocks | 23 |
| Executed transformer blocks | 29 |
| Model dimension | 640 |
| FFN dimension | 2,944 |
| PLE dimension | 32 |
| Query heads | 8 |
| Key/value heads | 2 |
| Local attention window | 256 |
| Repeated blocks | 9–14, inclusive |
| Middle-stack executions | 2 |
| Learning rate | 0.00075 |
| Muon learning rate | 0.001 |
| Weight decay | 0.2 |
| Gradient clipping | 0.2 |
| Warmup tokens | 10,000,000 |

The execution structure is:

    Input embeddings
           |
      Blocks 1–8
           |
      Blocks 9–14
           |
      Blocks 9–14 (shared weights)
           |
      Blocks 15–23
           |
      Final normalization
           |
      Tied language modeling head

Repeated executions reuse transformer parameters and their associated
per-layer embeddings. Cached inference maintains separate KV-cache
slots for each execution.

The final configuration disables the forced transition to full
softmax at the beginning of cooldown. Actual candidate counts
remain available in the training logs.

Validation always uses the full vocabulary and the ordinary
next-token prediction objective.

## Main results

All results in this table correspond to completed training runs
with the exact 3B-token budget.

Lower cross-entropy is better.

| Configuration | Validation CE |
|---|---:|
| Historical instructor reference | 3.008161 |
| Reproduced baseline | 3.008468 |
| Learning-rate optimization | 2.999498 |
| Combined optimization, 5M warmup | 2.997268 |
| Peri-normalization | 2.998195 |
| PLE16 with expanded FFN and higher LR | 2.975671 |
| Looped middle stack | 2.978514 |
| Increased depth with PLE32 | 2.975927 |
| MobileLLM-inspired architecture | 2.976019 |
| 22-layer PLE32 + looping | 2.958952 |
| 23-layer PLE32 + looping | 2.951984 |
| PLE32 + looping + cooldown configuration (A14) | 2.951808 |
| Complete PLE removal + 26 layers | 2.954511 |
| SwiGLU | 3.000513 |
| Entmax attention | 3.004341 |
| Soft-MTP | 3.210907 |

These configurations include both individual modifications and
combined treatments. Differences between combined configurations
cannot be attributed exclusively to a single architectural component.

The complete machine-readable inventory is available in
[results/experiment_summary.csv](results/experiment_summary.csv).

## Multiseed evaluation

The final configuration was evaluated using three seeds.

| Seed | Validation CE |
|---|---:|
| 1337 | 2.951808 |
| 1338 | 2.950580 |
| 1339 | 2.950172 |
| Mean | 2.950853 |
| Sample standard deviation | 0.000852 |

The original seed-1337 experiment resumed from the stage-one
checkpoint of the corresponding looped architecture. The two
additional seeds were trained continuously from random initialization.

The results demonstrate consistency across the three evaluated
candidate runs. The reproduced baseline has not undergone the same
three-seed replication, limiting statistical conclusions about the
difference between baseline and candidate distributions.

## Ablation studies

### Depth, width and per-layer embeddings

We investigated different allocations of the model parameter budget
across FFN width, PLE dimensions and transformer depth.

Reducing PLE dimensions provided additional capacity for transformer
layers and wider feed-forward networks. The strongest combined
architecture uses 23 unique blocks with PLE dimension 32.

Complete PLE removal enabled a 26-layer model with 144,544,336
parameters while preserving the original model and FFN widths.

This configuration achieved a validation CE of 2.954511, suggesting
that increased transformer depth is a competitive alternative to
explicit per-layer token embeddings in the evaluated setting.

### Looped Transformers

Middle-stack looping increases the number of computational block
executions through parameter sharing.

We investigated different physical depths, repeated-stack
configurations and additional repetitions.

At 500 updates:

| Configuration | Validation CE |
|---|---:|
| 23-layer looping | 4.205386 |
| 22-layer, three middle-stack executions | 4.207772 |
| 24-layer looping | 4.208000 |

These pilot results guided architecture selection. Their short
training horizons limit conclusions about final convergence.

### Optimization and regularization

We evaluated learning rates, Muon learning rates, AdamW settings,
warmup duration, weight decay and gradient clipping.

The best recovered combined optimization experiment achieved
2.997268 validation CE with a 5M-token warmup.

The final looped architecture uses a separately evaluated
optimization configuration with a 10M-token warmup.

### Attention and normalization

Our experiments include:

- Local/global attention patterns.
- Local attention window sizes.
- Global positional encoding and RoPE settings.
- Query and key/value head counts.
- LayerScale and peri-normalization.
- Value residual connections.
- Entmax attention.

Peri-normalization achieved 2.998195 after full-budget training.

Entmax achieved 3.004341 in the evaluated full-budget configuration,
providing a limited improvement over the reproduced baseline.

### Alternative architectures and objectives

We also investigated:

- SwiGLU feed-forward networks.
- MobileLLM-inspired depth/width redistribution.
- Causal bigram embeddings.
- Loop-specific low-rank adapters.
- Timestep-dependent modulation.
- Soft multi-token prediction.

The Soft-MTP configuration achieved 3.210907, representing a
substantial degradation relative to the reproduced baseline.

Pilot results and unsuccessful experiments are retained as part
of the experimental evidence.


## Experimental figures

### Validation cross-entropy

![Validation CE across three seeds](results/figures/report_plot.png)

Full-vocabulary validation CE across the reproduced A100 baseline
and three independent seeds of our final configuration.

### Architectural progression

![Architectural progression](results/figures/conclusion_experiment_progress.png)

<details>
<summary>Additional experimental figures</summary>

### Training objectives

![Training objectives](results/figures/training_objectives.png)

### Optimization ablations

![Optimization ablations](results/figures/early_experiments_cooldown_zoom.png)

### Middle-stack looping

![Looping comparison](results/figures/first_looping_comparison.png)

</details>

## Trained model

The final seed-1337 checkpoint is available through
[GitHub Releases](https://github.com/EgnaldCela/miniple-challenge_fds/releases/tag/v1.0.0).

- [Download checkpoint](https://github.com/EgnaldCela/miniple-challenge_fds/releases/download/v1.0.0/final_l3_mix.pt)
- Validation CE: 2.951808
- Training tokens: 2,999,910,400
- Parameters: 152,064,152
- [Checkpoint SHA256 hashes](results/checkpoints/a14_sha256.txt)

## Reproducibility

### Installation and data preparation

Follow the original [installation guide](docs/SETUP.md).

    git clone https://github.com/EgnaldCela/miniple-challenge_fds.git
    cd miniple-challenge_fds

    bash scripts/install.sh
    source .venv/bin/activate

    python scripts/verify_artifacts.py --checkpoints none

    python -u prepare_data.py --out-dir data/ultrafineweb_3b

    python train.py \
        --data-dir data/ultrafineweb_3b \
        --validate-data-only

Training data must be reconstructed locally. The frozen tokenizer
and validation artifacts are supplied by the original assignment.

### Train the final configuration from scratch

Run on an authorized CUDA GPU using the prepared training corpus.

    python -u train.py \
        --data-dir data/ultrafineweb_3b \
        --out-dir runs/a14_seed1337 \
        --n-layers 23 \
        --d-ff 2944 \
        --ple-dim 32 \
        --attention-pattern GGLLLGLLLGLLLGLLLGLLLLL \
        --loop-start 8 \
        --loop-end 14 \
        --loop-repeats 2 \
        --stage1-tokens 2100000000 \
        --decay-tokens 900000000 \
        --mix-start-tokens 1500000000 \
        --micro-batch 20 \
        --grad-accum 4 \
        --seq-len 2048 \
        --lr 7.5e-4 \
        --muon-lr 1e-3 \
        --weight-decay 0.2 \
        --grad-clip 0.2 \
        --warmup-tokens 10000000 \
        --attn flash \
        --loss-backend liger \
        --dtype bf16 \
        --device cuda \
        --sampled-softmax pr360 \
        --no-full-softmax-at-decay \
        --compile \
        --compile-mode max-autotune-no-cudagraphs \
        --grad-checkpointing \
        --log-interval 10 \
        --eval-interval 250 \
        --eval-sequences 128 \
        --save-interval 1000 \
        --seed 1337

Change the seed and output directory to reproduce the additional
continuous training runs.

The original resumed experiment is documented through its
[training script](scripts/train_a14_cooldown_sampled.sbatch)
and associated experimental records.

### Correctness checks

    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
        python -m unittest discover -s tests -v

The canonical implementation passed 37 CPU regression tests,
including eight tests specifically covering looped execution,
parameter sharing, gradient propagation, causal masking,
configuration serialization and KV-cache handling.

### Alternative implementations

The root source code preserves the final looped architecture.

Alternative implementations remain available through their original
Git commits and the patches in
[research/implementations](research/implementations/).

Each archived implementation includes its source commit, base
revision and implementation patch.

Experimental branch histories have been integrated into the
repository. Mutually incompatible architectures are preserved
independently rather than combined into one runtime.

## Repository structure

    model.py                  Canonical model implementation
    train.py                  Training and validation pipeline
    inference.py              Model inference
    muon.py                   Optimizer implementation
    sampled_softmax.py        Sampled-softmax implementation
    scripts/                  Training and evaluation scripts
    tests/                    Regression and correctness tests
    experiments/              Raw experimental evidence
    experiments/recovered/    Recovered Leonardo metrics
    experiments/multiseed/    Additional candidate seeds
    results/                  Consolidated experimental inventory
    research/                 Research documentation and implementations
    baselines/                Original immutable reference artifacts
    docs/                     Original assignment documentation
    templates/                Original submission templates

The consolidated inventory contains 81 unique metric files,
79 files with validation measurements and 34 completed
3B-token training runs.

Partial experiments, historical references and full-budget
experiments are distinguished by their recorded token counts
and completion status.

## Limitations and outstanding evidence

- The public frozen validation set is a development measurement.
  Independent instructor-held-out test results are not established.
- Candidate replication covers three seeds; the reproduced
  baseline is available for one seed.
- Several experiments combine architectural and optimization changes,
  limiting isolated causal attribution.
- Pilot experiments provide preliminary evidence at shorter horizons.
- Hardware and software environments differ across some experiments.
- Complete parameter inventories, auxiliary-target accounting,
  compute costs and checkpoint provenance require final auditing.
- The final configuration's complete four-task zero-shot benchmark
  results require verification.
- Large model checkpoints must be submitted separately through
  the designated course artifact storage.

## Original assignment and references

This project builds on the original
[MiniPLE Challenge](https://github.com/spindro/miniple-challenge)
by the course instructor.

The original assignment documentation remains available:

- [Experimental protocol](docs/PROTOCOL.md)
- [Track descriptions](docs/TRACKS.md)
- [Baseline documentation](docs/BASELINE.md)
- [Installation guide](docs/SETUP.md)
- [Reading guide](docs/READING.md)
- [Submission requirements](docs/DELIVERABLES.md)
- [Research documentation](research/README.md)

