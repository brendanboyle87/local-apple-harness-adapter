# CacheGrad Phase 3

Does differentiating the same model computation that sampled an action produce a better reinforcement-learning update? This phase replays complete LFM3-1.7B optimizer groups and compares the resulting policies on the same fixed contexts. Group 7, 21 and 41 cover low, typical and high historical probability discrepancy. The comparisons include the production update, native dense layer/head checkpointing and a validated sampler-shaped derivative.

**Outcome.** One of three groups passed the preregistered held-out diagnostic, versus two required. The cached method took 2.51–3.01× the native dense update time. The Stage 1 recommendation is to use conventional dense checkpointing and retain CacheGrad as a validated research prototype.

[Stage 1 report](report.md) · [Locked protocol](protocol.md) · [Training objective audit](objective.md) · [Archive inventory](archive.md) · [Learning prior art](prior-art.md) · [Contingent pilot](pilot-design.md)

## Earlier findings retained

Phase 1 established that segmented cached replay gives the same gradient within tested tolerances as unsegmented cached autodiff, and that detaching prefix state can change gradients while preserving scores. Phase 2's long archived fixture used 7.235 GiB and 4.457 s with native dense checkpointing, versus 5.642 GiB and 25.840 s with the combined replay. The general-purpose memory-efficiency claim is closed. At the Phase 2 measured long point, simpler direct sampler-shaped differentiation took less time when its larger memory footprint fit. Phase 3 asks what the extra computation buys after Adam. [Phase 1 results](../results/README.md) · [Phase 1 backward profile](../backward-profile.md) · [Phase 2 results](../phase2/README.md)

## Reproduce locally

Use the local committed `runs/lfm3-breadth` archive, the installed `LiquidAI/LFM3-1.7B-MLX-bf16` snapshot at `52041852d5b5c59bfe120c075d2744ab97959d91`, and the two existing [isolated environments](../README.md#reproduce-on-apple-silicon). The historical and patched environments use Python 3.12.15, MLX and MLX Metal 0.32.4 and 0.32.5 respectively, and MLX-LM commit `e2b5bbd3bd9d186dea895e60802aa765e70b9d93`. Per-arm JSON records the rest of the package versions, macOS build and device. The engine comes from the archive with all 18 SHA-256 file checks. The LoRA adapters use rank 32 and α=64, training all configured layer linear projections, including attention, feed-forward and convolution projections, with 306 FP32 factors totaling 32,937,472 trainable parameters. The inventory includes starting and ending adapter, optimizer, and trace fingerprints.

Follow the [repository preflight](../../../AGENTS.md) before loading a model. Compare available headroom with the Phase 2 observed direct-cached peak and the process-footprint envelope. Query any active inference service's loaded-model status. The runner captures pressure, swap and oMLX status before each process and uses a 68 GiB physical-footprint guard for that child. It sets a 4 GiB limit on retained free MLX buffers. Each invocation is offline and loads only one model at a time. Results with completed JSON files are reused on reruns. Raw adapter, moment and gradient bundles remain in ignored scratch space and require several gigabytes per group.

```sh
python3 -m research.cachegrad.phase3.inventory
zsh research/cachegrad/phase3/run-stage1.sh low typical high
OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  runs/cachegrad-patched-venv/bin/python -m research.cachegrad.phase3.compare
```

`A.json`, `B.json` and `C.json` record per-turn score drift, gradient time and memory, group guard results and optimizer diagnostics. `policy.json` records the selected scores before and after each update, entropy and exact full-vocabulary KL at selected positions. `summary.json` gives pairwise relative L2, cosine, sign agreement and maximum absolute error per gradient, parameter delta and Adam moment tensor. For `B_vs_C`, `relative_l2` uses C's norm, and `relative_l2_to_first` uses B's norm. `decision.json` applies the locked group-level gates. [Raw measurements](results/)

Timed group comparisons include scoring, backward, fallback checks and gradient accumulation, then time clipping and Adam separately. They exclude model loading, extra comparisons and scratch writes. Sampled physical peaks include the process's instrumentation and should be read alongside allocator peaks, whose samples cover the timed model computation. Individual group costs are single measured runs with different real request shapes. Phase 2 supplies the repeated per-request benchmarks and independent detachment negative controls.
