# CacheGrad Phase 2

The question is whether exact sampler-shaped gradients can fit a useful local memory budget on realistic archived requests. Phase 1's dense-checkpointing result and its finding that KV storage did little to move the peak still hold. This phase changes the backward schedule and measures the practical crossover. [Phase 1 results](../results/README.md) · [Phase 1 backward profile](../backward-profile.md)

- [Workload census and fixture selection](workload.md)
- [Decision protocol](protocol.md)
- [Prior art and research scope](prior-art.md)
- [Raw Phase 2 data](results/)
- [Peak memory figure](results/memory.svg) · [Runtime figure](results/runtime.svg)

## Matched experiment

The same BF16 base, archived FP32 LoRA factors, signed token cotangents, temperatures, prompt and completion IDs are used within each archived fixture. The sampler replays those tokens under the original 2,048-token prefill schedule and one-token decode. The dense arms score all input positions at once, project only scored completion rows, and checkpoint each layer plus the output head. Dense native enables MLX's default attention VJP dispatch where supported. Cached arms use the tested SDPA VJP fallback. The old standalone Inkling scorer already checkpointed layers during cached VJPs. The Phase 1 LFM3 shared-KV scorer omitted depth checkpointing, making it a distinct intervention in this experiment.

The new LFM3 method passes each multi-token prefill layer's state into checkpointed replay as explicit inputs and outputs. Each replay owns a temporary cache wrapper. Later decode uses the original one-token path. The intervention keeps time-axis boundaries, masks, state layout, native cache updates and logits normalization. The backward profile uses separate diagnostic passes to keep synchronization overhead out of warmed timing. Cached autodiff is the gradient reference for the sampled computation. Dense scores and gradients have their own drift measurements.

Use the [Phase 1 memory preflight and isolated environments](../README.md#reproduce-on-apple-silicon) before every model command. Reproduction requires the local archived traces and referenced saved adapters. The report includes token-array hashes and score vectors. The offline setting restricts model loading to locally present content. [Adapter digests](results/adapter-manifest.json)

```sh
cg=runs/cachegrad-patched-venv/bin/python
out=research/cachegrad/phase2/results
logs=runs/cachegrad-phase2
mkdir -p "$logs"

python3 -m research.cachegrad.phase2.workload --output "$out/workload.json"
export HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=1

"$cg" -m research.cachegrad.phase2.run pilot --profile --output "$out/pilot.json"
"$cg" -m research.cachegrad.phase2.run short --controls --shape-check --profile --output "$out/short.json"
"$cg" -m research.cachegrad.phase2.run median --shape-check --output "$out/median.json"

"$cg" -m research.cachegrad.phase2.guard --limit-gib 68 --output "$out/upper-guard.json" -- \
  "$cg" -m research.cachegrad.phase2.run upper --shape-check --cache-limit-gib 4 \
  --output "$out/upper.json"

"$cg" -m research.cachegrad.phase2.guard --limit-gib 68 --output "$out/upper-cached-depth-guard.json" -- \
  "$cg" -m research.cachegrad.phase2.run upper --cache-limit-gib 4 \
  --methods unsegmented cached_depth --output "$out/upper-cached-depth.json"

MLX_SDPA_VJP_FALLBACK=0 "$cg" -m research.cachegrad.phase2.run short --native \
  --output "$out/short-native.json"
MLX_SDPA_VJP_FALLBACK=0 "$cg" -m research.cachegrad.phase2.run median --native \
  --output "$out/median-native.json"
MLX_SDPA_VJP_FALLBACK=0 "$cg" -m research.cachegrad.phase2.run upper --native --cache-limit-gib 4 \
  --output "$out/upper-native.json"

"$cg" -m research.cachegrad.phase2.prefix --output "$out/prefix.json"
"$cg" -m research.cachegrad.phase2.operators --output "$out/operators-1.json"
MLX_SDPA_VJP_FALLBACK=0 "$cg" -m research.cachegrad.phase2.operators --output "$out/operators-0.json"
runs/cachegrad-venv/bin/python -m research.cachegrad.phase2.run short --scores-only \
  --output "$out/sampler-0324.json"
python3 -m research.cachegrad.phase2.figures
```

The upper fixture uses a common 4 GiB limit on the allocator's retained free buffers. The guard samples only the research child process's physical footprint and can stop that child as a precaution. Active allocator peak, allocator cache, process footprint, and logical state payload are distinct quantities.

## Measured performance

Medians of two warmed repetitions. Each cell gives active allocator peak in GiB and synchronized forward-plus-backward seconds. The upper arms use the same cache limit, so comparisons are paired within that row. Training-time activation and cache payload fields are separate from process footprint. [Short](results/short.json) · [Median](results/median.json) · [Upper](results/upper.json) · [Native short](results/short-native.json) · [Native median](results/median-native.json) · [Native upper](results/upper-native.json)

| Prompt / completion | Dense checkpoint | Native dense checkpoint | Direct cached | Shared KV replay | Shared KV + layer checkpoint |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,436 / 69 | 4.530 / 1.310 | 4.598 / 1.279 | 11.109 / 3.371 | 9.481 / 4.788 | 4.751 / 5.215 |
| 2,637 / 192 | 5.238 / 2.568 | 5.230 / 2.492 | 22.233 / 8.913 | 11.977 / 12.416 | 5.191 / 13.195 |
| 4,433 / 377 | 7.264 / 4.654 | 7.235 / 4.457 | 46.022 / 19.963 | 12.799 / 24.528 | 5.642 / 25.840 |

The upper combined method reduced peak by 22% relative to matched dense checkpointing and used 5.55× the time. The median was within 1% of dense peak and took 5.14× as long. The short used about 5% more memory and took 3.98× as long. All failed the joint dense screening gate. The upper direct cached arm exceeded the **35.464 GiB** historical update envelope, while both segmented arms fit it. The shared-KV-only arm used about 23% more time than unconstrained direct cached autodiff and the depth variant used about 29% more. The guard sampled at most 51.71 GiB of child physical footprint and never intervened. Swap remained at 2,033 MiB. [Safety measurement](results/upper-guard.json)

## Allocation analysis

At the Phase 1 pilot point, the combined method reduced whole-step peak from 4.191 to 3.757 GiB. In separate diagnostics the 255-token prefill VJP added 915 MiB above entry with ordinary shared-KV, versus 470 MiB with layer rematerialization. At the archived short point, peak occurred at the 1,435-token prefill VJP. The rise above entry fell from 5.802 to 1.072 GiB. Forward capture used the same policy and block schedule. The reduction came from changing which intermediates the backward kept live, while both schedules carried the same boundary state. [Pilot diagnostic](results/pilot.json) · [Rank-32 short diagnostic](results/short.json)

The following operator probes replay a single operator on inputs captured near the Phase 1 prefill peak. They measure peak allocation above the operator's entry with one fixed synthetic hidden-state cotangent. They include incoming cache gradients where applicable and omit the live whole-model backward graph and outgoing cache adjoints. Per-operator values cannot be added to estimate the whole-model peak. [Fallback probes](results/operators-1.json) · [Default-dispatch probes](results/operators-0.json)

| Operator | Forward live rise, fallback | VJP peak rise, fallback | VJP peak rise, default dispatch |
| --- | ---: | ---: | ---: |
| Full attention | 26.8 MiB | 74.5 MiB | 98.7 MiB |
| Sliding attention | 19.5 MiB | 42.6 MiB | 43.6 MiB |
| Short convolution | 23.1 MiB | 34.1 MiB | 34.1 MiB |
| Feed-forward network | 23.7 MiB | 38.2 MiB | 38.2 MiB |

Full attention was the largest isolated sample, and the fallback switch changed full-attention peak in this shape. The convolution and feed-forward probes also showed material workspace. These are allocator interval observations. A 255×1,023×16 BF16 attention matrix alone would have a 7.96 MiB logical payload. One hidden boundary per 24 layers at the 1,435-token prefill would total about 135 MiB, excluding workspaces and returned state. At the upper fixture the depth arm retained about 1,161 MiB of logical cache checkpoints and 131 MiB of live cache adjoints. It returned 126 MiB of FP32 parameter gradients. The one-token projected logits were 0.244 MiB and the prefill was unscored. The recorded block and operator peaks include the working sets of lazy forward replay, backward, and gradient accumulation. The logs cannot assign physical lifetimes to individual primitives inside a composed VJP.

The shared-KV methods schedule one block replay over 4,809 token positions at the upper fixture. The depth method adds 72 scheduled prefill layer visits, covering 106,368 token-layer positions. These are model execution counts, independent of kernel fusion and dead-code elimination. All raw rows retain entry/resident allocator bytes, cache memory after the run, current process footprint, active allocator peak, and synchronized timing.

## Numerical checks

All realistic cached methods reproduced current one-token sampler scores exactly. The shared-KV-only gradients agreed with cached autodiff within \(4.34\times10^{-8}\) relative L2. The depth method's relative L2 errors on short, median and upper were **0.677%, 0.785%, and 0.596%**. Cosine was at least 0.999969, the worst observed individual matrix relative L2 was 1.75%, and every matrix passed the existing gate. Scalar objectives agreed exactly on the identical scores. The small pilot's 1.37% depth gradient difference also passed. These finite-precision effects are measured against same-shape autodiff and are consistent with changed adjoint reduction order under checkpointing. This suite did not isolate a full-model FP32 counterpart for the archived shapes.

At the real short fixture, detaching prompt attention changed the aggregate gradient by **57.5%** and detaching prompt convolution changed it by **7.46%**, with zero score change. The sampled full-block replay scores and unused full-KV adjoints passed at the diagnostic points. The separate FP32 mutation test exercises repeated replay from a saved state and checks the gradient of an embedding used only in the prompt.

Smaller 1,024-token prefill replay changed current selected scores by max **0.0742, 0.1563, and 0.3750 nats** on short, median and upper. The benchmark retains the archived block schedule. The 0.32.5 forced replay also differed from historical stored probabilities by max **0.0781, 0.1563, and 0.1563 nats**. On the identical short fixture, the isolated 0.32.4 replay reproduced the archived scores exactly, supporting a stack-version effect in that case. The reported sampler consistency is for a current online policy with current scoring and sampling on the same stack. Quantization stayed fixed as BF16-base LFM3 with the original FP32 adapter tensors. The Phase 1 4-bit results remain separate. [0.32.4 short replay](results/sampler-0324.json) · [Short and controls](results/short.json) · [Mutation and prefix-gradient test](test_depth.py)

Dense scoring is a different execution shape. The matched dense gradient differed from the cached reference by 5.95–10.58% relative L2 across the archived fixtures. Switching the dense dispatch also changed its token probabilities at fixed weights and shape. For example, the upper dense methods had max drift from the sampler of 0.21875 nats with the fallback and 0.31250 nats with default dispatch. The separate native process did not produce a cross-dispatch parameter-gradient comparison. [Upper matched gradient comparison](results/upper.json) · [Upper native scores](results/upper-native.json)

## Two-continuation shared-prefix proof

The two actual group 41 first-request continuations have 69 and 80 tokens, with an identical 1,436-token prompt and shared pre-update weights. Both signed loss weights use the full archived group and per-attempt denominators. The first scored input token remains in each branch to preserve sampler shape. A shared graph handles the prefix once in forward and backward. Delayed backward materializes one prefix state, differentiates each suffix, sums the hybrid cache adjoints, and replays the prefix for a single VJP. This retains a second prefix forward while avoiding a second prefix backward.

| Execution | Prefill forward / backward calls | Peak active MLX | Total time | Relative L2 |
| --- | ---: | ---: | ---: | ---: |
| Independent cached autodiff | 2 / 2 | 11.506 GiB | 7.244 s | reference |
| Shared single graph | 1 / 1 | 13.132 GiB | 6.616 s | 0.747% |
| Explicit delayed prefix backward | 2 / 1 | 9.746 GiB | 6.839 s | 0.747% |

Both shared modes matched all 149 current sampler scores and the scalar objective exactly. Every trainable tensor passed the existing tolerance, with maximum raw per-matrix relative L2 of 1.51%. The joint graph was 8.7% faster and used 14% more peak memory than independent sequential differentiation. Delayed backward was 5.6% faster and used 15% less peak. Its logical common cache was 32.3 MiB and its FP32 combined adjoints 64.6 MiB. This is one fixed pair under one policy. It validates a schedule from prior art in MLX. Sharing later branches across differing request histories requires independent validation. [Raw prefix proof](results/prefix.json) · [Prior art](prior-art.md)

## Strong cached control and decision

**Redirect CacheGrad toward a sampling-consistent, memory-budgeted scorer. Archive the general-purpose memory-efficiency claim.** No measured configuration met both dense screening targets. The upper fixture established a narrower use case, and an additional paired control showed which part of the design is necessary for it.

| Upper fixture, exact current sampler scores | Peak active MLX | Total time | Fit under 35.464 GiB |
| --- | ---: | ---: | --- |
| Direct cached, paired control run | 46.022 GiB | 20.492 s | Exceeds |
| Direct cached + prefill layer checkpointing | 30.344 GiB | 21.851 s | Fits |
| Shared KV replay | 12.799 GiB | 24.528 s | Fits |
| Shared KV replay + prefill layer checkpointing | 5.642 GiB | 25.840 s | Fits |

Direct cached autodiff with layer checkpointing used **34% less peak memory** and **6.6% more time** than its paired uncheckpointed control. It was the fastest passing cached method inside the measured historical update envelope. It matched sampler scores exactly and had 0.596% overall relative L2 gradient error, with all 306 tensors passing. Segmentation offers an additional option for tighter budgets, with lower peak at greater cost. The simplest matched direct cached path is preferable when enough memory is available. The envelope comes from the archived update, while these are standalone gradient measurements. All methods were individually runnable on this 128 GB Mac under the measured host conditions. [Strong cached control](results/upper-cached-depth.json) · [Guard record](results/upper-cached-depth-guard.json)

The two-continuation result supports a scoped prefix-sharing path where real requests share inputs and execution boundaries. Prefer validating more real pairs and accounting for full-group time before building a trajectory tree. The existing Inkling scorer already rematerializes cached layers and uses a distinct looped stack. This phase found no specific comparable change to justify loading that checkpoint. The Inkling contribution here is the archived workload audit.

The experiment establishes a numerical and runtime trade-off for sampled-token training on these archived fixtures. It leaves RL outcomes, longer tail requests, other policy/checkpoint revisions, and full update memory under concurrent work open. Phase 1's raw artifacts and release files remain intact. The combined test run completed with 37 passed and three skipped for absent optional dependencies. The local experiment processes exited and the existing inference server remained healthy with its original loaded model.
