# Phase 1 results

**Decision. Keep CacheGrad as a research baseline. Defer production integration and a full RL run.** The segmented backward passed independent checks and reliably reproduced the one-token LFM3 sampler's scores. Layer checkpointing used less memory at the largest LFM3 point, and the one-token replay was substantially slower throughout the repeated sweep. Tiny-transformer memory savings are real for the tested configurations and did not carry over to the pretrained-model configuration.

## Correctness

- **Synthetic state.** Eight FP32 configurations crossed lengths 3–65 and segment sizes 1–8. An independent scalar NumPy evaluator computed FP64 forward sensitivities, verified by central differences with step \(10^{-5}\). MLX's unsegmented and segmented gradients agreed with the independent oracle. The segmented maximum absolute error over all parameters and cases was \(1.51\times10^{-6}\). Detaching the boundaries preserved scores and erased the prefix-only parameter gradient in all seven multi-block cases. The suite also detected a deliberately mutating alias. [Raw synthetic results](state.json)
- **Tiny Llama.** Dense checkpointing matched dense backward. Segmentation matched ordinary autodiff on the same cached shapes, with at most \(5.73\times10^{-8}\) overall relative L2 error across the two tiny architectures. The prefix-only embedding row had an L2 norm of 3.48–3.56 in the three short cases. Its gradient disappeared under detachment and matched under segmentation with at most \(6.42\times10^{-8}\) relative error. The MLX-LM cache test also exercised rotating-index restoration, batched integer metadata exclusion from the VJP, and isolation of mutating array wrappers. [Tiny results](tiny.json) · [Fused-eligible heads](tiny-fused.json)
- **LFM3-1.7B.** The six FP32 LoRA factors passed per-parameter checks in the short BF16-base, FP32-base and 4-bit-base runs. The largest observed overall relative L2 error across the short sampler-normalized runs was \(5.35\times10^{-8}\). In the 65/8 BF16-base case, detaching attention state only at the prompt boundary changed the aggregate gradient by 124% relative L2. Detaching convolution state only changed it by 38%, including 42–45% on the two convolution LoRA factors. Both controls preserved the observed scores. The tested BF16 sweep crossed the 256-token sliding window and passed the same-shape gradient checks at every measured length. [MLX 0.32.4 BF16](lfm3-bf16.json) · [MLX 0.32.5 BF16](lfm3-bf16-patched.json) · [FP32](lfm3-fp32-patched.json) · [4-bit](lfm3-int4-patched.json) · [LFM3 sweep](lfm3-profile.json)

The FP32 synthetic checks combine a small absolute floor with relative error for reduction order and conditioning. The model checks apply a per-tensor L2 bound of absolute floor plus relative tolerance times reference norm. Score tolerances come first. Tiny FP32 allows \(8\times10^{-6}\) in score and gradient tolerance \(2\times10^{-6}+4\times10^{-4}\lVert g\rVert_2\). LFM3 FP32 uses \(2\times10^{-5}\) and \(2\times10^{-6}+2\times10^{-3}\lVert g\rVert_2\) for the deeper 24-layer reduction. The BF16 path requires equal scores at matched execution shape and uses \(2\times10^{-6}+0.02\lVert g\rVert_2\) for the gradient, allowing a few BF16 roundoff units per tensor and accumulation effects. The observed segmented errors were far below these bounds. They validate the implemented gradient composition for the tested MLX kernels. An independent pretrained-model kernel oracle was outside this phase.

## Sampling, precision and quantization

Short LFM3 cases use the same prompt and completion IDs across software and precision arms. BF16 initial scores were recorded from MLX-LM generation. The other arms forced those completion tokens through the same generation interface and measured the scores assigned by each arm. The model used a nonzero rank-2 LoRA on the first convolution input projection and the first full-attention K and V projections. No optimizer update was applied. The FP32 arm casts the downloaded BF16 weights, so it measures compute precision on the same starting weights.

| Comparison on fixed tokens with MLX 0.32.5 fallback | 17 prompt / 5 completion | 65 prompt / 8 completion |
| --- | ---: | ---: |
| BF16 dense vs one-token cache, both sampler normalization, max score difference | 0.01758 nats | 0.05859 nats |
| BF16 cached FP32 normalization vs cached sampler normalization, max score difference | 0.00091 nats | 0.00097 nats |
| BF16 cached normalization change, relative L2 gradient difference | 5.94% | 1.90% |
| BF16 dense vs cached at sampler normalization, relative L2 gradient difference | 24.96% | 10.45% |
| FP32 dense vs cached at sampler normalization, max score difference | \(4.02\times10^{-6}\) nats | \(3.38\times10^{-5}\) nats |
| FP32 dense vs cached at sampler normalization, relative L2 gradient difference | \(1.25\times10^{-5}\) | \(4.53\times10^{-5}\) |
| 4-bit-base vs BF16-base assigned score, both one-token sampler normalization | 0.13965 nats | 5.56641 nats |

Sampler normalization performs subtraction and temperature scaling in the logits' dtype as generation does. The FP32 normalization arm casts before scaling and normalizes once. Changing only the normalization altered gradients even on the same cached shape. The quantized arm converted eligible frozen weights to affine 4-bit, group size 64, keeping floating KV and convolution state and FP32 LoRA. That arm had a large probability change versus BF16 on these fixed tokens while retaining within-arm segmentation parity. Packed KV, other quantization schemes, and complete policy distribution equivalence remain open.

One-token segmented and unsegmented scores matched the recorded sampler on every BF16 LFM3 sweep point. With eight-token decode at 1,024/32, segmented and unsegmented scores and gradients still matched each other, while sampler drift reached 0.0410 nats, equal to the dense max drift for that case. A wider block improved runtime and discarded the measured sampler consistency benefit. H3 is supported for one-token BF16 scoring on these fixtures. The FP32 shape difference on the smaller fixture is within the pilot's small-noise band.

## Memory and runtime

Medians of three warmed repetitions on the same Mac. Peak is total active MLX allocator memory. Time is synchronized forward plus backward, with no optimizer update. Both LFM3 methods in the matched columns use the same SDPA VJP fallback setting and sampler normalization. The separate native dense comparison enables native SDPA VJP where MLX supports it.

| LFM3 BF16 prompt / completion | Decode block | Dense checkpointed peak / time | Native dense checkpointed peak / time | Segmented peak / time | Matched peak change / time ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 192 / 16 | 1 | 3.622 GiB / 0.190 s | 3.638 GiB / 0.189 s | 3.506 GiB / 1.158 s | −3.2% / 6.1× |
| 384 / 24 | 1 | 3.712 GiB / 0.336 s | 3.728 GiB / 0.336 s | 3.642 GiB / 2.026 s | −1.9% / 6.0× |
| 1,024 / 32 | 1 | 3.897 GiB / 0.766 s | 4.050 GiB / 0.762 s | 4.224 GiB / 3.393 s | +8.4% / 4.4× |
| 1,024 / 32 | 8 | 3.897 GiB / 0.766 s | 4.050 GiB / 0.762 s | 4.188 GiB / 1.432 s | +7.5% / 1.9× |

The first two LFM3 points are below the predeclared 5% total-memory difference threshold. At 1,024/32, segmentation used less memory than the same-shape unsegmented cached reference, 4.224 versus 6.027 GiB, and more than either checkpointed dense baseline. The native SDPA VJP on MLX 0.32.5 rejected one-token cached scoring at 17/5. The repeatable fallback enables the cache derivative in this experiment and can change attention memory and runtime. [Matched raw runs](lfm3-profile.json) · [Native dense runs](lfm3-profile-native-dense.json) · [Native cached error](native-cached-error.txt)

The 1,024/32 one-token method had about 3.22 GiB of resident MLX buffers, 89.0 MiB of logical saved checkpoints, 106.8 MiB of tracked cache plus checkpoints, and 35.6 MiB of live incoming/outgoing state adjoints. The same counters at 192/16 were 23.2, 29.0, and 11.6 MiB while peak checkpoint count moved only from five to six by 1,024/32. The returned LoRA gradient was about 0.102 MiB. The largest logit tensor was 0.244 MiB per one-token replay compared with 7.8125 MiB for the dense head at 1,024/32. One-token replay recomputed 5,220 token positions over the 1,055-position input, counting midpoint replay and VJP forwards. With block eight it recomputed 3,134. The process peak footprint was 7.00 GiB for the fallback sweep. System swap remained at 2,033 MiB. The allocator peak, model-state estimates and process footprint measure different quantities. [Raw accounting](lfm3-profile.json) · [Process totals](process.json)

A separate allocator probe used four actual MLX-LM growing KV caches and held the final state in both arms. Retaining three evenly spaced earlier snapshots added 24 MiB of active allocation at 2,048 tokens and 48 MiB at 4,096 tokens, with the same number of retained boundaries. The probe also checked that stored values survived later slice updates. The 1,024-token point showed 4.5 MiB of additional active allocation versus a 12 MiB summed payload, consistent with possible storage reuse or live temporary differences. Snapshot counts and logical payload alone are insufficient to infer physical bytes. [Allocator probe](cache-bytes.json)

The 16-wide heads in the first tiny model are outside MLX 0.32.4's fused SDPA head dimensions. A separate FP32 model with 64-wide heads enabled the stronger dense baseline. Segmentation still reduced total allocator peak for all three repeated lengths in that model, at significant cost. The largest saving in the first tiny model, 91%, reflects its particular attention path and should not be used as the LFM3 estimate. [MLX 0.32.4 attention dispatch](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/metal/scaled_dot_product_attention.cpp#L941-L1003) · [Fused-eligible raw runs](tiny-fused.json)

| Tiny FP32 with 64-wide heads | Dense checkpointed peak / time | Segmented peak / time | Peak change / time ratio |
| --- | ---: | ---: | ---: |
| 256 / 64 | 39.5 MiB / 2.90 ms | 18.8 MiB / 26.06 ms | −52.4% / 9.0× |
| 1,024 / 128 | 175.5 MiB / 5.65 ms | 40.3 MiB / 40.67 ms | −77.0% / 7.2× |
| 2,048 / 256 | 273.4 MiB / 9.22 ms | 73.4 MiB / 43.45 ms | −73.2% / 4.7× |

## Next phase

H1 passed for the tested scopes. H2 has evidence in the tiny models and lacks a practical LFM3 result in the repeated range. The short 4-bit initial result was mixed and lacked repeated measurements. H3 passed for the same-shape one-token BF16 comparison, including beyond one sliding window. H4 did not meet the pilot threshold on any repeated point. The schedule is too expensive for general adoption on this evidence.

A narrowly scoped follow-up is justified if sampler alignment matters to a concrete workload. Implement a byte-accounted state store in the research area using one immutable full-KV slab per chunk and bounded convolution/window snapshots. Use Palingenesis as the algorithmic baseline and the current unsegmented scorer for semantic checks. Measure how much that change reduces copies and replay before testing shared-prefix gradient accumulation across two fixed continuations. Use the same LFM3 points, both dense baselines and both detachment controls as regression gates. The 1,024/32 point gives a direct stop condition if the design cannot preserve one-token scores and improve the allocator peak or measured replay cost. Inkling and larger workloads can wait for that gate. [Follow-up experiment](../slab-experiment.md)
