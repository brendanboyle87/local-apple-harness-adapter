# Backward allocation and direct KV views

This follow-up tests the 1,024-prompt/32-completion BF16 LFM3 fixture from the [shared-KV experiment](slab-experiment.md). It measures prefix restoration and the block VJP separately, then removes explicit prefix padding and measures the same quantities. The practical gate remains 10% below the matched dense checkpoint peak and at most twice its step time. Both stages of backward and all timed methods use the same block schedule, weights, sampler normalization and rank-2 LoRA factors.

## Method

The padded baseline reconstructs each incoming full-attention cache from the valid prefix and zero padding. The direct-view method slices the sealed KV bank to the original recorded cache capacity. Both use the native cache update, with the original offset, state ordering and VJP outputs. The update overwrites each new token slot before attention reads it. Scores must stay identical to the archived one-token sampler. Per-parameter gradients must match unsegmented cached autodiff under the BF16 checks from Phase 1.

The slice can contain future tokens in slots beyond the incoming offset. The instrumented run checks that all unused incoming full-cache slots have exactly zero adjoints and that every block's replayed scores match the original forward pass. This covers ordinary appends and buffer growth on the tested fixture. Native slice updates and the SDPA implementation can still allocate or materialize inputs while running the block VJP.

The three warmed headline repetitions use the original whole-step allocator reset and normal timing. In a separate diagnostic pass, each block records allocator entry, peak, and active bytes at the end of each phase. Prefix time includes constructing and evaluating cache inputs. VJP time includes replay, gradient evaluation, and parameter-gradient accumulation. Both phases synchronize before the readings. The diagnostic adds synchronization and correctness checks and is kept out of the headline timing comparison. Physical allocation attributed to each phase is the rise in allocator peak above that phase's entry. The logical padding counter sums the size of arrays requested from explicit padding across the sweep. [Replay implementation](slabs.py) · [Benchmark runner](benchmarks/run.py)

## Reproduction

Use the isolated MLX 0.32.5 environment and [memory preflight](README.md#reproduce-on-apple-silicon) before each process. The fixture comes from the locally archived LFM3 prompt and Phase 1 completion tokens. The runner checks the prompt hash. The output records the software, model revision, prompt hash, token IDs, and weights.

```sh
cg=runs/cachegrad-patched-venv/bin/python
out=research/cachegrad/results
logs=runs/cachegrad-backward
mkdir -p "$logs"

HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=1 /usr/bin/time -l "$cg" \
  -m research.cachegrad.benchmarks.run lfm3 --backward-profile \
  --fixture "$out/slabs-lfm3-profile.json" --output "$out/backward-lfm3-matched.json" \
  >"$logs/matched.log" 2>&1

HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=0 /usr/bin/time -l "$cg" \
  -m research.cachegrad.benchmarks.run lfm3 --backward-profile --dense-only \
  --fixture "$out/slabs-lfm3-profile.json" --output "$out/backward-lfm3-native-dense.json" \
  >"$logs/native-dense.log" 2>&1
```

## Results

**The peak occurred in the VJP of the 255-token prefill block at input positions [768, 1023).** That phase added **914.6 MiB** above its allocator entry in both runs. Prefix restoration added at most **15.0 MiB** in the padded run and **0 MiB** with direct views. At the peak VJP block itself, the padded prefix phase had no allocator rise above entry. The view reduced the entry to that VJP by 9.0 MiB. The profile attributes the excess to the VJP interval, including replay and gradient accumulation. It does not resolve individual layer or kernel allocations.

| Diagnostic phase | Padded prefix | Direct view |
| --- | ---: | ---: |
| Prefix phase maximum allocator rise above entry | 15.0 MiB | 0 MiB |
| Prefix phase total time across the sweep | 13.1 ms | 2.0 ms |
| Block VJP maximum allocator rise above entry | 914.6 MiB | 914.6 MiB |
| Block VJP total time across the sweep | 1.391 s | 1.386 s |
| Explicit padding output payload across the sweep | 462 MiB | 0 MiB |

The 462 MiB figure is the cumulative logical size of requested padding outputs. It is distinct from either live memory or measured memory traffic. Both runs presented 492 MiB of logical full-cache operands over the sweep. Direct views removed explicit padding and did not add allocation during the measured prefix phase. Native cache updates and the attention VJP can still allocate during replay.

| Method | Peak active MLX allocator memory | Forward + backward |
| --- | ---: | ---: |
| Matched dense layer checkpointing | 3.897 GiB | 0.766 s |
| Native dense layer checkpointing | 4.050 GiB | 0.763 s |
| Unsegmented cached autodiff | 6.026 GiB | 1.313 s |
| Padded shared-KV replay | 4.200 GiB | 1.923 s |
| Direct-view shared-KV replay | 4.191 GiB | 1.912 s |

The table gives medians of three warm repeats. Direct views saved 9.0 MiB and 10.7 ms versus padding. Against matched dense layer checkpointing, they used 7.6% more peak memory and took 2.5× as long. The practical gate was 3.507 GiB and 1.532 s. The direct-view runs matched the recorded sampler scores exactly and the unsegmented cached gradient within \(3.14\times10^{-8}\) relative L2. Every per-parameter check passed. Replayed block scores and unused KV adjoints matched exactly in both diagnostic runs. System swap stayed at 2,033 MiB. [Matched runs and all per-block readings](results/backward-lfm3-matched.json) · [Native dense runs](results/backward-lfm3-native-dense.json)

**Decision.** Stop tuning full-KV storage for this fixture. The measured peak is dominated by block backward, and removing explicit prefix reconstruction does little to move it. For exact one-token scoring, the unsegmented cached path remains the faster choice when its 6.03 GiB peak fits. Keep shared-KV replay as a memory-constrained alternative for workloads where that trade-off matters.
