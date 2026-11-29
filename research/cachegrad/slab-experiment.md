# Shared full-attention KV experiment

The question is whether retaining each full-attention K/V token once makes one-token LFM3 backward practical. The test holds the model, LoRA factors, prompt and completion IDs, block schedule, selected-token objective, and sampler normalization fixed. The prior threshold for a practical memory win is at least 10% lower allocator peak with at most 2× the runtime of dense layer checkpointing.

## Design

The full-attention MLX-LM `KVCache` is append-only in this workload. Its final K/V tensors already contain the whole token history in order, so the experiment seals those arrays and addresses each chunk by token range. A saved block boundary records the original offset and capacity for every full-attention tensor. Its floating convolution and rotating-attention tensors are retained as bounded snapshots. During backward the runner reconstructs the prefix portion of a full-attention tensor and pads it to the original allocation shape. Each block, including prefill, runs one VJP with its local loss cotangent and the state cotangent from the next block. Reconstructing ordinary cache shapes and state order makes the derivative use the same model transition as Phase 1. [Implementation](slabs.py) · [Phase 1 audit](audit.md)

The comparison separates scheduling and storage effects. The recursive Phase 1 method trades retained boundaries for midpoint replay. A flat-snapshot control saves each full and bounded boundary, and replays each block once. The shared-KV method uses that same flat schedule. Direct cached autodiff is the derivative reference. Dense layer and output-head checkpointing is the practical baseline, with the native SDPA VJP also measured in a separate process. The two detachment controls in the short runs preserve scores and drop the prompt's attention or convolution gradients. [Benchmark runner](benchmarks/run.py)

The sealed full-attention bank occupies one padded sequence per layer. The bounded checkpoints still scale with the number of blocks, even though each checkpoint has a fixed-window upper bound. Each VJP reconstructs an ordinary contiguous prefix and can copy bytes for padding or the native cache update. The runner counts the logical size of all restored full-attention inputs as a proxy for that traffic. The count does not measure Metal bus transactions or include intermediate allocations. A smaller persistent cache can coexist with a higher allocator peak from workspace.

## Reproduction

Use the isolated MLX 0.32.5 environment and preflight in the [research README](README.md). The short run must pass before running the sweep. Run one process at a time. The previously recorded BF16 completions are forced through the generation interface to use the same fixed tokens. The prompt hashes are checked against Phase 1.

```sh
cg=runs/cachegrad-patched-venv/bin/python
out=research/cachegrad/results
logs=runs/cachegrad-slabs
mkdir -p "$logs"

HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=1 /usr/bin/time -l "$cg" \
  -m research.cachegrad.benchmarks.run lfm3 --slab-experiment \
  --fixture "$out/lfm3-bf16.json" --output "$out/slabs-lfm3-short.json" \
  >"$logs/short.log" 2>&1

HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=1 /usr/bin/time -l "$cg" \
  -m research.cachegrad.benchmarks.run lfm3 --slab-experiment --profile \
  --fixture "$out/lfm3-profile.json" --output "$out/slabs-lfm3-profile.json" \
  >"$logs/profile.log" 2>&1

HF_HUB_OFFLINE=1 MLX_SDPA_VJP_FALLBACK=0 /usr/bin/time -l "$cg" \
  -m research.cachegrad.benchmarks.run lfm3 --slab-experiment --profile --dense-only \
  --fixture "$out/lfm3-profile.json" --output "$out/slabs-lfm3-native-dense.json" \
  >"$logs/native-dense.log" 2>&1
```

## Results

The final implementation matched MLX-LM's recorded one-token scores exactly in all five BF16 cases, including after the 256-token sliding attention window wrapped. The overall relative L2 gradient difference against unsegmented cached autodiff was at most \(3.64\times10^{-8}\). Every trainable tensor passed its Phase 1 tolerance. Both detachment controls failed gradient parity while preserving scores in both short cases. A first version that gave newly written KV its own cotangent preserved scores but reached 3.81% overall gradient error at 65/8, with 4.64% on one convolution factor. The final version uses the original materialized cache input and output order and the native cache-update VJP. The failed prototype is retained as evidence that an algebraically equivalent cache update still needs a numerical check. [Short runs](results/slabs-lfm3-short.json) · [Rejected split-adjoint measurements](results/slabs-lfm3-split-adjoint.json)

Three warm repetitions per row on the M4 Max. Each cell gives the median active MLX allocator peak and synchronized forward-plus-backward time. The recursive, flat, shared-KV and matched dense methods use MLX 0.32.5 with the same SDPA VJP fallback. The native dense row uses the default VJP dispatch where eligible. The fixtures, including the recorded sampler scores, matched the Phase 1 rows exactly. [Matched raw runs](results/slabs-lfm3-profile.json) · [Native dense raw runs](results/slabs-lfm3-native-dense.json) · [Process totals](results/slabs-process.json)

| Prompt / completion | Dense layer checkpoint | Native dense layer checkpoint | Recursive snapshots | Flat snapshots | Shared full KV |
| --- | ---: | ---: | ---: | ---: | ---: |
| 192 / 16 | 3.622 GiB / 0.190 s | 3.638 GiB / 0.189 s | 3.506 GiB / 1.166 s | 3.499 GiB / 0.757 s | 3.499 GiB / 0.761 s |
| 384 / 24 | 3.712 GiB / 0.335 s | 3.728 GiB / 0.337 s | 3.642 GiB / 2.041 s | 3.628 GiB / 1.223 s | 3.627 GiB / 1.230 s |
| 1,024 / 32 | 3.897 GiB / 0.767 s | 4.050 GiB / 0.762 s | 4.223 GiB / 3.411 s | 4.194 GiB / 1.916 s | 4.200 GiB / 1.924 s |

- **Storage.** At 1,024/32, the flat schedule retained 597.6 MiB of checkpoint payload. The shared-KV schedule retained 120.6 MiB, including a 15.0 MiB full-attention bank and 105.6 MiB of bounded snapshots. Active allocator memory after forward fell by 476.9 MiB. Step peak stayed within 0.2% of the flat control. This implementation rebuilt 492 MiB of padded full-KV inputs over the reverse sweep, counted by logical array sizes. At each shorter point, the persistent checkpoint payload also fell with little change in allocator peak.
- **Scheduling.** At 1,024/32, both flat schedules reduced replayed token positions from 5,220 to 1,055. The shared-KV step ran 44% faster than recursive replay. The ordinary flat control was within 0.5% of shared KV runtime at that point, so removing midpoint replay accounts for the measured speedup.
- **Practical comparison.** At 1,024/32, shared KV was 7.8% above the matched dense peak and 3.7% above the native dense peak. It took about 2.5× as long as either dense baseline. The smaller cases were 2.3–3.4% below the matched dense allocator peak and 3.7–4.0× slower. No point met the practical threshold. System swap remained at 2,033 MiB throughout the recorded sweeps.

**Decision.** Keep the shared-KV implementation as a correctness and storage baseline. It removes duplicate saved full-attention prefixes and the flat schedule reduces replay time, but the saved bytes did not translate into lower peak than dense checkpointing at the longest point. Further peak reductions would require addressing the live backward workspace or avoiding repeated prefix reconstruction while preserving native score and gradient parity. This result does not justify production integration. [Follow-up backward profile](backward-profile.md)
