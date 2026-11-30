# Archive availability and fixture provenance

`runs/lfm3-breadth` contains 50 committed groups and 45 applied updates. Every group retains eight attempt traces, completed steps, and the optimizer safetensors. Across the archive the inventory verifies the exact contiguous completion mask, number of retained turns, and one recorded score for every retained action. The experiment reads the local originals and stores measurements, digests and summaries in this directory. [Inventory and fixture digests](results/inventory.json)

| Input | Available for the selected updates |
| --- | --- |
| Base and adapter weights | BF16 `LiquidAI/LFM3-1.7B-MLX-bf16` revision `52041852d5b5c59bfe120c075d2744ab97959d91`. Pre-update from the latest earlier applied group and post-update from the selected group. Rank 32 with α=64, FP32 trainable LoRA factors. |
| Optimizer | Named Adam first and second moments, step, and FP32 learning rate saved in `training.safetensors`. FP32 one-step writes are compared with the committed post-update record. Constant LR, so no scheduler state is needed. |
| Rollouts | Original traces, including tool context and retained/discarded indicators, exact token IDs and temperatures, sampled-token log probabilities, and loss masks. Tool execution and verifiers do not run in a fixed replay. |
| Rewards and weights | Attempt order, correctness, blocked and total tool calls, effective rewards, advantages and retained masks. Regenerate the sample-SD advantages and per-attempt token denominators and verify against the archive. |
| Randomness | Training seed 1229, task schedule seed 8112030 and group-boundary sampler key. The fixed replay consumes IDs directly. Reproducing the group optimizer update does not establish that collection or tool execution can regenerate its original trajectory today. |
| Software | Engine source files and SHA-256 plan hashes, model revision, archived environment manifest and MLX 0.32.4. Additional replay provenance is in each raw arm result. |

| Fixture | Group | Pre-Adam step | Turns | Completion tokens | Median prompt | Max context | Historical max dense score drift | Correct attempts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low | 7 | 6 | 36 | 4,906 | 2,100.5 | 3,219 | 0.355705 | 3/8 |
| Typical | 21 | 16 | 35 | 4,375 | 2,310 | 3,449 | 0.458286 | 4/8 |
| High | 41 | 36 | 49 | 7,433 | 2,167 | 2,997 | 0.732727 | 8/8 |

The high fixture still has a nonconstant advantage because one attempt earned less tool-efficiency bonus. The prior public group 41 audit reconstructed the same 49 turns before applying Adam. The archived history uses the latest applied adapter and the most recent group state independently, which handles intervening skipped groups. Group 1 instead follows the plan's explicit fresh-Adam initialization. Groups without an applied update have no post-update adapter to compare. [Group 41 gradient audit](../../../results/lfm3-pi-breadth/gradient-audit/README.md) · [Historical engine](../../../results/lfm3-pi-breadth/historical-engine.md)

**A, exactly reproducible** requires a bitwise match of the adapter parameters and all Adam tensors after a fixed group on the historical stack. **B, approximately reproducible** applies if required inputs exist but the historical replay diverges numerically. **C, counterfactual only** applies to changing how the derivative is calculated or comparing a different software stack that cannot reproduce the historical computation. The proposed dense and cached derivatives are both counterfactual comparisons even though they start from the actual historical optimizer moments. See the Stage 1 report for measured classification of the three selected updates.

The separate diagnostic contexts come from eight distinct, nontraining sources in the archived breadth evaluation. The article IDs were also checked for overlap with the 50 training groups. The diagnostics use the first retained request from each trace, with four passed and four failed verifiers. Their tokens were originally generated under an evaluated breadth adapter. All pre and post diagnostic probabilities are recomputed under the corresponding replay weights. These contexts were previously evaluated for the release and remain unsuitable as fresh evaluations of a later online pilot.
