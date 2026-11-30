# Stage 1 fixed-group comparison

**Decision. Use conventional dense checkpointing for this workload and archive CacheGrad as a validated research prototype.** One of three groups cleared the held-out policy gate. Cached differentiation changed the applied updates by 3.76–6.04%, used 2.51–3.01× the optimizer time of native dense, and did not prevent any group rejection. The preregistered two-group gate did not pass.

The experiment holds the sampled actions and reward labels fixed, runs one optimizer update per arm and evaluates each new adapter with the ordinary one-token sampler. A cache-aware derivative can preserve the path by which a prompt changes later predictions. Even with identical starting weights, applying that derivative can move the adapter differently from dense training. The relevant tests are how much of that difference survives Adam, whether it moves held-out actions in a useful direction, and how expensive the update is.

The historical A arm uses production's dense scoring and validation path on MLX 0.32.4. B uses native dense layer and output-head checkpointing on 0.32.5. C uses sampler-shaped cache differentiation on 0.32.5, with direct layer-checkpointed cached autodiff when it fits the frozen shape bound and shared-KV replay otherwise. All three use the same archived weights, Adam moments, actions, group advantages, and ratio-one derivative. B and C see the same new-stack sampler. Production's replay guard is forward-only. [Locked protocol](protocol.md) · [Objective and acceptance audit](objective.md) · [Archived inputs](archive.md)

The three groups contain 120 requests and 16,714 sampled actions. All 120 requests fit the predeclared C bound and used direct cached autodiff with prefill-layer checkpointing. C preserved the 2,048-token prefill cap, one-token decode, attention state and convolution state. No segment replay was needed for these comparisons. Phase 2 verified this direct checkpointed algorithm against the same sampler-shaped uncheckpointed gradient. Its upper fixture agreed within 0.596% relative L2 and passed the existing per-tensor test. On its short fixture, the separate attention and convolution detachment checks preserved scores while changing gradients by 57.5% and 7.46%, respectively. Those earlier controls distinguish score matching from derivative correctness. [Phase 2 direct control and detachment results](../phase2/README.md#numerical-checks)

## Reconstruction of the original updates

All three groups are class A for fixed-update replay. Under the archived engine and MLX 0.32.4, the 306 adapter tensors and all 614 optimizer tensors matched the historical post-update payloads byte for byte in each group. The optimizer counts include both moment tensors per factor, the step and learning rate. The sampler PRNG key is excluded from the byte comparison because the experiments use fixed action IDs, so the replays consume no generation randomness. The B and C updates remain counterfactual changes to the historical update. [Archive definitions](archive.md) · [Low raw comparison](results/low/summary.json) · [Typical raw comparison](results/typical/summary.json) · [High raw comparison](results/high/summary.json)

## Gradient and Adam differences

| Archived group | Dense–cached gradient relative L2 | Gradient cosine | Dense–cached actual Adam delta relative L2 | Delta cosine | Adam first / second moment relative L2 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 7, low | 8.61% | 0.996400 | 6.04% | 0.998177 | 5.43% / 4.08% |
| 21, typical | 7.47% | 0.997243 | 5.47% | 0.998507 | 5.19% / 1.96% |
| 41, high | 8.56% | 0.996411 | 3.76% | 0.999292 | 3.58% / 0.30% |

The table uses C as the relative L2 denominator. Using B as the denominator for the preregistered materiality test gives 6.04%, 5.46%, and 3.76% update differences. All fall below 10%. Adam retained a measurable difference and attenuated it in each group. All gradient norms were between 0.2675 and 0.6073, so clipping did not activate. Comparing A with B, gradients differed by 1.61–2.07% and updates by 0.62–1.36%. That comparison combines a software upgrade with dense checkpointed execution. Within B versus C, the software is fixed, while execution shape, attention backward dispatch and score normalization remain part of the intervention. The per-tensor data record cosine, coordinate sign agreement, relative L2 and maximum absolute error for every gradient, clipped gradient, parameter delta and Adam moment tensor. [Group 7](results/low/summary.json) · [Group 21](results/typical/summary.json) · [Group 41](results/high/summary.json)

## Acceptance with the historical scores

| Group | A rejected turns | B rejected turns | C rejected turns | Largest C-to-archive score discrepancy, nats |
| --- | ---: | ---: | ---: | ---: |
| 7 | 0 | 4 | 4 | 0.296875 |
| 21 | 0 | 1 | 3 | 0.281250 |
| 41 | 0 | 3 | 5 | 0.500000 |

A accepted all groups. B and C would each abort all three groups on at least one historical-score check. These counts show all failing turns in the forced replay. Sequential production would stop at the first failure. B requested a forward-only guard replay on 41 turns, and its maximum drift against the archive equaled C's on all 41. C also exactly matched direct current-sampler replay on the independently checked request in each group. The old scores came from the 0.32.4 runtime, and the newer sampler itself can differ before differentiation, as Phase 2 showed. This precludes interpreting rejection against old traces as an online acceptance or stability advantage for either B or C. Given same-stack recorded scores, a valid forward replay already gives B a way to pass the guard without changing its derivative. The policy diagnostics use the forced matched updates to isolate the derivative comparison. [Group 7 raw arms](results/low/) · [Group 21 raw arms](results/typical/) · [Group 41 raw arms](results/high/) · [Earlier software comparison](../phase2/results/sampler-0324.json)

## Complete update costs

Values are **A / B / C** in each cell. Group time includes all retained turns, the guard and synchronized gradient accumulation. Clipping and Adam have their own timed interval. Physical footprint was sampled every 0.5 seconds by the workload guard.

| Group | Group gradient and guard, s | Clipping and Adam, ms | Peak active MLX, GiB | Peak sampled process footprint, GiB |
| --- | ---: | ---: | ---: | ---: |
| 7 | 102.83 / 111.61 / 280.20 | 17.31 / 15.64 / 17.34 | 18.895 / 6.103 / 24.644 | 22.961 / 9.144 / 30.907 |
| 21 | 89.11 / 100.85 / 261.14 | 17.71 / 16.36 / 17.22 | 20.078 / 6.322 / 18.539 | 23.751 / 9.180 / 24.495 |
| 41 | 126.38 / 140.78 / 423.76 | 17.41 / 16.17 / 17.26 | 17.795 / 5.963 / 25.680 | 21.904 / 9.194 / 31.882 |

C took 2.51–3.01× as long as B and had 2.93–4.31× its active allocator peak. With the rank-32 adapter, the accumulated FP32 gradients had a 125.65 MiB payload and restored Adam state had a 251.29 MiB payload. These quantities are logical tensor sizes, while the table captures physical allocator and process behavior. All nine replay processes finished within the 68 GiB physical guard. System swap was 1,961.06 MiB in the before/after samples, and the existing oMLX service retained its original single model. The fixture rule favored inexpensive groups within two drift bands, and the selected maximum context was 3,449 tokens, below the archive's 4,729-token p90. These are observed costs for the recorded groups. [Raw measurements and safety records](results/) · [Archive context and cost distribution](../phase2/workload.md)

## Selective cached fallback

Reject the two preregistered max-score-drift rules. The held-back group contained zero requests satisfying both the gradient error and contribution-size thresholds, so its sensitivity could not be estimated. At 0.20 nats the rule routed 13 of 35 requests to cached differentiation, avoiding 62.9% rather than the required 70%. The resulting Adam delta differed by 4.28% from fully cached, and the favorable time estimate saved 37.0%. At 0.50 nats the rule routed none to cached differentiation and missed the 5% delta gate at 5.47%. On the low and high development groups, the 0.20 rule routed 35 requests to catch one consequential request. The 0.50 rule selected one different request and missed that consequential request. The time estimates sum the already measured arm times and exclude any additional scoring or switching cost.

Within groups, Spearman correlations between max drift and request gradient relative L2 were 0.25, 0.10, and 0.20. RMS drift correlations ranged from −0.25 to 0.12 and advantage-weighted drift correlations from −0.21 to 0.06. Prompt length, completion length and absolute advantage likewise showed weak within-group associations. The three groups cannot establish a predictor of eventual update or policy behavior. The raw data keep the associations, false positives, misses and optimizer differences visible. [Low](results/low/summary.json) · [Held-back](results/typical/summary.json) · [High](results/high/summary.json)

## Policy diagnostics under the common sampler

Each group evaluated all four parameter states with the same current sampler-shaped forward. The scorer matched ordinary sampler replay exactly on the independent check in all three groups. The training probes cover 768, 768 and 717 actions, or 15.7%, 17.6%, and 9.6% of the corresponding groups. They use the original full attempt denominators. The independent diagnostic probes contain 256 actions from eight separate evaluation contexts. Positive and negative labels come from the outcome of the archived attempts. Each sign contributes half of the signed held-out average. KL sums the full vocabulary from the starting policy to the updated policy at three probed positions in each context.

| Group | Weighted training diagnostic change, A / B / C | Signed held-out change, A / B / C, nats/token | Held-out change C−B | Mean held-out full KL, B / C | Directional gate |
| --- | ---: | ---: | ---: | ---: | --- |
| 7 | +0.001932 / +0.001881 / +0.001886 | −0.000778 / −0.002697 / +0.001492 | +0.004189 | 0.011532 / 0.010598 | Pass |
| 21 | +0.018142 / +0.018787 / +0.018067 | +0.013063 / +0.010954 / +0.006546 | −0.004408 | 0.007396 / 0.005771 | Fail |
| 41 | +0.000574 / +0.000489 / +0.000538 | +0.005582 / +0.009270 / +0.004123 | −0.005146 | 0.001070 / 0.000734 | Fail |

Compared with B, C moved the mean held-out log probability of successful-attempt actions by +0.00798 nats/token in group 7 and by −0.00776 and −0.00869 in groups 21 and 41. C moved the unsuccessful-attempt actions by −0.00039, +0.00105 and +0.00160 nats/token respectively. C's mean held-out KL was smaller in all three groups, and the signed directional change favored it only in group 7. Mean held-out entropy changed from 0.202 to 0.254 (B) and 0.246 (C) in group 7, from 0.223 to 0.195 and 0.204 in group 21, and from 0.186 to 0.203 and 0.202 in group 41. The raw observations include each selected action, both sign strata, and all KL and entropy probes. [Group 7](results/low/policy.json) · [Group 21](results/typical/policy.json) · [Group 41](results/high/policy.json)

## Stage 1 gate and next research decision

The locked gate required two directional passes or a verified historical-guard benefit in two groups. It recorded **one directional pass, zero guard passes, zero material optimizer changes at 10%**, and no usable adaptive rule. Changes in a fixed group persisted through Adam and reached the policy, but the direction varied and favored dense on two of the three independent diagnostics. The same eight diagnostic contexts are reused across the three starting adapters, and the labels describe whole archived attempts. The study measures one-step behavior in rank-32 BF16 LFM3. Multi-step reward, task completion and learning efficiency remain unmeasured. [Machine-readable decision](results/decision.json) · [Preregistered gates](protocol.md)

The practical recommendation is conventional dense checkpointing for local LFM3 agent training. Keep the validated cached implementation and same-shape checks available as a reference for a workload that independently requires exact sampler-shaped differentiation. Phase 2 established a specialized memory benefit for segmentation relative to less memory-efficient cached methods. These online-learning diagnostics give no reason to pay for the cached derivative in the studied workload. The general-purpose memory-efficiency claim remains archived. No online training was launched.

The unexecuted two-arm pilot would use the current sampler for both arms, eight groups per arm and a fresh source-disjoint evaluation set. Using the archive's 283.28 s median group collection time and the Phase 3 median optimizer times, the training portion would be roughly 53 minutes for B and 75 minutes for C. The proposed matched evaluations would add up to about 32 minutes at the historical evaluation rate, for a planning estimate of **2 hours 40 minutes** total, excluding setup and recovery. The fixed groups were inexpensive relative to the full archive, so actual training could take longer. The gate does not justify spending that time. [Contingent pilot design](pilot-design.md)

The repository tests and both prior CacheGrad correctness suites completed with 37 passed and three skipped. The replay and diagnostic processes exited. The host returned to 94% memory pressure headroom with its original oMLX model still loaded.
