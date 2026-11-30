# Archived workload characterization

The LFM3 census covers the released 30-task breadth run's 50 GRPO groups and 400 attempts. The Inkling census covers the five local TermGrade readiness rehearsal groups and 20 attempts. A request here is an agent turn marked trainable, with recorded completion tokens and without a discard flag. Attempt counts include runs with no retained request. Context is prompt plus completion. Percentiles are nearest observed ranks. The archives contain distinct harnesses and tasks, so these are workload descriptions and the Inkling sample is small. The aggregate JSON reports by-ordinal context, exact prefix counts, and all archived LoRA target names. [Workload script](workload.py) · [Raw aggregate](results/workload.json) · [Released LFM3 provenance](../../../results/lfm3-pi-breadth/README.md)

| Measure | LFM3 median / p90 / max | Inkling median / p90 / max |
| --- | ---: | ---: |
| Retained requests | 2,249 total | 86 total |
| Prompt tokens | 2,721 / 4,388 / 5,943 | 2,963 / 6,481 / 8,074 |
| Completion tokens | 197 / 592 / 1,024 | 69 / 3,046 / 3,072 |
| Prompt + completion | 3,011 / 4,729 / 6,135 | 3,571 / 7,144 / 8,163 |
| Requests per attempt | 5 / 8 / 10 | 4 / 6 / 7 |
| Optimization peak active MLX, GiB | 28.280 / 34.372 / 35.464 | 36.793 / 38.565 / 38.565 |
| Optimization seconds per group | 236 / 339 / 430 | 4,899 / 5,922 / 5,922 |
| Group raw scoring drift, nats | 0.449 / 0.561 / 0.733 | 2.670 / 3.020 / 3.020 |
| Group accepted drift, nats | 0.194 / 0.199 / 0.200 | 0.178 / 0.189 / 0.189 |

The group timing distributions include zero optimization time for LFM3 groups that skipped updates. LFM3 made 45 updates and accumulated 3.15 hours of optimization and 3.93 hours of collection. Inkling made five updates and accumulated 6.72 and 0.75 hours, respectively. These totals exclude other runs and orchestration overhead. The LFM3 rank-32 adapter used 153 linear projections across 24 layers at scale 2.0 with zero dropout. Inkling used a rank-8, scale-1.0 adapter on the loop core's layer-17 attention output projection. Its production cached scorer reported accepted decode blocks from 1 to 32 and was already using checkpointed layers inside its backward pass. [Local prototype audit](../audit.md) · [Inkling cached layer rematerialization](../../../src/apple_harness_adapter/backends/inkling_score.py)

LFM3's median context grew from 1,592 at the first retained request to 3,696 at the fifth and 5,393 at the ninth. Inkling's grew from 2,260 at the first to 7,118 at the fifth. Across same-group LFM3 attempts, all 1,400 paired first prompts were identical. At the second request only 27 of 1,373 were identical. The median shared token prefix then covered 76% of the shorter prompt. Inkling had 30 of 30 identical first-request pairs and three of 30 identical second-request pairs, with a 94% median prefix fraction at the second request. Token identity alone does not establish compatible cache state after a diverging prefill schedule.

Phase 1's repeated LFM3 sweep ended at 1,024/32 with 256-token prefill and six trainable tensors. All three archived Phase 2 prompts exceeded that length. The archived replay uses the full 2,048-token prefill limit, one-token decode and 306 FP32 LoRA tensors on the BF16 checkpoint.

| Fixture | Archived group / attempt / retained turn | Prompt / completion | Role |
| --- | --- | ---: | --- |
| Short | 41 / 01 / 1 | 1,436 / 69 | Common first request and negative controls |
| Median | 41 / 03 / 5 | 2,637 / 192 | Near both archive medians |
| Upper | 23 / 02 / 7 | 4,433 / 377 | Near p90 prompt and p75 completion |
| Prefix partner | 41 / 03 / 1 | 1,436 / 80 | Independent continuation under the same pre-update weights |

Short, median and the prefix partner use group 40's saved adapter. Upper uses group 22's saved adapter. The runner reads the original archives and reports token hashes and numerical scores without copying prompts or adapter files into the research directory. The upper fixture tests a long prompt with a substantial real completion. The joint p90 tail and maximum contexts remain outside the pilot.
