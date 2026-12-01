# LFM3 + Pi replication handoff

Read the repository’s operating instructions before training. The opt-in LFM3 checkpointed scorer has unit coverage. A fresh SmolDataEnvs holdout, end-to-end memory and timing measurements, and an independent training repeat are still pending. [Operating instructions](../AGENTS.md)

## Starting evidence

The released 30-task Pi adapter passed 100/150 tasks, base passed 72/150, and the published Harness Hub Pi adapter passed 100/150. Removing three tasks with training input overlap gave 97/147 for the local adapter and 72/147 for base. Each arm had one stochastic attempt per task. The 30-task arm ran later than the reference arms. Those results justify a fresh comparison with interleaved arms. [Release audit](../results/lfm3-pi-breadth/README.md) · [Efficiency results](../results/lfm3-pi-breadth/efficiency.md)

The research branch reconstructed three historical updates byte for byte. Its conventional dense checkpointed scorer used 5.96–6.32 GiB of peak active MLX memory during those updates, versus 17.80–20.08 GiB for the historical path. The comparison also changed MLX from 0.32.4 to 0.32.5. Sampler-shaped cached differentiation took 2.51–3.01× the checkpointed dense optimizer time and met its directional policy criterion in only one of three groups. Use the **dense arm B** as the implementation reference. [Phase 3 report at the reviewed revision](https://github.com/brendanboyle87/local-apple-harness-adapter/blob/8569f98/research/cachegrad/phase3/report.md)

Start from the normal checkout. At review, `main` was `297c7e0`, `research/cachegrad` was `8569f98`, and `investigations/` contained existing untracked work. Inspect research files with `git show`. The old `HANDOFF.local.md` describes a separate Inkling run. The following read-only checks run from the repository root without loading a model.

```sh
git status --short --branch
git show 8569f98:research/cachegrad/phase3/report.md
PYTHONPATH=src .venv/bin/python results/lfm3-pi-breadth/analyze.py --check --audit-runs runs
```

## 1. Evaluate the released weights on a fresh holdout

1. Select candidates from the pinned SmolDataEnvs revision before observing scores. Reuse the historical eligibility rules for easy and medium tasks, source caps, file count, and input size. Exclude sources, task IDs, and input SHA-256 values already used in local training, screening, or evaluation. Include prior research probes in the exclusion inventory. The historical selector in `runs/lfm3-150/prepare.py` and the overlap check in [analyze.py](../results/lfm3-pi-breadth/analyze.py) are starting points. The example preparer’s `--split heldout` reads the original 150 tasks. Give the new selection its own manifest and output directory.
2. Freeze the eligible sample, selection seed, ordered task and source IDs, input hashes, harness and image versions, rollout limits, evaluation seeds, and arm order. A proposed target is 150 fresh tasks with two matched sampling seeds per task. If the eligible pool is smaller, record the shortfall and freeze the actual count. Keep all seed repeats paired within task and source for analysis.
3. Evaluate base LFM3-1.7B BF16, the released 30-task adapter, and the published Harness Hub adapter under Pi. The local weights are in `runs/lfm3-breadth/training/group-0050/adapter/` and `runs/lfm3-150/published-adapter/`. Verify both against [provenance.json](../results/lfm3-pi-breadth/provenance.json). Match the historical settings, including temperature 0.8, low effort, 6,144 context tokens, 1,024 output tokens per request, ten turns, and SafeAgents enforcement. Rotate arm order across tasks and seeds. The [example evaluator](../examples/smoldataenvs/run.py) supports two arms and one seed per task. The archived `runs/lfm3-150/worker.py` provides a three-arm reference. Give every task, seed, and arm a distinct measurement path so resume cannot reuse another seed’s result.
4. Save per-attempt records and report paired pass-rate differences with source-clustered intervals, unique wins and losses, and pass counts by seed. Also report missing versus wrong submissions, logical tokens per success including failed attempts, and elapsed time. Keep this protocol frozen for stage 3. Use separate development tasks for any future experiments with output or context limits. [Telemetry definitions](evaluation-telemetry.md)

## 2. Validate dense gradient checkpointing before retraining

Use `apple-harness --backend lfm3 harbor --gradient-checkpointing` to opt in to the dense layer and output-head checkpointing from research arm B. The runner records the flag in its resumable configuration. Unit tests compare sampled-token scores and gradients with the ordinary dense scorer for tied and untied output weights. The full-run comparisons below also cover rollout weighting, clipping, Adam state, and the forward replay guard. [LFM3 backend](../src/apple_harness_adapter/backends/lfm3.py) · [Group update](../src/apple_harness_adapter/grpo.py) · [Score and gradient tests](../tests/test_lfm3_backend.py)

Compare the current and proposed dense paths on **one pinned MLX stack** with identical pre-update adapters, Adam moments, token IDs, rewards, and limits. Start with archived breadth groups 7, 21, and 41. Add a long request from the archive because the three groups topped out at 3,449 context tokens, below the archive’s 4,729-token 90th percentile. Predeclare numerical tolerances and the acceptable time trade-off before inspecting results. Compare token scores, replay decisions, gradients, actual Adam deltas, peak active MLX memory, process footprint, and optimizer wall time. An upgrade that changes sampler scores needs its own comparison.

Then run a short online pilot through the regular Harbor CLI, including an applied update and a resume from a committed group. Record collection and optimization peaks separately, along with total wall time. Use the checkpointed path for stage 3 if it meets the numerical checks, preserves guard and resume behavior, and delivers the expected memory benefit at an acceptable cost. If it fails, document the failure and use the established dense path for the independent replication. The three archived update peaks alone cannot size an end-to-end training machine.

## 3. Repeat the 30-task recipe with independent training randomness

Freeze new warmup and main training seeds before launch. For a full-recipe repeat, start from the pinned base, run the three eight-attempt warmup groups, then initialize main training from the new warmup adapter with fresh Adam. Use the frozen 30-task breadth schedule for 50 groups of eight attempts. Keep rank 32, learning rate `1e-5`, the task order, reward, and rollout budgets aligned with the release. The historical example runner hardcodes seeds 81 and 1229. Pass explicit new seeds through the underlying CLI or add seed overrides to the runner and record their resolved values. [Training recipe](../examples/smoldataenvs/README.md) · [Historical configuration](../results/lfm3-pi-breadth/provenance.json)

Evaluate the last committed adapter from that schedule on stage 1’s frozen task and seed pairs. Report its paired results against base and the released adapter, the scoring path used, skipped and applied updates, runtime, and peak memory. If the evaluation stack or task images changed, rerun the reference arms under matching conditions. One new training seed adds a second run and still leaves substantial uncertainty about run-to-run variation.

## Operating the runs

Follow the [memory preflight and resume instructions](../AGENTS.md) before each model workload. Run one model workload at a time. The historical full training peak was 35.464 GiB in MLX, plus macOS and Docker overhead. Check loaded-model status through active inference servers. For detached runs, persist the command, configuration, logs, intermediate results, and exit status under a fresh `runs/` directory and use process-exit notification when available. On interruption, verify the old worker has exited and identify the last committed group from its metrics and state before resuming. At completion, verify process exit and release of this run’s model weights.
