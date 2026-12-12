# Inkling 2 Mini Pi training on Apple Silicon

`apple-harness --backend inkling-pi harbor` collects and scores at one fixed set of weights on the Mac. Its defaults select the pinned affine 4-bit model, two Pi attempts, rank-32 LoRA on Q/K/V/O in 24 physical layers, temperature 1, high effort, 16,384 tokens of context, 4,096 output tokens and 50 turns. The success reward includes tool and token efficiency. Blocked calls receive zero. The training recipe uses synchronous AdamW at `2e-5` and LoRA scale 2. [Published recipe](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/index.html)

## Current accuracy and speed benchmark

**73m 14s** is the measured live training baseline for Inkling 2 Mini 4-bit + Pi on a 128 GiB M4 Max. On December 4, 2026, one rank-32 group on `tasksmith-74f059424102` collected two fresh rollouts in **12m 40s** and optimized in **60m 34s**. The 4,394.28-second group time includes checkpointing. This is one optimizer update on one task. A full training campaign has no measured duration here. [Live pilot receipt](../../results/inkling-pi/live-decode-pilot.json)

The scorer used deterministic expert reductions, prompt checkpoint reuse, and sampler decode capture. All 13,436 token log probabilities across 37 turns matched corrected independent one-token replay. The saved AdamW state and adapter weights were byte-identical. Peak process memory was 57.94 GiB. [Validation checks and checkpoint hashes](../../results/inkling-pi/live-decode-pilot.json)

The earlier **89m 03s** was a measured live group with 13,851 tokens. Replaying those saved rollouts with prompt reuse and decode capture took 56m 47s to optimize and **projected to 69m 29s** with collection, capture overhead, and checkpointing included. The live baseline remains 25m 14s above the 48-minute target. [Saved-replay benchmark](../../results/inkling-pi/exact-replay-benchmark.json)

The **49m 53s** historical pilot is numerically invalid. Its first live update differed from independent replay by 13.08% relative L2. Fixed-order expert reductions addressed a separate source of variability. Even with those reductions, merging prompt cotangents before a BF16 pullback changed the long-context weighted gradient by 0.6984% and the first AdamW update by 4.7805%. The predeclared limits were 0.5% and 2%. [Rejected pilot](../../results/inkling-pi/pilot.json)

On December 11, the production implementation at `22cee85` replayed the same two archived rollouts on the full model. All 13,436 sampler, reconstructed-cache forward and independent replay scores matched exactly. The arms produced byte-identical files for all 192 pre-clipping weighted gradient tensors, LoRA weights and AdamW state. The latter two files also matched the December 4 checkpoint. Capture used 136 prompt checkpoint hits. The audited frozen processes took 79m 43s (58.74 GiB peak) for capture and 86m 17s (52.87 GiB) for independent replay. These durations include model loading and numerical checks. [Production frozen-replay receipt](../../results/inkling-pi/production-frozen-replay.json)

## Production scorer

1. MLX-LM samples normally with the reference Inkling operations. The sampler reuses an identical full 2,048-token prompt prefix while weights are fixed. It records the cache change for each returned completion token and discards the final speculative lookahead. Stop tokens are included. Per-turn journals are keyed by the entire prompt, completion, behavior scores and temperature.
2. The journal stores full and rotating attention KV edits, overwritten rows, offsets, sliding-window trims and convolution state. BF16 storage uses contiguous C-order uint16 bit patterns. The final cache plus the reversed edits reconstruct each one-token input state. The scorer verifies file digests, the captured sampler probability of every selected token and the reconstructed prompt boundary. The frozen replay also computes each token probability from its reconstructed cache with an ordinary forward call.
3. Full prompt chunks can reuse evaluated decoder checkpoint **outputs** keyed by the complete prefix. An 8 GiB group-local budget bounds these outputs. The scorer still applies the original checkpoint VJP with each turn's own cotangent to each visit, including repeated visits to the same physical layer. Expert dispatch uses fixed slot order and FP32 fan-out sums in the sorted gather and unsorted quantized gate/up pullbacks. Forward quantization and routing are unchanged from the pilot.
4. Each turn accumulates parameter contributions in reverse segment order in FP32. GRPO then multiplies its gradient by `1 / (attempts * rollout_completion_tokens)` and adds turns in rollout order. The sample-standardized reward advantage enters each completion-token VJP. Global norm clipping at 1 precedes a single bias-corrected AdamW update (betas 0.9/0.999, epsilon 1e-8, zero weight decay). Tied rewards commit the sampling key and skip the update.

The live pilot used the December 4 working tree of the adapter and the exact-replay research from lab commit `6f03b1f40b91bff693d44f1a3bc1900ee7838a09`. The pilot's source manifest identifies the actual capture writer, checkpoint-output reuse, deterministic experts, journal and scorer by SHA-256. The first live attempt exposed strided NumPy serialization. The accepted v2 writer copied contiguous bytes. Production retains that representation and adds journal version 4 with content hashes and the sampler log probabilities. Subsequent rematerialization, expert-activation and synchronization experiments are outside this scorer. [Pilot source and saved-input digests](../../results/inkling-pi/live-decode-inputs.json) · [Archived supervisor source](../../results/inkling-pi/live-pilot-supervisor.py.txt)

Long prompt pullbacks, one-token completion pullbacks and cache restoration dominate the historical profile. The 15 long prompts and two longest completions accounted for 70.7% of the combined saved-replay backward/restore time. The December 11 capture diagnostic includes an additional forward score check at each reconstructed token. [Saved-replay evidence](../../results/inkling-pi/exact-replay-benchmark.json)

## Install and run

Use Python 3.12, Apple Silicon, Metal and Docker for Harbor. The locked environment provides MLX and mlx-metal 0.32.4, MLX-LM `de9a97b3080b56a8f8de5846c0562c7a84ffba85` (0.32.3.dev30+gde9a97b30), NumPy 2.5.5, safetensors 0.8.0, Transformers 5.24.1, tokenizers 0.23.3 and Harbor 0.25.0. The prepared offline image pins Pi 1.5.2. The base is `mlx-community/Inkling-2-Mini-4bit` at `9c0e2960609ba7cb40daf92c6f7bf8ed56e1dd62`. The backend verifies the runtime, Git provenance, snapshot revision and model configuration, and sets the free Metal buffer cache limit to 4 GiB. [Runtime contract](../../src/apple_harness_adapter/backends/inkling_runtime.py)

```sh
export UV_PROJECT_ENVIRONMENT="$PWD/runs/inkling-runtime/.venv"
uv sync --locked --python 3.12 --extra inkling --extra harbor
uv run --no-sync python examples/inkling-pi/prepare.py \
  tasksmith-74f059424102 runs/inkling-upstream-tasks

task=runs/inkling-upstream-tasks/tasksmith-74f059424102
uv run --no-sync apple-harness --backend inkling-pi harbor \
  --task "$task" --output runs/inkling-corrected --steps 1
uv run --no-sync apple-harness --backend inkling-pi harbor \
  --task "$task" --output runs/inkling-corrected --steps 2 --resume
```

Before **each** model process, run `memory_pressure -Q`, inspect active trainers and query local servers for loaded weights. Use the 57.94 GiB measured live process peak plus headroom for macOS and Docker. The historical scored journals accounted for 58,443,084,912 bytes (54.43 GiB) of disk reads for this group. Allow additional disk space for unscored requests, temporary writes and preserved interruptions. Verify process exit and released models afterward. [Mac preflight](../../AGENTS.md)

For a bounded session, the launcher uses the same module and defaults. It holds a session lock, waits for its worker's exit, signals its owned worker before the deadline and records the command, time, stop reason and group counts beside the run. It supports ten recorded sessions of up to eight hours. A late start with `--night-start-hour 22` keeps the original window deadline. Reissue with the same output and task order to continue.

```sh
uv run --no-sync python examples/inkling-pi/night.py \
  --output runs/inkling-corrected-night --task "$task" --groups 100 --night-start-hour 22
```

## Checkpoints and interruption

The run config identifies the scorer (`inkling-pi.decode-capture`, version 2), runtime, GPU architecture, macOS and Python versions, model, numerical settings, adapter initialization, task digests, schedule and run ID. A group identity binds its number to the fixed config. Only the target group count can change on resume. A compatible committed adapter can initialize a fresh optimizer with `--adapter`. Historical shared-backward and unidentified pre-contract training runs require a fresh output directory and base initialization.

- An atomic `metrics.json` rename commits each group after the adapter, AdamW state and sampling key have been written. The receipt includes SHA-256 hashes of the state and, for an update, all three adapter files. Resume checks the committed sequence, hashes, optimizer step, tensor names, shapes, types and sampling key.
- A completed collection has an atomic checksummed `collected.json` with exact turns, capture-manifest hashes, post-collection RNG and group identity. An interrupted sandbox or sampler lookahead has no resumable boundary. The next invocation preserves the unfinished group in `interrupted/` and recollects from the last committed weights and RNG. A live external verifier or harness must itself be reproducible to obtain identical new rollouts.
- If the collection is complete, resume verifies every required capture. Missing or damaged capture data triggers whole-group recollection. An atomic scoring snapshot binds each completed turn cursor and FP32 weighted gradient to the collection hash. Resume validates that snapshot, restores capture counters and uses the original parameter iteration order. The next turn reconstructs prompt primals as needed. Incompatible config, lineage or scoring snapshots raise an error before a new group update.
- After an interruption during the optimizer or checkpoint write, disk state through the last `metrics.json` is authoritative. The next invocation restores that state and applies the pending group once. Always confirm the previous trainer exited before resuming.

## Reproduce numerical validation

The lightweight suite uses synthetic weights, real MLX-LM looped decoder layers, quantized experts, independent one-token scores, growing and wrapping caches, and interrupted commits. Run from the repository root.

```sh
uv run --no-sync python -m pytest -q
```

On the original Mac the archive below holds the December 4 live run. The audit only reads hashes, receipts and frozen traces. Each model replay needs a fresh output, the pinned snapshot and a memory preflight. Run the arms sequentially. The historic reference optimizer took about 86 minutes and peaked at 52.84 GiB. For the audited capture replay, budget its measured 58.74 GiB process peak plus macOS headroom and journal storage.

```sh
archive=runs/inkling-live-capture-pilot-20261204-v2/live
uv run --no-sync python examples/inkling-pi/replay.py --source "$archive" --arm audit

HF_HUB_OFFLINE=1 uv run --no-sync python examples/inkling-pi/replay.py \
  --source "$archive" --arm capture --output runs/inkling-verify-capture
# After exit and a new memory preflight
HF_HUB_OFFLINE=1 uv run --no-sync python examples/inkling-pi/replay.py \
  --source "$archive" --arm independent --output runs/inkling-verify-independent
cmp runs/inkling-verify-capture/weighted-gradients.safetensors \
    runs/inkling-verify-independent/weighted-gradients.safetensors
```

The replay checks the frozen inputs and starting checkpoint against their recorded digests before loading weights. Capture forces only the saved token choices through the production sampler. It compares both sampler probabilities and an ordinary forward from every rewound cache to the archived probabilities exactly. MLX can return a different primal while computing a VJP on this full model. Both arms use the same native pullback for gradients. Independent replay computes every token score using its own forward pass and fresh one-token journal. Acceptance requires 37 turns, 13,436 tokens, zero drift, full capture coverage, prompt checkpoint hits, exact rewards, loss, gradient norm, byte-identical pre-clipping weighted group gradients across arms and matching adapter and optimizer file hashes. The diagnostic supplies the archived post-collection RNG for the historical file comparison. The interruption tests exercise actual RNG advancement and restoration. Each arm exits nonzero on a mismatch. The historical archive is optional for installation, synthetic tests and training.

## Export to oMLX

Export a committed training adapter using the pinned converter from the existing Inkling Pi port. The export verifies all 192 source tensors, the packed projection shapes, and the resulting linear updates.

```sh
uv run --no-sync python examples/inkling-pi/export_omlx.py \
  runs/inkling-corrected/group-0001/adapter runs/inkling-pi-omlx
```

Place the export directory in an oMLX model directory, select it in the advanced settings for the pinned Inkling 2 Mini oQ3e base, and reload. Use Pi at high effort and leave Lightning MTP off for the compatibility check. The export records both the training base and the deployment base in `provenance.json`. [Existing oMLX setup](https://huggingface.co/brendanboyle/Inkling-2-Mini-Pi-MLX) · [oMLX release](https://github.com/jundot/omlx/releases/tag/v0.8.4)

The exported optimizer-check weights loaded all 56 packed projections in oMLX 0.8.4. Pi completed the port's three existing file-tool compatibility checks.

## Earlier local runs

On the original Mac, `runs/archive/inkling-prior-runs.tar.gz` contains the old Termgrade rehearsal and three subsequent evaluation directories. It includes the five committed LoRA checkpoints and optimizer states, machine-readable results, traces, and original configurations. Check the adjacent SHA-256 file before extracting to a scratch directory. The original handoff's paths are relative to the archive root after removing the `runs/` prefix.
