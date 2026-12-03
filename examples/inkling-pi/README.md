# Inkling 2 Mini Pi adaptation on Apple Silicon

This recipe ports the high-effort Harness Hub adapter training to a single Mac. It begins with the official Inkling checkpoint, dequantizes the NVFP4 and MXFP8 expert weights to BF16, and trains fresh rank-32 LoRA factors on Q/K/V/O across the 24 physical decoder layers. LoRA scale is 2, equivalent to PEFT alpha 64. The verifier reward adds up to 0.1 for efficient tool use and subtracts up to 0.2 for generated tokens on solved rollouts. Blocked tool calls score zero. [Released recipe](https://trl-lib-trl-recipes.static.hf.space/recipes/harness-adapters/Inkling-2-Mini/index.html) · [Reference adapter](https://huggingface.co/harness-hub/Inkling-2-Mini-pi-adapted)

The local sampler and trainer share one BF16 model in process. Optimization uses one synchronous group per AdamW update at `2e-5`, eight Pi attempts by default, high reasoning effort, temperature 1.0, and checkpointed scoring. Local defaults are an 8,192-token context, 4,096 output tokens per call, and 50 turns. The upstream recipe used native mixed-precision vLLM rollouts, asynchronous accumulation, and a 65,536-token training window. This workflow pins the unmerged MLX-LM model revision containing the Inkling LoRA fixes and uses the repository's Pi 1.5.2 integration. [Inkling MLX-LM draft](https://github.com/ml-explore/mlx-lm/pull/2086)

## Check BF16 and checkpoint resume

Run from the repository root. Before each model process, follow [the memory preflight](../../AGENTS.md). The official base download is about 20 GB. The recipe materializes about 49 GiB of weights on each launch.

```sh
uv sync --locked --python 3.12 --extra apple --extra harbor

uv run --no-sync apple-harness --backend inkling-pi smoke
uv run --no-sync python examples/inkling-pi/check.py runs/inkling-bf16-check
# Recheck system memory and model processes after the previous process exits.
uv run --no-sync python examples/inkling-pi/check.py runs/inkling-bf16-check --resume
```

The optimizer check uses two short prompts with diagnostic rewards. On a 128 GiB M4 Max, it updated all 96 projections, restored Adam and the sampling key in a fresh process, and advanced Adam to step 2. Peak active MLX memory was 49.61 GiB, with up to 26 tokens per sequence. The affine 4-bit fallback uses `--model mlx-community/Inkling-2-Mini-4bit` with a fresh run directory.

## Train on the released tasks

The preparer fetches Tasksmith tasks from the published training list and verifies the upstream archive hash. It keeps the instruction, workspace, verifier, and reward intact and adds local Pi build dependencies. The pilot below uses the eyecite task from that list. Preparation and first image builds require network access. Rollouts and verification run in offline containers.

```sh
uv run --no-sync python examples/inkling-pi/prepare.py \
  tasksmith-2e594e91712a runs/inkling-upstream-tasks

uv run --no-sync apple-harness --backend inkling-pi harbor \
  --task runs/inkling-upstream-tasks/tasksmith-2e594e91712a \
  --max-context 16384 \
  --score-block-size 32 \
  --output runs/inkling-upstream-pilot
```

Inspect `group-0001/metrics.json` for verifier scores, training rewards, optimizer drift, and memory peaks. Inspect `attempt-*.requests.jsonl` for output and context limits. Equal rewards skip an optimizer update. Add tasks with repeated `--task` arguments in a fixed order. To resume, reissue the same command with `--resume --steps N` after confirming the previous worker has exited and inspecting its latest committed group. [Task inventory](https://huggingface.co/datasets/harness-hub/UltraTerminals) · [Published training IDs](https://huggingface.co/spaces/trl-lib/trl-recipes/blob/main/recipes/harness-adapters/Inkling-2-Mini/pi_adapted_tasks.txt)

To reuse an identical prompt prefix across Pi turns, pass `--reuse-inkling-prefill` when starting a fresh run. Reuse happens at full prefill chunk boundaries while the model weights are fixed. The optimizer still differentiates through the prompt. Check `group_seconds` for elapsed group time through the adapter and optimizer writes, and `checkpoint_seconds` for those writes alone.

For a timed pilot, `--inkling-cache-journal` selects the experimental one-token scorer. It reconstructs decoder cache states from recorded edits and runs a separate backward step per token. With both flags, the sampler and the scorer can reuse the previous turn's matching full prompt chunks. Each scoring turn still differentiates through its own prompt.

In journal mode, `--resume` reuses each completed rollout and restores the accumulated gradient through the last saved scoring turn. It restarts the attempt or scoring turn that was interrupted. The group metrics record `resumed_collection_rollouts` and `resumed_scoring_turns`.

`--inkling-shared-prompt-backward` selects the measured 4-bit scoring path. It scores completions one token at a time and combines gradients at matching prompt chunk boundaries. A graceful interruption saves the completed scoring turns along with any shared prompt gradients still waiting for their backward pass. Resume reconstructs the matching prompt caches and continues the update. `shared_prompt_chunks` counts reused chunks.

On one M4 Max, a live two-rollout Tasksmith group took 49m 53s through checkpointing, down from about 2h 11m for the original run. The pinned 4-bit model produced exactly the same prompts, sampled tokens, verifier rewards, and replay scores across all 12,283 completion tokens. The live LoRA update had a 13.08% relative L2 difference from the independent one-token replay and a cosine similarity of 0.99145. A second live group completed in 3m 16s with tied rewards and skipped the optimizer update. The measured path has one full optimizer timing and remains 1m 53s above the 48-minute target. [Pilot configuration, inputs, metrics, and checkpoint hashes](../../results/inkling-pi/pilot.json)

The 13.08% figure measures the first AdamW parameter delta. The matched weighted group gradient differed by 1.91%, and the final A+B adapter weights differed by 0.0194%. A follow-up audit found nondeterministic BF16 expert reductions and a separate shared-pullback error that exceeded the long-context gradient and AdamW acceptance limits. Keep the shared-backward recipe to bounded reproduction until it passes those limits. See the shared-prompt numerics study in the [research checkout](../../README.md#research-checkout).

## Current accuracy and speed benchmark

Prompt checkpoint reuse with decode capture projects to **69m 29s per group** on the saved two-rollout pilot. The rollouts are two attempts at the same task, with 15 and 22 scored turns. Optimization took **56m 47s**, and peak process memory was **59.12 GiB**. The projection includes the measured collection time, 1m 46s of capture overhead, and the checkpoint write. It saves **19m 34s** against the 89m 03s live pilot and leaves **21m 29s** to the 48-minute target. [Benchmark record](../../results/inkling-pi/exact-replay-benchmark.json)

The accuracy criterion is exact numerical parity with the corrected independent one-token replay. All **13,851 token log probabilities** matched exactly, and both the AdamW state and adapter weights were byte-identical. The benchmark record identifies the saved inputs, model revision, and checkpoint hashes for future comparisons. The exact replay study in the [research checkout](../../README.md#research-checkout) contains the reproduction commands.

## Run bounded sessions

`night.py` launches the pinned 4-bit, two-rollout recipe and records elapsed wall time and committed group counts in an adjacent `-sessions` directory. It defaults to 100 groups, up to eight hours per invocation, and ten recorded sessions. Pass `--measured-peak-gib` from a representative benchmark and repeat `--task` in the same order at each restart. The launcher checks Mac memory and the local inference server before starting. It gives the trainer time to stop and preserve its checkpoints inside the session budget, then resumes automatically from the same output directory on the next invocation.

When invoking the launcher from a scheduler, pass `--night-start-hour 22` to constrain training to the eight hours after 10 p.m. local time. Late starts keep the original deadline, and each window can have one recorded session. Session receipts include both window boundaries, actual elapsed time, and the committed group counts.

To reproduce the two-task pilot with a 96-minute session budget, prepare the two released inputs and run them in the measured order.

```sh
uv run --no-sync python examples/inkling-pi/prepare.py \
  tasksmith-74f059424102 runs/inkling-upstream-tasks
uv run --no-sync python examples/inkling-pi/prepare.py \
  tasksmith-2e594e91712a runs/inkling-upstream-tasks

uv run --no-sync python examples/inkling-pi/night.py \
  --output runs/inkling-pi-4bit-pilot \
  --groups 2 --seconds 5760 \
  --task runs/inkling-upstream-tasks/tasksmith-74f059424102 \
  --task runs/inkling-upstream-tasks/tasksmith-2e594e91712a \
  --measured-peak-gib 62.33
```

## Earlier pilots

In the local eyecite pilot, all eight attempts reached the 8K context ceiling. With 16K, two attempts stayed within context and peaked at 60.87 GiB during collection. Both reached the pilot's 12-call cap and received zero verifier reward. The command above uses the recipe's 50-call default.

The blocked scorer differentiated eight captured completion tokens after a 13,627-token Pi prompt in 145 seconds. It peaked at 77.97 GiB in MLX and 91.88 GiB of process footprint. The dense attempt on the same input was stopped after memory pressure rose and its footprint reached 107.48 GiB. Use the blocked scorer for this context budget. The pilot establishes memory and optimizer behavior at the measured shapes. Verifier-driven training gains remain unmeasured.

## Export to oMLX

Export a committed training adapter using the pinned converter from the existing Inkling Pi port. The export verifies all 192 source tensors, the packed projection shapes, and the resulting linear updates.

```sh
uv run --no-sync python examples/inkling-pi/export_omlx.py \
  runs/inkling-upstream-pilot/group-0001/adapter runs/inkling-pi-omlx
```

Place the export directory in an oMLX model directory, select it in the advanced settings for the pinned Inkling 2 Mini oQ3e base, and reload. Use Pi at high effort and leave Lightning MTP off for the compatibility check. The export records both the training base and the deployment base in `provenance.json`. [Existing oMLX setup](https://huggingface.co/brendanboyle/Inkling-2-Mini-Pi-MLX) · [oMLX release](https://github.com/jundot/omlx/releases/tag/v0.8.4)

The exported optimizer-check weights loaded all 56 packed projections in oMLX 0.8.4. Pi completed the port's three existing file-tool compatibility checks.

## Earlier local runs

On the original Mac, `runs/archive/inkling-prior-runs.tar.gz` contains the old Termgrade rehearsal and three subsequent evaluation directories. It includes the five committed LoRA checkpoints and optimizer states, machine-readable results, traces, and original configurations. Check the adjacent SHA-256 file before extracting to a scratch directory. The original handoff's paths are relative to the archive root after removing the `runs/` prefix.
