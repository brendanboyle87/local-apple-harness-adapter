# Repository instructions

## Apple Silicon memory preflight

Before loading a model for training, evaluation, or profiling, run `memory_pressure -Q` on the Mac and check for active MLX trainers and local inference servers. Check loaded-model status through the server when available. An idle server process can still hold model weights in unified memory.

Run one model workload at a time. Compare current memory pressure and available headroom with the most relevant measured MLX peak, allowing room for macOS, Docker, and other active work. Unload idle models or stop stale workers only when they belong to this run or the user has authorized it. Recheck memory pressure and loaded-model status before starting. If unrelated work is consuming the needed headroom, report the specific blocker.

Before resuming, verify the previous trainer has exited and identify the latest committed group from its metrics and training state. When the run finishes or the user asks to stop, verify that the trainer has exited and any models loaded for this work have been released.

## Inkling 2 Mini training baseline

Use the [live pilot receipt](results/inkling-pi/live-decode-pilot.json) for the validated 4-bit Pi timing. On the 128 GiB M4 Max, one two-rollout Tasksmith group took **73m 14s** through checkpointing. The 69m 29s figure is a saved-replay projection. The 49m 53s shared-backward pilot failed the gradient and AdamW acceptance checks. See the [benchmark comparison](examples/inkling-pi/README.md#current-accuracy-and-speed-benchmark) when quoting these results.

Use `uv sync --locked --python 3.12 --extra inkling --extra harbor` for Inkling Pi. The production scorer captures sampler cache edits and differentiates every turn independently. Keep scored token drift at zero and require exact weighted gradients, adapter bytes and AdamW state in reference comparisons. The [production frozen-replay receipt](results/inkling-pi/production-frozen-replay.json) records exact parity on the December 4 group at commit `22cee85`. The audited capture process peaked at 58.74 GiB. Use the [local replay commands](examples/inkling-pi/README.md#reproduce-numerical-validation) for a new verification.

Resume only compatible committed training groups. Preserve the existing run when the scorer contract differs. The trainer verifies completed collections and scoring snapshots and restarts an incomplete collection from the committed group boundary.
