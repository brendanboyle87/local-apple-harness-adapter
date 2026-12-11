"""Measure and resume two short Inkling optimizer checks with fixed diagnostic rewards."""

import argparse
import json
from pathlib import Path
from time import monotonic
from uuid import uuid4

import mlx.core as mx

from apple_harness_adapter.backends import DEFAULT_MODELS, DEFAULT_REVISIONS
from apple_harness_adapter.backends.inkling_runtime import (
    SCORER,
    execution_runtime,
    validate_checkpoint_config,
)
from apple_harness_adapter.backends.inkling import InklingPiPolicy
from apple_harness_adapter.checkpoint import (
    CHECKPOINT_VERSION,
    commit_group,
    lock_run,
    prepare_run,
    read_config,
    group_identity,
)
from apple_harness_adapter.grpo import GRPO
from apple_harness_adapter.trace import InklingPiRollout


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", default=DEFAULT_MODELS["inkling-pi"])
    parser.add_argument("--revision")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    with lock_run(output, args.resume):
        if args.resume:
            validate_checkpoint_config(read_config(output))
        started = monotonic()
        revision = args.revision or DEFAULT_REVISIONS.get(args.model)
        policy = InklingPiPolicy(args.model, revision, rank=32, seed=42)
        load_seconds = monotonic() - started
        load_peak = mx.get_peak_memory()
        trainer = GRPO(policy, 2e-5, 0.0, gradient_checkpointing=True)
        trainer.optimizer.init(policy.model.trainable_parameters())
        config = {
            "checkpoint_version": CHECKPOINT_VERSION,
            "backend": policy.backend,
            "command": "diagnostic",
            "run_id": read_config(output)["run_id"] if args.resume else uuid4().hex,
            "scorer": SCORER,
            "execution_runtime": execution_runtime(),
            "learning_rate": 2e-5,
            "seed": 42,
            "rank": 32,
            "model_identity": policy.model_identity,
            "steps": 2 if args.resume else 1,
        }
        groups = prepare_run(output, config, args.resume, policy, trainer.optimizer)
        if len(groups) != config["steps"] - 1 or trainer.optimizer.step.item() != len(groups):
            raise RuntimeError("Expected a fresh probe or exactly one committed update to resume")

        started = monotonic()
        mx.reset_peak_memory()
        resident = mx.get_active_memory()
        group = output / f"group-{len(groups) + 1:04d}"
        group.mkdir()
        with policy.decode_capture(group / "decode-capture") as capture:
            rollouts = []
            for prompt, reward in (("Say hello.", 1.0), ("Say goodbye.", 0.0)):
                ids = policy.prompt_ids([{"role": "user", "content": prompt}], None, "high")
                turn = policy.sample(ids, 8, 1.0)
                rollouts.append(InklingPiRollout("optimizer-check", (turn,), reward, 0))
            metrics = trainer.update(rollouts)
        if not metrics["updated"] or metrics["projections_updated"] != len(policy.targets):
            raise RuntimeError(f"Expected every attention projection to update: {metrics}")
        metrics |= {
            "optimizer_step": trainer.optimizer.step.item(),
            "targets": len(policy.targets),
            "trainable_parameters": policy.trainable_count,
            "max_sequence_tokens": max(len(attempt.turns[0].input_ids) for attempt in rollouts),
            "load_seconds": round(load_seconds, 2),
            "load_peak_mlx_gib": round(load_peak / 2**30, 3),
            "resident_mlx_gib": round(resident / 2**30, 3),
            "check_peak_mlx_gib": round(mx.get_peak_memory() / 2**30, 3),
            "check_seconds": round(monotonic() - started, 2),
        }
        metrics.update(capture.metrics(), group_identity=group_identity(config, group))
        commit_group(group, metrics, policy, trainer.optimizer, group_started=started)
        capture.cleanup()
        print(json.dumps(metrics, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
