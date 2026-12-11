"""Verify the December 4 frozen group against the published hashes in a fresh directory."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from apple_harness_adapter.backends.inkling import InklingPiPolicy
from apple_harness_adapter.backends.inkling_capture import CapturedTurn
from apple_harness_adapter.backends.inkling_experts import expert_vjp
from apple_harness_adapter.backends.inkling_journal import JournaledTurn
from apple_harness_adapter.backends.inkling_runtime import MODEL, REVISION, file_digest
from apple_harness_adapter.checkpoint import STATE_FILE, _restore_state, commit_group
from apple_harness_adapter.grpo import GRPO
from apple_harness_adapter.harbor import training_rollout
from apple_harness_adapter.trace import InklingPiRollout, group_advantages

EVIDENCE = Path(__file__).resolve().parents[2] / "results/inkling-pi"


def read(path):
    return json.loads(path.read_text())


def verify_files(root, expected):
    for name, digest in expected.items():
        if file_digest(root / name) != digest:
            raise ValueError(f"SHA-256 mismatch at {root / name}")


def saved_inputs(source):
    inputs = read(EVIDENCE / "live-decode-inputs.json")
    receipt = read(EVIDENCE / "live-decode-pilot.json")
    verify_files(source, inputs["saved_inputs"])
    verify_files(source / "group-0001", inputs["starting_checkpoint"])
    group = source / "group-0002"
    verify_files(group, receipt["checkpoint_sha256"])
    metrics = read(group / "metrics.json")
    rollouts = []
    for path, blocked in zip(
        sorted(group.glob("attempt-*.json")), metrics["blocked_tool_calls"], strict=True
    ):
        raw = read(path)
        raw["turns"] = [SimpleNamespace(**row) for row in raw["turns"]]
        raw["trainable"] = True
        rollouts.append(
            training_rollout(SimpleNamespace(**raw), blocked, rollout_type=InklingPiRollout)
        )
    if (
        [len(row.turns) for row in rollouts] != receipt["scored_turns_per_rollout"]
        or sum(row.sampled_tokens for row in rollouts) != receipt["completion_tokens"]
        or group_advantages(rollouts) != metrics["advantages"]
    ):
        raise ValueError("Archived trace accounting differs from the live pilot")
    return rollouts, metrics, receipt


class AuditedTurn(CapturedTurn):
    """Verify each rewound cache with the ordinary one-token forward before its pullback."""

    def _vjp(self, before, after, span, cache_grad, advantage, *, checkpoint_layers=True):
        first, _, targets = span
        if targets is not None:
            index = first - len(self.turn.prompt_token_ids) + 1
            _, scores = self._transition(before, before.tensors, span)
            if scores.item() != self.turn.old_logprobs[index]:
                raise ValueError(f"Reconstructed cache changed the forward score at token {index}")
        return super()._vjp(
            before, after, span, cache_grad, advantage, checkpoint_layers=checkpoint_layers
        )


class FrozenPolicy(InklingPiPolicy):
    """Force only the sampling decision. MLX-LM still computes each probability and cache."""

    _captured_turn = AuditedTurn

    def _draw(self, logprobs, temperature):
        return mx.array([next(self.tokens)])

    def reproduce(self, turn):
        self.tokens = iter((*turn.completion_token_ids, 0))  # includes MLX-LM's lookahead
        observed = self.sample(
            list(turn.prompt_token_ids), len(turn.completion_token_ids), turn.temperature
        )
        if observed != turn:
            raise ValueError("Sampler failed exact frozen-token log-probability comparison")


class IndependentReference(InklingPiPolicy):
    """December 4 control arm, with deterministic experts and a fresh journal per turn."""

    def scoring(self):
        return expert_vjp()

    def cached_gradient(self, turn, advantage, block_size, max_logprob_drift):
        if block_size != 1:
            raise ValueError("The reference requires one-token replay")
        loss, drift, gradient = JournaledTurn(self, turn).loss_and_grad(advantage, 0.0)
        return loss, drift, gradient, 1, drift


class ReplayTrainer(GRPO):
    """Export the final weighted group gradient before clipping or AdamW."""

    def __init__(self, policy, output):
        super().__init__(policy, 2e-5, 0.0, gradient_checkpointing=True)
        self.gradient_file = output / "weighted-gradients.safetensors"

    def _score_turns(self, turns, saved, checkpoint):
        gradients, scores = super()._score_turns(turns, saved, checkpoint)
        mx.save_safetensors(str(self.gradient_file), dict(sorted(tree_flatten(gradients))))
        return gradients, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="December 4 live run root")
    parser.add_argument("--arm", required=True, choices=("audit", "capture", "independent"))
    parser.add_argument("--output", type=Path, help="fresh output for a model replay")
    args = parser.parse_args()
    source = args.source.resolve()
    rollouts, historical, receipt = saved_inputs(source)
    if args.arm == "audit":
        print(
            json.dumps(
                {
                    "turns": historical["turns"],
                    "tokens": receipt["completion_tokens"],
                    "archived_checkpoint_sha256": receipt["checkpoint_sha256"],
                },
                indent=2,
            )
        )
        return
    if not args.output or args.output.resolve().is_relative_to(source):
        parser.error("Select a fresh output directory outside the archive")
    args.output.mkdir(parents=True, exist_ok=False)
    policy_type = FrozenPolicy if args.arm == "capture" else IndependentReference
    policy = policy_type(MODEL, REVISION, 32, 42)
    policy.load_adapter(source / "group-0001/adapter")
    trainer = ReplayTrainer(policy, args.output)
    trainer.optimizer.init(policy.model.trainable_parameters())
    _restore_state(source / "group-0001" / STATE_FILE, policy, trainer.optimizer, 1)
    # The historic writer iterated the tree in mx.load order on this resumed step.
    # Keep that container layout for the historical SHA comparison. Production
    # resume preserves the initialized parameter order for continuous-run parity.
    archived = mx.load(str(source / "group-0001" / STATE_FILE))
    archived.pop("sampling_key")
    trainer.optimizer.state = tree_unflatten(list(archived.items()))
    if args.arm == "capture":
        with (
            TemporaryDirectory(dir=args.output) as scratch,
            policy.decode_capture(Path(scratch)) as capture,
        ):
            for rollout in rollouts:
                for turn in rollout.turns:
                    policy.reproduce(turn)
            result = trainer.update(rollouts) | capture.metrics()
        if (
            result["decode_capture_turns"] != sum(historical["turns"])
            or result["decode_capture_tokens"] != receipt["completion_tokens"]
            or not result["prompt_checkpoint_hits"]
        ):
            raise ValueError("Incomplete capture or prompt checkpoint coverage")
    else:
        result = trainer.update(rollouts)
    for field in (
        "rewards",
        "advantages",
        "sampled_tokens",
        "loss",
        "gradient_norm",
        "max_logprob_drift",
        "max_adapter_delta",
        "projections_updated",
    ):
        if result[field] != historical[field]:
            raise ValueError(f"Replay differs from the live receipt for {field}")
    # Forced tokens do not advance the live RNG. Include the archived key to reproduce
    # the checkpoint container; independent RNG restoration is tested separately.
    policy.sampling_key = mx.load(str(source / "group-0002" / STATE_FILE))["sampling_key"]
    commit_group(args.output, result, policy, trainer.optimizer)
    verify_files(args.output, receipt["checkpoint_sha256"])
    print(json.dumps({"arm": args.arm, "verified": receipt["checkpoint_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
