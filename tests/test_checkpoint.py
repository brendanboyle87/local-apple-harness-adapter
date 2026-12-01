import json
from contextlib import nullcontext
from pathlib import Path
from shutil import copytree
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")
pytest.importorskip("openenv")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.optimizers import Adam  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from apple_harness_adapter import checkpoint, harbor  # noqa: E402
from apple_harness_adapter.backends.base import MLXPolicy  # noqa: E402
from apple_harness_adapter.checkpoint import SharedPromptProgress  # noqa: E402
from apple_harness_adapter.cli import harbor_run  # noqa: E402
from apple_harness_adapter.grpo import GRPO  # noqa: E402
from apple_harness_adapter.trace import InklingPiRollout, Rollout, Turn  # noqa: E402


class FixturePolicy(MLXPolicy):
    backend = "inkling"
    model_identity = {"model": "fixture", "revision": "test"}
    targets = ("projection",)

    def __init__(self):
        self.model = nn.Module()
        self.model.projection = nn.Module()
        self.model.projection.lora_b = mx.zeros((1,))
        self.sampling_key = mx.random.key(42)

    @staticmethod
    def score(model, turn):
        direction = 1 if turn.completion_token_ids == (1,) else -1
        return -1 + direction * model.projection.lora_b

    def save(self, path):
        path.mkdir()
        mx.save_safetensors(str(path / "weights.safetensors"), {"b": self.model.projection.lora_b})

    def load_adapter(self, path):
        self.model.projection.lora_b = mx.load(str(path / "weights.safetensors"))["b"]


@pytest.mark.parametrize(
    ("interrupt_at", "expected_turns", "shared_prompt"),
    [
        ("scoring", 1, False), ("commit", 4, False),
        ("collection", 0, True), ("scoring", 1, True), ("commit", 4, True),
    ],
)
def test_journal_resume_preserves_collection_and_optimizer(
    tmp_path, monkeypatch, interrupt_at, expected_turns, shared_prompt
):
    task = Path(__file__).resolve().parents[1] / "examples/harbor/write-answer"
    collect_calls, score_calls = [], []
    interrupted = False

    class JournalPolicy(FixturePolicy):
        backend = "inkling-pi"
        journal_scoring = staticmethod(nullcontext)

        def cached_gradient(self, turn, advantage, block_size, max_drift):
            position = turn.completion_token_ids[0]
            if interrupted and interrupt_at == "scoring" and position == 2:
                raise KeyboardInterrupt
            score_calls.append(position)
            gradient = {"projection": {"lora_b": mx.array([position * advantage], mx.float32)}}
            return -advantage, 0.0, gradient, block_size, 0.0

        def shared_prompt_gradient(self, turns, max_drift, *, checkpoint=None):
            parameters = dict(tree_flatten(self.model.trainable_parameters()))
            saved = checkpoint.load_shared(parameters, len(turns), max_drift)
            total = saved.gradients["projection.lora_b"] if saved else mx.zeros((1,))
            completed = saved.turns if saved else 0
            try:
                for turn, advantage, weight in turns[completed:]:
                    _, _, update, _, _ = self.cached_gradient(turn, advantage, 1, max_drift)
                    total += weight * update["projection"]["lora_b"]
                    mx.eval(total)
                    completed += 1
            except KeyboardInterrupt:
                checkpoint.save_shared(SharedPromptProgress(
                    completed, {"projection.lora_b": total}, (), 0.0, 0
                ))
                raise
            return {"projection": {"lora_b": total}}, 0.0, 2

    async def collect(
        policy, _args, trials, save_attempt, _task, *, previous_rollouts, save_collected
    ):
        collect_calls.append((trials, len(previous_rollouts)))
        results = list(previous_rollouts)
        for attempt in range(len(results), 2):
            policy.sampling_key, key = mx.random.split(policy.sampling_key)
            draw = mx.random.randint(0, 1_000_000, key=key).item()
            save_attempt(attempt, {"draw": draw})
            if interrupted and interrupt_at == "collection" and attempt == 1:
                (trials.parent / "attempt-02.requests.jsonl").write_text("interrupted\n")
                raise KeyboardInterrupt
            turns = tuple(
                Turn((draw,), (i,), (-1.0,), 1.0) for i in (2 * attempt + 1, 2 * attempt + 2)
            )
            results.append(InklingPiRollout(task.name, turns, float(attempt == 0), 1))
            save_collected(results)
        return results

    write = checkpoint._write_committed_json

    def fail_commit(path, result):
        if interrupted and interrupt_at == "commit" and path.name == "metrics.json":
            raise KeyboardInterrupt
        write(path, result)

    monkeypatch.setattr(harbor, "collect_harbor", collect)
    monkeypatch.setattr(checkpoint, "_write_committed_json", fail_commit)
    args = SimpleNamespace(
        learning_rate=1e-5, max_logprob_drift=0.2, gradient_checkpointing=False,
        score_block_size=1, inkling_cache_journal=True, output=tmp_path / "fresh",
        inkling_shared_prompt_backward=shared_prompt,
        task=[task], adapter=None, resume=False, steps=1, attempts=2,
        collect_only=False, safe_agents="enforce",
    )
    expected = harbor_run(JournalPolicy(), args)["groups"][0]
    reference = args.output / "group-0001"
    args.output = tmp_path / "resumed"
    interrupted = True
    with pytest.raises(KeyboardInterrupt):
        harbor_run(JournalPolicy(), args)
    score_calls.clear()
    group = args.output / "group-0001"
    assert (group / checkpoint.COLLECTION_FILE).is_file()
    interrupted_shared = shared_prompt and interrupt_at == "scoring"
    assert (group / checkpoint.SCORING_FILE).is_file() == (
        not interrupted_shared and interrupt_at != "collection"
    )
    assert (group / checkpoint.SHARED_SCORING_FILE).is_file() == interrupted_shared
    assert not (group / "metrics.json").exists()

    interrupted = False
    args.resume = True
    result = harbor_run(JournalPolicy(), args)["groups"][0]
    if interrupt_at == "collection":
        assert [previous for _, previous in collect_calls] == [0, 0, 1]
        assert result["resumed_collection_rollouts"] == 1
        assert len(list(group.glob("interrupted-attempts/*/attempt-02.*"))) == 2
        for attempt in ("attempt-01.json", "attempt-02.json"):
            assert (group / attempt).read_bytes() == (reference / attempt).read_bytes()
    else:
        assert [previous for _, previous in collect_calls] == [0, 0]
        assert result["resumed_collection_rollouts"] == 2
    assert score_calls == list(range(expected_turns + 1, 5))
    assert result["resumed_scoring_turns"] == expected_turns
    if shared_prompt:
        assert result["shared_prompt_chunks"] == 2
    assert not (group / checkpoint.COLLECTION_FILE).exists()
    assert not (group / checkpoint.SCORING_FILE).exists()
    assert not (group / checkpoint.SHARED_SCORING_FILE).exists()
    for field in ("effective_rewards", "loss", "gradient_norm", "max_adapter_delta"):
        assert result[field] == expected[field]
    for file in (checkpoint.STATE_FILE, "adapter/weights.safetensors"):
        old, new = mx.load(str(reference / file)), mx.load(str(group / file))
        assert old.keys() == new.keys()
        assert all(mx.array_equal(value, new[key]).item() for key, value in old.items())


def test_resume_treats_legacy_harbor_runs_as_pi(tmp_path):
    config = {"checkpoint_version": checkpoint.CHECKPOINT_VERSION, "steps": 1, "backend": "lfm3"}
    (tmp_path / "config.json").write_text(json.dumps(config))
    assert checkpoint.prepare_run(tmp_path, config | {"harness": "pi"}, True, None, None) == []
    with pytest.raises(ValueError, match="Resume configuration differs for harness"):
        checkpoint.prepare_run(tmp_path, config | {"harness": "opencode"}, True, None, None)


def test_commit_group_supports_callers_without_a_group_timer(tmp_path):
    policy = FixturePolicy()
    checkpoint.commit_group(tmp_path, {"updated": False}, policy, None)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    state = mx.load(str(tmp_path / checkpoint.SAMPLING_FILE))
    assert metrics["checkpoint_seconds"] >= 0
    assert mx.array_equal(state["sampling_key"], policy.sampling_key).item()


@pytest.mark.parametrize("legacy", [False, True])
def test_collection_resume_retries_partial_group_without_adam(tmp_path, monkeypatch, legacy):
    task_source = Path(__file__).resolve().parents[1] / "examples/harbor/write-answer"
    tasks = [tmp_path / name for name in ("first-task", "second-task")]
    for task in tasks:
        copytree(task_source, task)

    async def collect(policy, _args, trials, save_attempt, task):
        policy.sampling_key, key = mx.random.split(policy.sampling_key)
        draw = mx.random.randint(0, 1_000_000, key=key).item()
        correctness = float(task == tasks[0])
        save_attempt(
            0,
            {
                "draw": draw,
                "reward": correctness,
                "efficiency": {"mlx_group_peak_to_date_bytes": 0, "logical_tokens": 6},
            },
        )
        return [Rollout(task.name, (), correctness, 1)]

    def unexpected_trainer(*args, **kwargs):
        pytest.fail("Collection initialized a trainer")

    monkeypatch.setattr(GRPO, "__init__", unexpected_trainer)
    monkeypatch.setattr(harbor, "collect_harbor", collect)
    args = SimpleNamespace(
        learning_rate=1e-5,
        max_logprob_drift=0.2,
        gradient_checkpointing=False,
        score_block_size=0,
        output=tmp_path / "continuous",
        task=tasks,
        adapter=None,
        resume=False,
        steps=3,
        collect_only=True,
        safe_agents="enforce",
    )
    reference = args.output
    expected = harbor_run(FixturePolicy(), args)["groups"]

    write = checkpoint._write_committed_json

    def interrupt_commit(path, document):
        if path.parent.name == "group-0002":
            raise KeyboardInterrupt
        write(path, document)

    args.output = tmp_path / "resumed"
    with monkeypatch.context() as patch:
        patch.setattr(checkpoint, "_write_committed_json", interrupt_commit)
        with pytest.raises(KeyboardInterrupt):
            harbor_run(FixturePolicy(), args)
    partial = args.output / "group-0002"
    assert not (partial / "metrics.json").exists()
    assert (partial / checkpoint.SAMPLING_FILE).is_file()

    first = args.output / "group-0001"
    if legacy:
        sampling_file = first / checkpoint.SAMPLING_FILE
        old_state = mx.load(str(sampling_file))
        adam = Adam(args.learning_rate)
        adam.init(FixturePolicy().model.trainable_parameters())
        old_state.update(tree_flatten(adam.state))
        mx.save_safetensors(str(first / checkpoint.STATE_FILE), old_state)
        sampling_file.unlink()

    args.resume = True
    with pytest.raises(ValueError, match="Resume configuration differs for collect_only"):
        checkpoint.prepare_run(
            args.output,
            checkpoint.read_config(args.output) | {"collect_only": False},
            True,
            None,
            None,
        )
    resumed_policy = FixturePolicy()
    actual = harbor_run(resumed_policy, args)["groups"]
    assert [group["task"] for group in actual] == ["first-task", "second-task", "first-task"]
    for key in ("correctness", "efficiency", "updated"):
        assert [group[key] for group in actual] == [group[key] for group in expected]
    (abandoned,) = (args.output / "interrupted").iterdir()
    assert (abandoned / "attempt-01.json").read_bytes() == (
        partial / "attempt-01.json"
    ).read_bytes()
    for index in range(1, 4):
        group = f"group-{index:04d}"
        resumed = args.output / group
        assert (resumed / "attempt-01.json").read_bytes() == (
            reference / group / "attempt-01.json"
        ).read_bytes()
        if legacy and index == 1:
            continue
        assert not (resumed / checkpoint.STATE_FILE).exists()
        state = mx.load(str(resumed / checkpoint.SAMPLING_FILE))
        assert state.keys() == {"sampling_key"}
        expected_state = mx.load(str(reference / group / checkpoint.SAMPLING_FILE))
        assert mx.array_equal(state["sampling_key"], expected_state["sampling_key"]).item()
    assert mx.array_equal(resumed_policy.sampling_key, state["sampling_key"]).item()


@pytest.mark.parametrize("interrupt_at", ["rollout", "commit"])
def test_resume_retries_partial_group_with_same_adam_rng_and_schedule(
    tmp_path, monkeypatch, interrupt_at
):
    task_source = Path(__file__).resolve().parents[1] / "examples/harbor/write-answer"
    tasks = [tmp_path / name for name in ("first-task", "second-task")]
    for task in tasks:
        copytree(task_source, task)

    interrupted = False

    async def collect(policy, _args, trials, save_attempt, task):
        rollouts = []
        for index in range(2):
            policy.sampling_key, key = mx.random.split(policy.sampling_key)
            sampled = mx.random.randint(0, 1_000_000, key=key).item()
            turn = Turn((42,), (index + 1,), (-1.0,), 0.8)
            turn = Turn(
                turn.prompt_token_ids,
                turn.completion_token_ids,
                (policy.score(policy.model, turn).item(),),
                turn.temperature,
            )
            save_attempt(index, {"draw": sampled, "task": task.name})
            if interrupted and interrupt_at == "rollout" and trials.parent.name == "group-0003":
                raise KeyboardInterrupt
            rollouts.append(Rollout(task.name, (turn,), float(task == tasks[0] and index == 0), 1))
        return rollouts

    write = checkpoint._write_committed_json

    def interrupt_commit(path, document):
        if interrupted and interrupt_at == "commit" and path.parent.name == "group-0003":
            raise KeyboardInterrupt
        write(path, document)

    monkeypatch.setattr(harbor, "collect_harbor", collect)
    monkeypatch.setattr(checkpoint, "_write_committed_json", interrupt_commit)
    args = SimpleNamespace(
        learning_rate=1e-5,
        max_logprob_drift=0.2,
        gradient_checkpointing=False,
        score_block_size=0,
        output=tmp_path / "continuous",
        task=tasks,
        adapter=None,
        resume=False,
        steps=3,
        collect_only=False,
        safe_agents="enforce",
    )
    harbor_run(FixturePolicy(), args)
    reference = args.output

    args.output = tmp_path / "resumed"
    interrupted = True
    with pytest.raises(KeyboardInterrupt):
        harbor_run(FixturePolicy(), args)
    partial = args.output / "group-0003"
    assert (partial / "attempt-01.json").exists()
    assert (partial / "training.safetensors").exists() == (interrupt_at == "commit")
    assert not (partial / "metrics.json").exists()

    interrupted = False
    args.resume = True
    groups = harbor_run(FixturePolicy(), args)["groups"]
    assert [group["task"] for group in groups] == ["first-task", "second-task", "first-task"]
    assert [group["updated"] for group in groups] == [True, False, True]
    for group in groups:
        assert 0 <= group["checkpoint_seconds"] <= group["group_seconds"]

    (abandoned,) = (args.output / "interrupted").iterdir()
    assert (abandoned / "attempt-01.json").read_bytes() == (
        partial / "attempt-01.json"
    ).read_bytes()
    for group in ("group-0001", "group-0002", "group-0003"):
        for name in ("attempt-01.json", "attempt-02.json"):
            assert (args.output / group / name).read_bytes() == (
                reference / group / name
            ).read_bytes()
        expected = mx.load(str(reference / group / "training.safetensors"))
        actual = mx.load(str(args.output / group / "training.safetensors"))
        assert actual.keys() == expected.keys()
        assert all(mx.array_equal(value, expected[key]).item() for key, value in actual.items())
    assert actual["step"].item() == 2
    expected_weights = mx.load(str(reference / partial.name / "adapter/weights.safetensors"))
    restored_weights = mx.load(str(partial / "adapter/weights.safetensors"))
    assert mx.array_equal(expected_weights["b"], restored_weights["b"]).item()

    recorded_metrics = json.loads((partial / "metrics.json").read_text())
    assert harbor_run(FixturePolicy(), args)["groups"][-1] == recorded_metrics
    config_path = args.output / "config.json"
    config = json.loads(config_path.read_text())
    config.pop("backend")
    config.pop("model_identity")
    config_path.write_text(json.dumps(config))
    assert harbor_run(FixturePolicy(), args)["groups"][-1] == recorded_metrics
    different_backend = FixturePolicy()
    different_backend.backend = "qwen3"
    with pytest.raises(ValueError, match="configuration differs for backend"):
        harbor_run(different_backend, args)
    args.stage = "changed"
    with pytest.raises(ValueError, match="configuration differs"):
        harbor_run(FixturePolicy(), args)
