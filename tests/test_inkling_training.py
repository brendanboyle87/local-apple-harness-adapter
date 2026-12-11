"""Exercise the real sampler, Inkling decoder, disk capture, GRPO and AdamW on tiny weights."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx_lm")
pytest.importorskip("openenv")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.layers.moe import SwitchLinear  # noqa: E402
from mlx_lm.models.inkling2 import Model, ModelArgs  # noqa: E402

from apple_harness_adapter import checkpoint, cli, harbor  # noqa: E402
from apple_harness_adapter.backends.base import MLXPolicy  # noqa: E402
from apple_harness_adapter.backends import inkling_runtime as runtime  # noqa: E402
from apple_harness_adapter.backends.inkling import InklingPiPolicy  # noqa: E402
from apple_harness_adapter.backends.inkling_capture import IncompleteCapture  # noqa: E402
from apple_harness_adapter.backends.inkling_experts import expert_vjp  # noqa: E402
from apple_harness_adapter.backends.inkling_journal import JournaledTurn  # noqa: E402
from apple_harness_adapter.backends.inkling_score import IndependentOneTokenTurn  # noqa: E402
from apple_harness_adapter.grpo import GRPO  # noqa: E402
from apple_harness_adapter.trace import InklingPiRollout, group_advantages  # noqa: E402


class TinyInkling(InklingPiPolicy):
    prefill_step_size = 4

    def __init__(self, location):
        # Use normal adapter initialization on entirely synthetic weights.
        MLXPolicy.__init__(self, str(location), "fixture", 2, 42)

    @staticmethod
    def load_checkpoint(location):
        text = dict(
            hidden_size=64,
            num_hidden_layers=4,
            vocab_size=64,
            unpadded_vocab_size=64,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=32,
            swa_num_attention_heads=2,
            swa_num_key_value_heads=1,
            swa_head_dim=32,
            sliding_window_size=8,
            local_layer_ids=[0, 2],
            d_rel=4,
            rel_extent=8,
            log_scaling_n_floor=8,
            log_scaling_alpha=0.1,
            rms_norm_eps=1e-6,
            qk_l2_clip_threshold=22.0,
            rel_l2_clip_threshold=8.0,
            sconv_kernel_size=3,
            n_layers_per_attn_res_block=1,
            n_routed_experts=4,
            num_experts_per_tok=2,
            intermediate_size=64,
            mlp_gate_softcap=4.0,
            mlp_up_softcap=25.0,
            route_scale=8.0,
            final_logit_softcapping=30.0,
            loop_config=dict(core_start=1, core_end=3, num_passes=2, gate_rank=4),
        )
        model = Model(ModelArgs("inkling2_loop", text))
        # Actual frozen BF16 affine experts and attention LoRA on repeated physical layers.
        for _, mod in model.named_modules():
            if isinstance(mod, (SwitchLinear, nn.Linear)):
                mod.weight = mod.weight.astype(mx.bfloat16)
        nn.quantize(
            model,
            group_size=64,
            bits=4,
            class_predicate=lambda _, m: (
                isinstance(m, (SwitchLinear, nn.Linear)) and m.weight.shape[-1] % 64 == 0
            ),
        )
        return model, SimpleNamespace(eos_token_ids=set())


class Reference(TinyInkling):
    def scoring(self):
        return expert_vjp()

    def cached_gradient(self, turn, advantage, block_size, tolerance):
        loss, drift, gradient = JournaledTurn(self, turn).loss_and_grad(advantage, 0.0)
        return loss, drift, gradient, block_size, drift


def collect(policy):
    prompts = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 2], [1, 2, 3, 4, 9, 1]]
    turns = [policy.sample(prompt, length, 1.0) for prompt, length in zip(prompts, [2, 3, 2])]
    return [
        InklingPiRollout("tiny", tuple(turns[:2]), 1.0, 1),
        InklingPiRollout("tiny", (turns[2],), 0.0, 2),
    ]


def test_captured_weights_moments_scores_and_weighted_gradients(tmp_path):
    policy, reference = TinyInkling(tmp_path), Reference(tmp_path)
    candidate, control = [GRPO(p, 2e-5, 0.0) for p in (policy, reference)]
    for step in (1, 2):
        with policy.decode_capture(tmp_path / str(step)) as capture:
            rollouts = collect(policy)
            assert collect(reference) == rollouts
            assert mx.array_equal(policy.sampling_key, reference.sampling_key).item()
            turns = [
                (turn, adv, 1 / (2 * row.sampled_tokens))
                for row, adv in zip(rollouts, group_advantages(rollouts))
                for turn in row.turns
            ]
            with reference.scoring():
                for turn, _, _ in turns:
                    assert IndependentOneTokenTurn(reference, turn).logprobs().tolist() == list(
                        turn.old_logprobs
                    )
                # A materialized cache reference also checks the journal rewind itself.
                turn, advantage, _ = turns[0]
                materialized = IndependentOneTokenTurn(reference, turn).loss_and_grad(
                    advantage, 0.0
                )[2]
                journal = reference.cached_gradient(turn, advantage, 1, 0.0)[2]
                for name, grad in tree_flatten(materialized):
                    assert mx.array_equal(grad, dict(tree_flatten(journal))[name]).item(), name
                expected, _ = control._score_turns(turns, None, None)
            with policy.scoring():
                observed, _ = candidate._score_turns(turns, None, None)
            for (name, a), (observed_name, b) in zip(
                tree_flatten(expected), tree_flatten(observed), strict=True
            ):
                assert name == observed_name
                assert mx.array_equal(a.view(mx.uint32), b.view(mx.uint32)).item(), name
            assert capture.checkpoints.hits > 0
            assert capture.scored_turns == 3 and capture.scored_tokens == 7
            assert candidate.update(rollouts) == control.update(rollouts)
            for trainer, name in ((candidate, "candidate"), (control, "control")):
                assert trainer.optimizer.step.item() == step
                group = tmp_path / f"{name}-{step}"
                group.mkdir()
                checkpoint.commit_group(group, {"updated": True}, trainer.policy, trainer.optimizer)
            for name in (checkpoint.STATE_FILE, "adapter/adapters.safetensors"):
                assert (tmp_path / f"candidate-{step}" / name).read_bytes() == (
                    tmp_path / f"control-{step}" / name
                ).read_bytes()
            tied = [InklingPiRollout("tiny", r.turns, 0.0, 0) for r in rollouts]
            assert not candidate.update(tied)["updated"]
            assert candidate.optimizer.step.item() == step


@pytest.mark.parametrize(
    "failure", ["collection", "scoring", "commit", "missing_capture", "corrupt_scoring"]
)
def test_real_capture_resume(tmp_path, monkeypatch, failure):
    task = Path(__file__).resolve().parents[1] / "examples/harbor/write-answer"
    interrupted = False
    calls = []

    async def fake_harbor(policy, args, trials, save_attempt, scheduled):
        calls.append(trials.parent.name)
        rows = collect(policy)
        for i, row in enumerate(rows):
            save_attempt(i, {"sample": row.turns[0].completion_token_ids})
            if interrupted and failure == "collection":
                raise KeyboardInterrupt
        return [
            InklingPiRollout(scheduled.name, r.turns, r.correctness, r.tool_calls) for r in rows
        ]

    monkeypatch.setattr(harbor, "collect_harbor", fake_harbor)
    args = SimpleNamespace(
        learning_rate=2e-5,
        max_logprob_drift=0.0,
        gradient_checkpointing=True,
        score_block_size=1,
        task=[task],
        adapter=None,
        resume=False,
        steps=2,
        attempts=2,
        collect_only=False,
        safe_agents="enforce",
        output=tmp_path / "reference",
    )
    expected = cli.harbor_run(TinyInkling(tmp_path), args)["groups"]
    reference = args.output
    args.output = tmp_path / "restart"
    args.steps = 1
    cli.harbor_run(TinyInkling(tmp_path), args)
    first = args.output / "group-0001/metrics.json"
    committed = first.read_bytes()
    args.resume, args.steps, interrupted = True, 2, True
    with monkeypatch.context() as patch:
        if failure == "commit":
            original = checkpoint._write_committed_json

            def interrupt(path, value):
                if path.name == "metrics.json":
                    raise KeyboardInterrupt
                original(path, value)

            patch.setattr(checkpoint, "_write_committed_json", interrupt)
        elif failure in ("scoring", "missing_capture", "corrupt_scoring"):
            original = checkpoint.ScoringCheckpoint.save

            def interrupt(self, gradients, metadata):
                original(self, gradients, metadata)
                raise KeyboardInterrupt

            patch.setattr(checkpoint.ScoringCheckpoint, "save", interrupt)
        with pytest.raises(KeyboardInterrupt):
            cli.harbor_run(TinyInkling(tmp_path), args)
    partial = args.output / "group-0002"
    if failure == "missing_capture":
        next(partial.glob("decode-capture/*/end.safetensors")).unlink()
    if failure == "corrupt_scoring":
        path = partial / checkpoint.SCORING_FILE
        snapshot = mx.load(str(path))
        weight = next(name for name in snapshot if name.endswith("lora_a"))
        snapshot[weight] = snapshot[weight] + 1
        mx.save_safetensors(str(path), snapshot)
        calls.clear()
        with pytest.raises(ValueError, match="Damaged scoring checkpoint"):
            cli.harbor_run(TinyInkling(tmp_path), args)
        assert not calls and first.read_bytes() == committed
        assert not (partial / "metrics.json").exists()
        return
    interrupted = False
    calls.clear()
    result = cli.harbor_run(TinyInkling(tmp_path), args)["groups"][-1]
    assert calls == (["group-0002"] if failure in ("collection", "missing_capture") else [])
    if failure in ("scoring", "commit"):
        assert result["resumed_scoring_turns"] == (1 if failure == "scoring" else 3)
    assert result["decode_capture_tokens"] == 7 and result["decode_capture_turns"] == 3
    assert result["gradient_norm"] == expected[-1]["gradient_norm"]
    for file in ("adapter/adapters.safetensors", checkpoint.STATE_FILE):
        assert (partial / file).read_bytes() == (reference / partial.name / file).read_bytes()
    assert first.read_bytes() == committed


def test_missing_journal_fails_closed(tmp_path):
    policy = TinyInkling(tmp_path)
    turns = collect(policy)[0].turns
    with pytest.raises(RuntimeError, match="requires"):
        with policy.scoring():
            pass
    with policy.decode_capture(tmp_path / "empty"), policy.scoring():
        with pytest.raises(IncompleteCapture):
            policy.cached_gradient(turns[0], 1.0, 1, 0.2)


def test_changed_sampler_forward_score_invalidates_the_capture(tmp_path):
    policy = TinyInkling(tmp_path)
    with policy.decode_capture(tmp_path / "capture") as capture, policy.scoring():
        turn = collect(policy)[0].turns[0]
        path = capture.require(turn) / "manifest.json"
        manifest = json.loads(path.read_text())
        manifest["sampler_logprobs"][0] += 1e-7
        path.write_text(json.dumps(manifest))
        with pytest.raises(IncompleteCapture):
            policy.cached_gradient(turn, 1.0, 1, 0.0)


def test_cli_default_selects_pilot_recipe_without_loading_weights(tmp_path, monkeypatch):
    import sys

    received = {}

    class Probe:
        validate_scoring = InklingPiPolicy.validate_scoring
        default_rank = 32

        def __init__(self, model, revision, rank, seed):
            received.update(model=model, revision=revision, rank=rank, seed=seed)

    task = Path(__file__).resolve().parents[1] / "examples/harbor/write-answer"
    monkeypatch.setattr(cli, "backend_class", lambda _: Probe)
    monkeypatch.setattr(cli, "harbor_run", lambda p, args: received.update(vars(args)) or {})
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--backend",
            "inkling-pi",
            "harbor",
            "--task",
            str(task),
            "--output",
            str(tmp_path / "fresh"),
        ],
    )
    cli.main()
    assert (received["model"], received["revision"]) == (runtime.MODEL, runtime.REVISION)
    assert (received["attempts"], received["max_context"], received["rank"]) == (2, 16384, 32)
    assert received["gradient_checkpointing"] and received["score_block_size"] == 1
    assert received["max_logprob_drift"] == 0


@pytest.mark.parametrize(
    "flags",
    [
        ["--inkling-shared-prompt-backward"],
        ["--inkling-cache-journal"],
        ["--no-gradient-checkpointing"],
        ["--score-block-size", "32"],
        ["--max-logprob-drift", "0.2"],
    ],
)
def test_cli_rejects_incompatible_scorers_before_model_load(tmp_path, monkeypatch, flags):
    import sys

    monkeypatch.setattr(cli, "backend_class", lambda _: pytest.fail("loaded a backend"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--backend",
            "inkling-pi",
            "harbor",
            "--task",
            ".",
            "--output",
            str(tmp_path),
            *flags,
        ],
    )
    with pytest.raises(SystemExit) as error:
        cli.main()
    assert error.value.code == 2


@pytest.mark.parametrize(
    "config",
    [
        {"inkling_shared_prompt_backward": True},
        {"inkling_decode_capture": True},
        {"scorer": runtime.SCORER | {"version": 999}},
    ],
)
def test_historical_resume_is_rejected_before_loading_or_writing(tmp_path, monkeypatch, config):
    import runpy
    import sys

    data = json.dumps(config)
    (tmp_path / "config.json").write_text(data)
    monkeypatch.setattr(cli, "backend_class", lambda _: pytest.fail("loaded a model"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train",
            "--backend",
            "inkling-pi",
            "harbor",
            "--resume",
            "--output",
            str(tmp_path),
            "--task",
            ".",
        ],
    )
    with pytest.raises(SystemExit):
        cli.main()
    diagnostic = Path(__file__).resolve().parents[1] / "examples/inkling-pi/check.py"
    monkeypatch.setattr(
        InklingPiPolicy, "load_checkpoint", lambda *_: pytest.fail("loaded weights")
    )
    monkeypatch.setattr(sys, "argv", [str(diagnostic), str(tmp_path), "--resume"])
    with pytest.raises(ValueError, match="fresh output directory"):
        runpy.run_path(str(diagnostic), run_name="__main__")
    assert list(tmp_path.iterdir()) == [tmp_path / "config.json"]
    assert (tmp_path / "config.json").read_text() == data


def test_model_and_numerical_runtime_must_match_before_loading(monkeypatch):
    monkeypatch.setattr(
        InklingPiPolicy, "load_checkpoint", lambda *_: pytest.fail("loaded weights")
    )
    with pytest.raises(ValueError, match="training requires"):
        InklingPiPolicy(runtime.MODEL, "main", 32, 42)
    monkeypatch.setattr(runtime, "version", lambda _: "unexpected")
    with pytest.raises(ValueError, match="mlx==0.32.4"):
        InklingPiPolicy(runtime.MODEL, runtime.REVISION, 32, 42)


def test_missing_expert_dispatch_fails_before_model_load(monkeypatch):
    from mlx_lm.models.inkling2 import layers

    monkeypatch.setattr(runtime, "version", runtime.VERSIONS.__getitem__)
    monkeypatch.setattr(layers, "_gather_sort", None)
    monkeypatch.setattr(
        InklingPiPolicy, "load_checkpoint", lambda *_: pytest.fail("loaded weights")
    )
    with pytest.raises(ValueError, match="sorted-expert dispatch"):
        InklingPiPolicy(runtime.MODEL, runtime.REVISION, 32, 42)


def test_frozen_replay_drivers_reproduce_a_step_two_checkpoint(tmp_path, monkeypatch):
    import importlib.util
    import sys
    from mlx.utils import tree_unflatten

    path = Path(__file__).resolve().parents[1] / "examples/inkling-pi/replay.py"
    spec = importlib.util.spec_from_file_location("inkling_replay", path)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    archive = tmp_path / "archive"
    archive.mkdir()
    # Reproduce the pilot's process restart and its optimizer file iteration order.
    for step in (1, 2):
        p = TinyInkling(tmp_path)
        trainer = GRPO(p, 2e-5, 0.0)
        trainer.optimizer.init(p.model.trainable_parameters())
        if step == 2:
            first = archive / "group-0001"
            p.load_adapter(first / "adapter")
            state = mx.load(str(first / checkpoint.STATE_FILE))
            p.sampling_key = state.pop("sampling_key")
            trainer.optimizer.state = tree_unflatten(list(state.items()))
        group = archive / f"group-{step:04d}"
        group.mkdir()
        with p.decode_capture(group / "capture"):
            rollouts = collect(p)
            metrics = trainer.update(rollouts)
        checkpoint.commit_group(group, metrics, p, trainer.optimizer)
    metrics["turns"] = [2, 1]
    receipt = {
        "completion_tokens": 7,
        "checkpoint_sha256": {
            name: runtime.file_digest(group / name)
            for name in (checkpoint.STATE_FILE, "adapter/adapters.safetensors")
        },
    }

    def tiny_init(self, *args):
        TinyInkling.__init__(self, tmp_path)

    class Forced(replay.FrozenPolicy, TinyInkling):
        __init__ = tiny_init

    class Oracle(replay.IndependentReference, TinyInkling):
        __init__ = tiny_init

    monkeypatch.setattr(replay, "saved_inputs", lambda _: (rollouts, metrics, receipt))
    monkeypatch.setattr(replay, "FrozenPolicy", Forced)
    monkeypatch.setattr(replay, "IndependentReference", Oracle)
    for arm in ("capture", "independent"):
        output = tmp_path / arm
        monkeypatch.setattr(
            sys, "argv", ["replay", "--source", str(archive), "--arm", arm, "--output", str(output)]
        )
        replay.main()
        assert json.loads((output / "metrics.json").read_text())["max_logprob_drift"] == 0
    gradient = "weighted-gradients.safetensors"
    assert (tmp_path / "capture" / gradient).read_bytes() == (
        tmp_path / "independent" / gradient
    ).read_bytes()
