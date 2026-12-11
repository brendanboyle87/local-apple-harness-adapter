from contextlib import nullcontext
from types import SimpleNamespace

import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache  # noqa: E402

from apple_harness_adapter.backends.inkling import InklingPiPolicy  # noqa: E402
from apple_harness_adapter.backends.inkling_journal import (  # noqa: E402
    JournaledTurn,
    JournalPrefill,
)
from apple_harness_adapter.backends.inkling_score import (  # noqa: E402
    CachedScoringDrift,
    CachedTurn,
    PromptPrefix,
)
from apple_harness_adapter.telemetry import MODEL_REQUEST  # noqa: E402
from apple_harness_adapter.trace import Turn  # noqa: E402


class CumulativePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = mx.array(0.07)

    @staticmethod
    def make_cache():
        return [CacheList(KVCache(), ArraysCache(1))]

    def __call__(self, ids, cache=None):
        previous = 0.0 if cache is None or cache[0][0].keys is None else cache[0][0].keys
        signal = mx.cumsum(ids * self.weight, axis=-1) + previous
        if cache is not None:
            cache[0][0].keys = signal[:, -1:]
            cache[0][0].offset += ids.shape[1]
        return mx.stack([signal, -signal], axis=-1)


@pytest.mark.parametrize(("block", "repeats"), [(1, 1), (3, 1), (1, 40)])
def test_cache_backward_propagates_through_recomputed_prefix_and_blocks(block, repeats):
    model = CumulativePolicy()
    policy = SimpleNamespace(model=model, prefill_step_size=2)
    prompt = (1, 2, 3, 1, 2, 3)
    completion = (1, 1, 0, 1, 0, 1, 0, 1) * repeats
    temperature = 0.8
    advantage = 0.7

    def dense_scores():
        logits = model(mx.array((prompt + completion)[:-1])[None, :])[0, len(prompt) - 1 :]
        scaled = logits / temperature
        chosen = mx.take_along_axis(scaled, mx.array(completion)[:, None], axis=-1)[:, 0]
        return chosen - mx.logsumexp(scaled, axis=-1)

    turn = Turn(prompt, completion, tuple(dense_scores().tolist()), temperature)
    _, reference = nn.value_and_grad(model, lambda: -advantage * dense_scores().sum())()
    result, drift, gradient = CachedTurn(policy, turn, block).loss_and_grad(advantage, 0.001)
    assert result == pytest.approx(-advantage * len(completion))
    assert drift < 0.001
    assert gradient["weight"].item() == pytest.approx(reference["weight"].item(), rel=1e-5)
    assert model.weight.item() == pytest.approx(0.07)

    invalid = Turn(prompt, completion, (-20.0,) * len(completion), temperature)
    with pytest.raises(CachedScoringDrift):
        CachedTurn(policy, invalid, block).loss_and_grad(advantage, 0.001)


def test_reused_prompt_prefix_is_still_differentiated(monkeypatch):
    model = CumulativePolicy()
    policy = SimpleNamespace(model=model, prefill_step_size=2)
    prefix = PromptPrefix(policy.prefill_step_size)
    first = Turn((1, 2, 3, 4, 5), (1,), (-1.0,), 1.0)
    CachedTurn(policy, first, 1, prefill=prefix).logprobs()

    second = Turn((1, 2, 3, 4, 6), (0, 1, 0, 1), (-1.0,) * 4, 1.0)
    exact = CachedTurn(policy, second, 1).logprobs()
    second = Turn(second.prompt_token_ids, second.completion_token_ids, tuple(exact.tolist()), 1.0)
    baseline = CachedTurn(policy, second, 1).loss_and_grad(0.7, 0.001)
    scorer = CachedTurn(policy, second, 1, prefill=prefix)
    transition = scorer._transition
    traversed = []

    def capture(state, tensors, span):
        traversed.append(span[0])
        return transition(state, tensors, span)

    monkeypatch.setattr(scorer, "_transition", capture)
    assert mx.array_equal(scorer.logprobs(), exact).item()
    assert traversed == [4, 5, 6, 7]
    reused = scorer.loss_and_grad(0.7, 0.001)
    assert reused[:2] == baseline[:2]
    assert mx.array_equal(reused[2]["weight"], baseline[2]["weight"]).item()
    assert prefix.match((1, 2, 9, 4, 6)) == (0, None)


def test_sampler_reuses_full_prefill_chunk_with_identical_rng():
    policy = InklingPiPolicy.__new__(InklingPiPolicy)
    policy.model = CumulativePolicy()
    policy.prefill_step_size = 2
    policy.sampling_key = mx.random.key(42)
    policy.is_stop_token = lambda _: False
    prompts = ([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 7, 8], [9, 2, 3, 4, 7, 8])
    baseline = [policy.sample(prompt, 2, 1.0) for prompt in prompts]

    policy.sampling_key = mx.random.key(42)
    reused_counts = []
    with policy.reuse_prompt_prefill():
        for prompt, expected in zip(prompts, baseline, strict=True):
            request = SimpleNamespace()
            handle = MODEL_REQUEST.set(request)
            try:
                assert policy.sample(prompt, 2, 1.0) == expected
            finally:
                MODEL_REQUEST.reset(handle)
            reused_counts.append(request.prefill_reused_tokens)
            assert request.prefill_processed_tokens + request.prefill_reused_tokens == len(prompt)
    assert reused_counts == [0, 4, 0]


@pytest.mark.parametrize("early_stop", [False, True])
def test_live_sampler_capture_preserves_rng_and_survives_reopening(tmp_path, early_stop):
    class RollingPolicy(CumulativePolicy):
        @staticmethod
        def make_cache():
            cache = RotatingKVCache(4)
            cache.step = 4
            return [CacheList(cache, ArraysCache(1))]

        def __call__(self, ids, cache):
            signal = ids * self.weight
            values = mx.stack((signal, -signal / 2), axis=-1)[..., None]
            values = values.astype(mx.bfloat16).transpose(0, 2, 1, 3)
            kv, conv = cache[0].caches
            if conv[0] is not None:
                signal = signal + conv[0].sum()
            keys, _ = kv.update_and_fetch(values, values)
            signal = signal + keys.sum()
            conv[0] = values[:, :, -1:, :]
            return mx.stack((signal, -signal), axis=-1)

    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        policy = InklingPiPolicy.__new__(InklingPiPolicy)
        policy.model, policy.prefill_step_size = RollingPolicy(), 4
        policy.is_stop_token = lambda _: early_stop
        prompts = ([1, 2, 0, 1, 2, 1, 0, 3, 1], [1, 2, 0, 1, 2, 1, 0, 3, 2])
        policy.sampling_key = mx.random.key(42)
        with policy.reuse_prompt_prefill():
            expected = [policy.sample(prompt, 37, 1.0) for prompt in prompts]
        expected_key = policy.sampling_key
        policy.sampling_key = mx.random.key(42)
        directory = tmp_path / "capture"
        with policy.decode_capture(directory), policy.reuse_prompt_prefill():
            captured = [policy.sample(prompt, 37, 1.0) for prompt in prompts]
        assert captured == expected
        assert mx.array_equal(policy.sampling_key, expected_key).item()
        assert all(len(row.completion_token_ids) == (1 if early_stop else 37) for row in captured)

        with policy.decode_capture(directory) as capture, policy.scoring():
            capture.checkpoints.for_span = lambda *_: nullcontext()
            for turn in captured:
                loss, drift, gradient = JournaledTurn(policy, turn).loss_and_grad(0.7, 0.0)
                observed_loss, observed_drift, observed, _, _ = policy.cached_gradient(
                    turn, 0.7, 1, 0.0
                )
                assert (observed_loss, observed_drift) == (loss, drift)
                assert mx.array_equal(
                    gradient["weight"].view(mx.uint32), observed["weight"].view(mx.uint32)
                ).item()
            assert capture.metrics()["decode_capture_turns"] == 2
    finally:
        mx.set_default_device(device)


@pytest.mark.parametrize("cache_dtype", [mx.float32, mx.bfloat16])
def test_cache_journal_reconstructs_growing_and_wrapped_cache(cache_dtype):
    class CachePolicy(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = mx.array(0.07)

        @staticmethod
        def make_cache():
            full, sliding = KVCache(), RotatingKVCache(4)
            full.step = sliding.step = 4
            return [CacheList(cache, ArraysCache(1)) for cache in (full, sliding)]

        def __call__(self, ids, cache):
            values = (ids * self.weight).astype(cache_dtype)[:, None, :, None]
            terms = []
            for kv, conv in (visit.caches for visit in cache):
                keys, _ = kv.update_and_fetch(values, values)
                terms.append(keys.sum())
                conv[0] = values[:, :, -1:, :]
            signal = ids * self.weight + sum(terms)
            return mx.stack((signal, -signal), axis=-1)

    policy = InklingPiPolicy.__new__(InklingPiPolicy)
    policy.prefill_step_size = 4
    policy.model = CachePolicy()
    prompt = (1, 2, 3, 1, 2, 3, 1, 0, 3)
    completion = (1, 1, 0, 1, 0, 1, 0, 1) * 5
    placeholder = Turn(prompt, completion, (-1.0,) * len(completion), 0.8)
    scores = CachedTurn(policy, placeholder, 1).logprobs()
    turn = Turn(prompt, completion, tuple(scores.tolist()), 0.8)
    expected = CachedTurn(policy, turn, 1).loss_and_grad(0.7, 0.0)
    result = JournaledTurn(policy, turn).loss_and_grad(0.7, 0.0)
    assert result[:2] == expected[:2]
    assert mx.array_equal(result[2]["weight"], expected[2]["weight"]).item()


def test_journal_prefill_reuses_only_matching_chunks_and_preserves_their_gradients(monkeypatch):
    policy = SimpleNamespace(model=CumulativePolicy(), prefill_step_size=2)
    prefix = JournalPrefill(policy.prefill_step_size)
    completion = (1, 1, 0, 1)
    cases = (
        ((1, 2, 3, 4, 5), (2, 2)),
        ((1, 2, 3, 4, 6), (1, 1)),
        ((1, 2, 7, 4, 6), (1, 2)),
    )
    for prompt, expected_prefill_calls in cases:
        placeholder = Turn(prompt, completion, (-1.0,) * len(completion), 0.8)
        scores = CachedTurn(policy, placeholder, 1).logprobs()
        turn = Turn(prompt, completion, tuple(scores.tolist()), 0.8)
        expected = JournaledTurn(policy, turn).loss_and_grad(0.7, 0.001)
        scorer = JournaledTurn(policy, turn, journal_prefill=prefix)
        transition = scorer._transition
        prefill_calls = []

        def record(state, tensors, span):
            if span[2] is None:
                prefill_calls.append(span[0])
            return transition(state, tensors, span)

        monkeypatch.setattr(scorer, "_transition", record)
        observed = scorer.loss_and_grad(0.7, 0.001)
        assert observed[:2] == expected[:2]
        assert mx.array_equal(observed[2]["weight"], expected[2]["weight"]).item()
        assert (prefill_calls.count(0), prefill_calls.count(2)) == expected_prefill_calls


def test_long_prompt_exact_score_and_gradient_after_six_reused_chunks(tmp_path):
    # Exercise authentic prefill lengths with a scalar recurrent model. The real
    # reduced Inkling decoder and its checkpoint outputs are tested separately.
    policy = InklingPiPolicy.__new__(InklingPiPolicy)
    policy.model = CumulativePolicy()
    policy.model.weight = mx.array(0.00001)
    policy.sampling_key = mx.random.key(123)
    policy.is_stop_token = lambda _: False
    prompt = [1, 2, 0] * 5032
    with policy.decode_capture(tmp_path) as capture, policy.scoring():
        capture.checkpoints.for_span = lambda *_: nullcontext()
        for length in (14235, 15094):
            turn = policy.sample(prompt[:length], 8, 1.0)
            assert CachedTurn(policy, turn, 1).logprobs().tolist() == list(turn.old_logprobs)
            expected = JournaledTurn(policy, turn).loss_and_grad(0.7, 0.0)
            result = policy.cached_gradient(turn, 0.7, 1, 0.0)
            assert result[:2] == expected[:2]
            assert mx.array_equal(result[2]["weight"], expected[2]["weight"]).item()
    assert capture.scored_tokens == 16
