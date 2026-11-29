"""Synthetic recurrence tested with a separate scalar analytic oracle."""

import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from research.cachegrad.segmented import State, segmented


PARAMS = [0.28, -0.31, 0.63, 0.53, -0.24]


def transition(params, state, block, *, isolate=True):
    a, b, mix, prefix, readout = params
    hidden, previous, trace = state.tensors
    first, end = block
    assert state.metadata == first
    # New Python wrapper keeps slice assignment from rebinding the saved state.
    history = mx.array(previous) if isolate else previous
    ys = []
    for pos in range(first, end):
        token = ((pos * 3) % 11 - 5) / 7.0
        h = mx.tanh(a * hidden + b * history[0] + mix * token + (prefix if pos == 0 else 0))
        trace = 0.91 * trace + 0.04 * h + (0.3 * prefix if pos == 0 else 0)
        ys.append(readout * h + mix * history[1] + 0.2 * h * history[0] + 0.15 * trace)
        history[1:] = history[:1]
        history[:1] = mix * h + token
        hidden = h
    return State((hidden, history, trace), end), mx.stack(ys)


def oracle(params, length):
    # Float64 scalar forward sensitivities, derived directly for each step.
    a, b, mix, prefix, readout = params
    ea, eb, em, ep, er = np.eye(5)
    h, u, v, trace = 0.17, -0.2, 0.13, 1.5
    dh, du, dv, dt = np.zeros((4, 5))
    values, jac = [], []
    for pos in range(length):
        token = ((pos * 3) % 11 - 5) / 7.0
        z = np.tanh(a * h + b * u + mix * token + (prefix if pos == 0 else 0))
        dz = (1 - z * z) * (ea * h + a * dh + eb * u + b * du + em * token + ep * (pos == 0))
        trace = 0.91 * trace + 0.04 * z + 0.3 * prefix * (pos == 0)
        dt = 0.91 * dt + 0.04 * dz + 0.3 * ep * (pos == 0)
        values.append(readout * z + mix * v + 0.2 * z * u + 0.15 * trace)
        jac.append(er * z + readout * dz + em * v + mix * dv + 0.2 * (dz * u + z * du) + 0.15 * dt)
        h, u, v = z, mix * z + token, u
        dh, du, dv = dz, em * z + mix * dz, du
    return np.array(values), np.array(jac)


def initial_state():
    return State((mx.array(0.17), mx.array([-0.2, 0.13]), mx.array(1.5)), 0)


def experiment(length, size):
    blocks = [(i, min(i + size, length)) for i in range(0, length, size)]
    weights = np.array([0.0 if i < size else (-1) ** i * (0.4 + i / 20) for i in range(length)])
    if len(blocks) == 1:
        weights[1:] = [(-1) ** i * (0.4 + i / 20) for i in range(1, length)]
    y, jac = oracle(PARAMS, length)
    expected = weights @ jac
    parameters = [mx.array(p) for p in PARAMS]
    cot = mx.array(weights.astype(np.float32))
    finite_differences = []
    for i in range(len(PARAMS)):
        delta = np.eye(5)[i] * 1e-5
        hi, _ = oracle(np.array(PARAMS) + delta, length)
        lo, _ = oracle(np.array(PARAMS) - delta, length)
        finite_differences.append(weights @ (hi - lo) / (2e-5))
    np.testing.assert_allclose(finite_differences, expected, rtol=2e-8, atol=2e-10)

    def whole(*p, detach=False):
        state, predictions = initial_state(), []
        for block in blocks:
            state, scores = transition(p, state, block)
            predictions.append(scores)
            if detach:
                state = State(tuple(mx.stop_gradient(x) for x in state.tensors), state.metadata)
        return [mx.concatenate(predictions)]

    direct_y, direct_g = mx.vjp(whole, parameters, [cot])
    seg_y, seg_g, stats = segmented(transition, parameters, initial_state(), blocks, cot)
    detached_y, detached_g = mx.vjp(lambda *p: whole(*p, detach=True), parameters, [cot])
    checks = [(direct_y[0], direct_g), (seg_y, seg_g)]
    for scores, gradients in checks:
        np.testing.assert_allclose(scores.tolist(), y, rtol=3e-6, atol=3e-7)
        np.testing.assert_allclose([v.item() for v in gradients], expected, rtol=3e-5, atol=4e-7)
    np.testing.assert_array_equal(detached_y[0].tolist(), direct_y[0].tolist())
    if len(blocks) > 1:
        assert abs(expected[3]) > 1e-5
        assert detached_g[3].item() == 0.0
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(
                [v.item() for v in detached_g], expected, rtol=3e-5, atol=4e-7
            )
        assert stats["midpoint_calls"] >= 1
        assert stats["vjp_calls"] == len(blocks)
    return {
        "length": length,
        "size": size,
        "weights": weights.tolist(),
        "float64_scores": y.tolist(),
        "direct_scores": direct_y[0].tolist(),
        "segmented_scores": seg_y.tolist(),
        "float64_gradient": expected.tolist(),
        "finite_differences": finite_differences,
        "direct_gradient": [v.item() for v in direct_g],
        "segmented_gradient": [v.item() for v in seg_g],
        "detached_gradient": [v.item() for v in detached_g],
        "sweep": stats,
    }


CASES = [(3, 3), (5, 1), (9, 2), (11, 3), (17, 4), (31, 1), (37, 7), (65, 8)]


@pytest.mark.parametrize("length,size", CASES)
def test_state_gradients(length, size):
    experiment(length, size)


def test_mutating_cache_wrapper_isolated():
    parameters = [mx.array(p) for p in PARAMS]
    before = initial_state()
    before_values = before.tensors[1].tolist()
    first, score = transition(parameters, before, (0, 2))
    again, replayed = transition(parameters, before, (0, 2))
    assert before.tensors[1].tolist() == before_values
    assert first.tensors[1].tolist() == again.tensors[1].tolist()
    assert score.tolist() == replayed.tolist()
    transition(parameters, before, (0, 2), isolate=False)
    assert before.tensors[1].tolist() != before_values


if __name__ == "__main__":
    test_mutating_cache_wrapper_isolated()
    records = [experiment(*case) for case in CASES]
    Path("research/cachegrad/results/state.json").write_text(json.dumps(records, indent=2) + "\n")
