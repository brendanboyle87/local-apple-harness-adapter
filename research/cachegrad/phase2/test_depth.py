import mlx.core as mx
import numpy as np

from research.cachegrad.models import (
    TINY_TOLERANCES,
    assert_agreement,
    capture,
    tiny_problem,
    to_host,
)
from research.cachegrad.phase2.depth import DepthProblem


def test_layer_replay_preserves_cache_snapshots_and_prefix_gradient():
    base = tiny_problem(273, 7, 128, 1)
    p = DepthProblem(
        base.model,
        base.tokens,
        base.targets,
        base.weights,
        base.start,
        base.blocks,
        base.temperature,
    )
    state = capture(p.model.make_cache())
    state, _ = p.transition(p.parameters, state, p.blocks[0], "fp32")
    mx.eval(state.tensors)
    original = [np.array(value) for value in state.tensors]
    replayed, _ = p.depth_transition(p.parameters, state, p.blocks[1], "fp32")
    repeated, _ = p.depth_transition(p.parameters, state, p.blocks[1], "fp32")
    for before, now in zip(original, state.tensors, strict=True):
        np.testing.assert_array_equal(before, np.array(now))
    for a, b in zip(replayed.tensors, repeated.tensors, strict=True):
        np.testing.assert_array_equal(np.array(a), np.array(b))

    ref = to_host(*p.run("unsegmented"))
    name = "model.embed_tokens.weight"
    assert np.linalg.norm(ref[1][name][3]) > 1e-4
    for method in ("slab_depth", "cached_depth"):
        actual = to_host(*p.run(method))
        assert_agreement(actual, ref, np.array(p.weights), **TINY_TOLERANCES)
        np.testing.assert_allclose(actual[1][name][3], ref[1][name][3], atol=2e-6, rtol=4e-4)
