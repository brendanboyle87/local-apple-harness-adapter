import mlx.core as mx
import numpy as np
import pytest

from research.cachegrad.models import (
    TINY_TOLERANCES,
    assert_agreement,
    comparison,
    tiny_problem,
    to_host,
)


@pytest.mark.parametrize("config", [(6, 5, 2, 1), (17, 7, 6, 3), (41, 11, 7, 4), (273, 7, 128, 1)])
def test_tiny(config):
    p = tiny_problem(*config)
    weights = np.array(p.weights)
    results = {
        m: to_host(*p.run(m))
        for m in (
            "dense",
            "checkpointed",
            "unsegmented",
            "segmented",
            "flat_snapshots",
            "slabbed",
            "slab_views",
            "detached",
        )
    }
    direct = results["unsegmented"]
    for method in ("segmented", "flat_snapshots", "slabbed", "slab_views"):
        assert_agreement(results[method], direct, weights, **TINY_TOLERANCES)
    assert_agreement(results["checkpointed"], results["dense"], weights, **TINY_TOLERANCES)
    name = "model.embed_tokens.weight"
    prefix = direct[1][name][3]
    assert np.linalg.norm(prefix) > 1e-4
    for method in ("segmented", "slabbed", "slab_views"):
        assert comparison(results[method][1][name][3], prefix)["relative_l2"] < 4e-4
    assert results["slabbed"][2]["midpoint_calls"] == 0
    assert results["slabbed"][2]["recomputed_tokens"] == p.tokens.size
    assert results["slab_views"][2]["replay_padding_output_bytes"] == 0
    if config[0] > 256:
        _, _, profile = p.run("slab_views", profile_backward=True)
        phases = profile["backward_phases"]
        assert len(phases) == len(p.blocks)
        assert max(phase["unused_kv_adjoint_max_absolute"] for phase in phases) == 0
        assert (
            max(phase["replay_score_max_absolute"] for phase in phases)
            <= TINY_TOLERANCES["score_atol"]
        )
    np.testing.assert_array_equal(results["detached"][0], direct[0])
    np.testing.assert_array_equal(results["detached"][1][name][3], np.zeros_like(prefix))
    with pytest.raises(AssertionError):
        assert_agreement(results["detached"], direct, weights, **TINY_TOLERANCES)


def test_mlx_lm_boundary_isolates_slice_updates_and_integer_metadata():
    from mlx_lm.models.cache import ArraysCache, RotatingKVCache

    from research.cachegrad.models import capture, restore

    def fresh():
        return [RotatingKVCache(max_size=4), ArraysCache(1)]

    def update(cache, first, end):
        keys = mx.arange(first + 1, end + 1, dtype=mx.float32).reshape(1, 1, -1, 1)
        return cache[0].update_and_fetch(keys, keys * 2)

    live = fresh()
    update(live, 0, 3)
    live[1].cache[0] = mx.array([[1.0, 2.0]])
    live[1].lengths = mx.array([4], dtype=mx.int32)
    boundary = capture(live)
    assert len(boundary.tensors) == 3
    assert any(
        isinstance(value, mx.array) and value.dtype == mx.int32 for _, value in boundary.metadata[1]
    )
    original = [a.tolist() for a in boundary.tensors]

    def replay(cache):
        updates = [update(cache, 3, 4), update(cache, 4, 5), update(cache, 5, 6)]
        return [[a.tolist() for a in values] for values in updates]

    restored = restore(fresh(), boundary)
    restored[1].cache[0][0, 0] = -1
    assert replay(live) == replay(restored) == replay(restore(fresh(), boundary))
    assert [a.tolist() for a in boundary.tensors] == original
    assert restored[0].offset == live[0].offset == 6
