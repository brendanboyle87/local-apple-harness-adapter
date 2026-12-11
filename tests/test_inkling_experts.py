import pytest

pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm.layers.moe import QuantizedSwitchLinear, _gather_sort  # noqa: E402
from mlx_lm.models.inkling2 import layers  # noqa: E402

from apple_harness_adapter.backends.inkling import InklingPiPolicy  # noqa: E402
from apple_harness_adapter.backends.inkling_experts import (  # noqa: E402
    quantized_gate_up,
    sorted_dispatch,
)


@pytest.mark.skipif(not mx.metal.is_available(), reason="Reproduces Metal's BF16 fan-out")
@pytest.mark.parametrize("sorted_path", [False, True])
def test_expert_fanout_matches_fp32_sum_and_preserves_forward(sorted_path):
    with mx.stream(mx.gpu):
        width, fanout = 64, 8
        x = mx.ones((1, 8 if sorted_path else 1, 1, 1, width), mx.bfloat16)
        cyclic = mx.arange(fanout, dtype=mx.uint32)[None, :] + mx.arange(x.shape[1])[:, None]
        indices = (cyclic % fanout)[None].astype(mx.uint32)
        signed = mx.array([128, 0.25, -128, 0.5, 0.125, -0.5, 0.25, -0.125])
        rows = mx.broadcast_to(signed[None, :, None, None], (x.shape[1], fanout, 1, width))
        if sorted_path:

            def original(value):
                return _gather_sort(value, indices)[0]

            def fixed(value):
                return sorted_dispatch(value, indices)[0]

            inverse = _gather_sort(x, indices)[2]
            cotangent = rows.reshape(-1, 1, width)[mx.argsort(inverse)].astype(mx.bfloat16)
        else:
            linear = QuantizedSwitchLinear(width, width, fanout, bias=False)
            # Identity experts make the analytical input derivative exact even
            # through the quantized matmul's per-expert output rounding.
            packed = np.zeros((fanout, width, width // 8), dtype=np.uint32)
            for coordinate in range(width):
                packed[:, coordinate, coordinate // 8] = 1 << (4 * (coordinate % 8))
            linear.weight = mx.array(packed)
            linear.scales = mx.ones((fanout, width, 1), mx.bfloat16)
            linear.biases = mx.zeros_like(linear.scales)

            def original(value):
                return linear(value, indices)

            def fixed(value):
                return quantized_gate_up(linear, type(linear).__call__, value, indices)

            cotangent = rows[None].astype(mx.bfloat16)
        expected = rows.sum(axis=1).reshape(x.shape).astype(mx.bfloat16)
        assert mx.array_equal(original(x), fixed(x)).item()
        samples = [mx.vjp(fixed, [x], [cotangent])[1][0] for _ in range(4)]
        mx.eval(samples)
        assert all(mx.array_equal(sample, expected).item() for sample in samples)


def test_deterministic_expert_scope_restores_the_sampler_path_after_interruption(tmp_path):
    policy = InklingPiPolicy.__new__(InklingPiPolicy)
    policy.prefill_step_size = 2048
    stock_sort = layers._gather_sort
    stock_quantized = QuantizedSwitchLinear.__call__
    with pytest.raises(KeyboardInterrupt):
        with policy.decode_capture(tmp_path), policy.scoring():
            assert layers._gather_sort is sorted_dispatch
            assert QuantizedSwitchLinear.__call__ is not stock_quantized
            assert policy._journal_prefill.step_size == 2048
            raise KeyboardInterrupt
    assert layers._gather_sort is stock_sort
    assert QuantizedSwitchLinear.__call__ is stock_quantized
    assert policy._journal_prefill is None
    assert policy._decode_capture is None
