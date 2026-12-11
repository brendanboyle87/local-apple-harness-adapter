"""Deterministic input gradients for Inkling’s frozen expert projections."""

from contextlib import contextmanager

import mlx.core as mx
from mlx_lm.layers.moe import QuantizedSwitchLinear
from mlx_lm.models.inkling2 import layers


def sorted_dispatch(x, indices):
    """Use the original sorted gather in forward and reduce in token order in reverse."""
    fanout = indices.shape[-1]
    flat_indices = indices.flatten()
    order = mx.argsort(flat_indices)
    inverse = mx.argsort(order)

    @mx.custom_function
    def dispatch(flat):
        return flat[order // fanout]

    @dispatch.vjp
    def pullback(flat, cotangent, _):
        by_slot = cotangent[inverse].reshape(flat.shape[0], fanout, *flat.shape[1:])
        return by_slot.astype(mx.float32).sum(axis=1).astype(flat.dtype)

    return dispatch(x.flatten(0, -3)), flat_indices[order], inverse


def quantized_gate_up(linear, original, x, indices, sorted_indices=False):
    """Reduce the native transpose QMM’s unsorted expert contributions in FP32."""
    if sorted_indices or x.shape[:-2] != (*indices.shape[:-1], 1):
        return original(linear, x, indices, sorted_indices=sorted_indices)

    @mx.custom_function
    def dispatch(value):
        return original(linear, value, indices)

    @dispatch.vjp
    def pullback(value, cotangent, _):
        contributions = mx.gather_qmm(
            cotangent,
            linear.weight,
            linear.scales,
            linear.get("biases"),
            rhs_indices=indices,
            transpose=False,
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
            global_scale=linear.global_scale,
        )
        return contributions.astype(mx.float32).sum(axis=-3, keepdims=True).astype(value.dtype)

    return dispatch(x)


@contextmanager
def expert_vjp():
    old_sort = layers._gather_sort
    old_linear = QuantizedSwitchLinear.__call__

    def forward(linear, x, indices, sorted_indices=False):
        return quantized_gate_up(linear, old_linear, x, indices, sorted_indices)

    layers._gather_sort = sorted_dispatch
    QuantizedSwitchLinear.__call__ = forward
    try:
        yield
    finally:
        layers._gather_sort = old_sort
        QuantizedSwitchLinear.__call__ = old_linear
