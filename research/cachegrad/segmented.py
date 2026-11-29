"""A deterministic cache transition and an explicit MLX reverse sweep."""

from dataclasses import dataclass
from time import perf_counter

import mlx.core as mx


@dataclass(frozen=True)
class State:
    tensors: tuple
    metadata: object = None

    @property
    def nbytes(self):
        return sum(tensor.nbytes for tensor in self.tensors)


def segmented(transition, parameters, initial, blocks, weights, *, save_every_boundary=False):
    """Return block scores, parameter gradients, and measured replay work."""
    metrics = dict(
        forward_calls=0,
        midpoint_calls=0,
        vjp_calls=0,
        recomputed_tokens=0,
        checkpoint_peak_bytes=0,
        checkpoint_peak_count=0,
        cache_peak_bytes=0,
        cache_adjoint_peak_bytes=0,
    )

    def observe(state, saved):
        checkpoint_bytes = sum(boundary.nbytes for boundary in saved)
        metrics["checkpoint_peak_bytes"] = max(metrics["checkpoint_peak_bytes"], checkpoint_bytes)
        metrics["checkpoint_peak_count"] = max(metrics["checkpoint_peak_count"], len(saved))
        current_bytes = 0 if any(state is boundary for boundary in saved) else state.nbytes
        metrics["cache_peak_bytes"] = max(
            metrics["cache_peak_bytes"], checkpoint_bytes + current_bytes
        )

    def advance(state, block, kind):
        result, scores = transition(parameters, state, block)
        metrics[kind] += 1
        if kind == "midpoint_calls":
            metrics["recomputed_tokens"] += block[1] - block[0]
        return result, scores

    started = perf_counter()
    state = initial
    predictions, boundaries = [], []
    for block in blocks:
        if save_every_boundary:
            boundaries.append(state)
        state, scores = advance(state, block, "forward_calls")
        mx.eval(state.tensors, scores)
        observe(state, boundaries if save_every_boundary else (initial,))
        predictions.append(scores)
    del state
    scores = mx.concatenate(predictions)
    mx.eval(scores)
    metrics["forward_seconds"] = perf_counter() - started
    metrics["forward_peak_mlx_bytes"] = mx.get_peak_memory()
    metrics["active_after_forward_mlx_bytes"] = mx.get_active_memory()

    totals = [mx.zeros_like(p).astype(mx.float32) for p in parameters]
    count = len(parameters)

    def reverse(lo, hi, state, saved, downstream):
        nonlocal totals
        if hi - lo > 1:
            mid = (lo + hi) // 2
            midpoint = state
            for block in blocks[lo:mid]:
                midpoint, _ = advance(midpoint, block, "midpoint_calls")
                mx.eval(midpoint.tensors)
                observe(midpoint, saved)
            downstream = reverse(mid, hi, midpoint, (*saved, midpoint), downstream)
            del midpoint
            return reverse(lo, mid, state, saved, downstream)

        block = blocks[lo]

        def replay(*primals):
            after, values = transition(
                primals[:count], State(primals[count:], state.metadata), block
            )
            return [values, *after.tensors] if downstream is not None else [values]

        first, end = block[:2]
        metrics["vjp_calls"] += 1
        metrics["recomputed_tokens"] += end - first
        # An all-zero prefix score still receives the adjoints of later cache readers.
        cotangents = [weights[first:end]]
        if downstream is not None:
            cotangents.extend(downstream)
        replayed, grads = mx.vjp(replay, [*parameters, *state.tensors], cotangents)
        totals = [
            total + grad.astype(mx.float32)
            for total, grad in zip(totals, grads[:count], strict=True)
        ]
        incoming = grads[count:]
        mx.eval(replayed, totals, incoming)
        metrics["cache_adjoint_peak_bytes"] = max(
            metrics["cache_adjoint_peak_bytes"],
            sum(x.nbytes for x in incoming) + sum(x.nbytes for x in cotangents[1:]),
        )
        return incoming

    started = perf_counter()
    if save_every_boundary:
        downstream = None
        for i in reversed(range(len(blocks))):
            downstream = reverse(i, i + 1, boundaries.pop(), (), downstream)
    else:
        reverse(0, len(blocks), initial, (initial,), None)
    mx.synchronize()
    metrics["backward_seconds"] = perf_counter() - started
    return scores, totals, metrics
