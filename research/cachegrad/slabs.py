"""Replay with one sealed full-attention KV history and bounded-state snapshots."""

from time import perf_counter

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from .segmented import State


def slabbed(
    problem,
    normalization,
    capture,
    *,
    use_views=False,
    profile_backward=False,
    backward_transition=None,
):
    """Use one final append-only buffer per full KV tensor, indexed by block ranges."""
    backward_transition = backward_transition or problem.transition
    parameters = problem.parameters
    count = len(parameters)
    cache = problem.model.make_cache()
    full = {str(i) for i, part in enumerate(cache) if type(part) is KVCache}
    if not full:
        raise ValueError("The slab experiment requires append-only KVCache")

    state = capture(cache)
    del cache
    predictions, boundaries = [], []
    started = perf_counter()
    for block in problem.blocks:
        # Save the original state layout and shapes without keeping full KV arrays.
        names, _ = state.metadata
        tensors, capacities = [], {}
        for name, value in zip(names, state.tensors, strict=True):
            if name.partition(".")[0] in full:
                capacities[name] = value.shape[2]
                tensors.append(None)
            else:
                tensors.append(value)
        boundaries.append((tensors, state.metadata, capacities))
        state, scores = problem.transition(parameters, state, block, normalization)
        mx.eval(state.tensors, scores)
        predictions.append(scores)

    names, _ = state.metadata
    bank = {
        name: value
        for name, value in zip(names, state.tensors, strict=True)
        if name.partition(".")[0] in full
    }
    del state
    scores = mx.concatenate(predictions)
    mx.eval(scores)
    bank_bytes = sum(x.nbytes for x in bank.values())
    bounded_bytes = sum(x.nbytes for tensors, _, _ in boundaries for x in tensors if x is not None)
    metrics = dict(
        forward_calls=len(problem.blocks),
        midpoint_calls=0,
        vjp_calls=len(problem.blocks),
        recomputed_tokens=problem.tokens.size,
        checkpoint_peak_bytes=bank_bytes + bounded_bytes,
        checkpoint_peak_count=len(boundaries),
        full_kv_bank_bytes=bank_bytes,
        bounded_checkpoint_bytes=bounded_bytes,
        cache_adjoint_peak_bytes=0,
        replay_prefix_operand_bytes=0,
        replay_padding_output_bytes=0,
        forward_seconds=perf_counter() - started,
        forward_peak_mlx_bytes=mx.get_peak_memory(),
        active_after_forward_mlx_bytes=mx.get_active_memory(),
    )

    totals = [mx.zeros_like(p).astype(mx.float32) for p in parameters]
    downstream = None
    phases = []
    started = perf_counter()
    for index in reversed(range(len(problem.blocks))):
        block = problem.blocks[index]
        first, end = block
        if profile_backward:
            prefix_start = begin_phase()
        saved, metadata, capacities = boundaries.pop()
        names, _ = metadata
        tensors = []
        for name, value in zip(names, saved, strict=True):
            if value is None:
                capacity = capacities[name]
                if use_views:
                    # The native update writes the new interval before exposing
                    # any keys or values. Later slots remain outside attention.
                    value = bank[name][..., :capacity, :]
                else:
                    padding = [(0, 0), (0, 0), (0, capacity - first), (0, 0)]
                    value = mx.pad(bank[name][..., :first, :], padding)
                    if capacity > first:
                        metrics["replay_padding_output_bytes"] += value.nbytes
                metrics["replay_prefix_operand_bytes"] += value.nbytes
            tensors.append(value)
        mx.eval(tensors)
        if profile_backward:
            prefix_phase = end_phase(prefix_start)
            vjp_start = begin_phase()

        def replay(*primals):
            after, selected = backward_transition(
                primals[:count], State(primals[count:], metadata), block, normalization
            )
            return [selected, *after.tensors] if downstream is not None else [selected]

        cotangents = [problem.weights[first:end], *(downstream or ())]
        values, gradients = mx.vjp(replay, [*parameters, *tensors], cotangents)
        totals = [
            total + grad.astype(mx.float32)
            for total, grad in zip(totals, gradients[:count], strict=True)
        ]
        incoming = gradients[count:]
        mx.eval(values, totals, incoming)
        if profile_backward:
            vjp_phase = end_phase(vjp_start)
            # Unwritten full-cache slots must have zero adjoints even though the
            # view may contain future tokens there. Check outside the timed phase.
            unused = [
                mx.max(mx.abs(grad[..., first:, :]))
                for name, grad in zip(names, incoming, strict=True)
                if capacities.get(name, first) > first
            ]
            phases.append(
                {
                    "block": [first, end],
                    "prefix": prefix_phase,
                    "vjp": vjp_phase,
                    "replay_score_max_absolute": mx.max(
                        mx.abs(values[0] - predictions[index])
                    ).item(),
                    "unused_kv_adjoint_max_absolute": max(
                        (value.item() for value in unused), default=0.0
                    ),
                }
            )
        metrics["cache_adjoint_peak_bytes"] = max(
            metrics["cache_adjoint_peak_bytes"],
            sum(t.nbytes for t in incoming) + sum(t.nbytes for t in downstream or ()),
        )
        downstream = incoming
    mx.synchronize()
    metrics["backward_seconds"] = perf_counter() - started
    if profile_backward:
        metrics["backward_phases"] = phases
    return scores, totals, metrics


def begin_phase():
    mx.synchronize()
    active = mx.get_active_memory()
    mx.reset_peak_memory()
    return active, perf_counter()


def end_phase(start):
    entry, started = start
    mx.synchronize()
    active = mx.get_active_memory()
    return {
        "entry_bytes": entry,
        "active_end_bytes": active,
        "peak_bytes": max(entry, active, mx.get_peak_memory()),
        "seconds": perf_counter() - started,
    }
