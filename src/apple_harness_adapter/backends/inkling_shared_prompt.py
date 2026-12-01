"""Reuse prompt gradients across consecutive one-token Inkling scoring turns."""

from dataclasses import dataclass

import mlx.core as mx

from ..checkpoint import SharedPromptProgress
from .inkling_journal import JournaledTurn
from .inkling_score import _CacheState


@dataclass(slots=True)
class _OpenPromptChunk:
    tokens: tuple[int, ...]
    scorer: JournaledTurn
    span: tuple[int, int, None]
    state: _CacheState
    cotangent: dict | None = None


def _add_cache_gradient(chunk: _OpenPromptChunk, gradient: dict, weight: float = 1.0) -> None:
    existing = chunk.cotangent
    if existing is None:
        chunk.cotangent = {
            name: weight * value.astype(mx.float32) for name, value in gradient.items()
        }
    else:
        if existing.keys() != gradient.keys():
            raise ValueError("Different cache gradients reached the same Inkling prompt chunk")
        chunk.cotangent = {
            name: value + weight * gradient[name].astype(mx.float32)
            for name, value in existing.items()
        }
    mx.eval(chunk.cotangent)


def _prefill_spans(scorer, step_size):
    spans = []
    for first, end, targets in scorer.spans:
        if targets is not None or end - first != step_size:
            break
        spans.append((first, end, None))
    return spans


def shared_prompt_gradients(
    entries, initial: _CacheState, prefill_step_size: int, tolerance: float, *, checkpoint=None
):
    """Differentiate a matching full prompt chunk once after its final consecutive use."""
    parameters = entries[0][0].parameters
    totals = [mx.zeros(weight.shape, dtype=mx.float32) for weight in parameters.values()]
    largest_drift = 0.0
    reused_chunks = 0
    start_turn = 0
    stack: list[_OpenPromptChunk] = []

    def open_chunk(scorer, span):
        before = stack[-1].state if stack else initial
        state, _ = scorer._transition(before, before.tensors, span)
        mx.eval(state.tensors)
        first, end, _ = span
        stack.append(_OpenPromptChunk(scorer.turn.prompt_token_ids[first:end], scorer, span, state))

    def add_parameters(gradient, weight=1.0):
        nonlocal totals
        totals = [
            total + weight * value.astype(mx.float32)
            for total, value in zip(totals, gradient, strict=True)
        ]
        mx.eval(totals)

    def close_chunks(remaining):
        while len(stack) > remaining:
            entry = stack.pop()
            before = stack[-1].state if stack else initial
            cotangent = {
                name: value.astype(entry.state.tensors[name].dtype)
                for name, value in (entry.cotangent or {}).items()
            }
            parameters, incoming = entry.scorer._vjp(before, entry.state, entry.span, cotangent, 0.0)
            add_parameters(parameters)
            if stack:
                _add_cache_gradient(stack[-1], incoming)

    stable = checkpoint.load_shared(parameters, len(entries), tolerance) if checkpoint else None
    if stable is not None:
        start_turn = stable.turns
        totals = [stable.gradients[name] for name in parameters]
        largest_drift, reused_chunks = stable.max_drift, stable.reused_chunks
        scorer = entries[start_turn - 1][0]
        for span, saved in zip(_prefill_spans(scorer, prefill_step_size), stable.cotangents, strict=True):
            open_chunk(scorer, span)
            tensors = stack[-1].state.tensors
            if saved is not None and (
                saved.keys() != tensors.keys()
                or any(value.shape != tensors[name].shape for name, value in saved.items())
            ):
                raise ValueError("Shared prompt checkpoint differs from the reconstructed cache")
            stack[-1].cotangent = saved

    try:
        for index, (scorer, advantage, weight) in enumerate(entries[start_turn:], start_turn + 1):
            prefix = _prefill_spans(scorer, prefill_step_size)
            matching = 0
            for entry, (first, end, _) in zip(stack, prefix):
                if entry.tokens != scorer.turn.prompt_token_ids[first:end]:
                    break
                matching += 1
            close_chunks(matching)
            reused_chunks += matching
            for span in prefix[matching:]:
                open_chunk(scorer, span)

            state = stack[-1].state if stack else initial
            drift, gradient, cotangent = scorer._pullback(state, len(prefix), advantage, tolerance)
            largest_drift = max(largest_drift, drift)
            add_parameters(gradient, weight)
            if stack:
                _add_cache_gradient(stack[-1], cotangent, weight)
            if checkpoint is not None:
                # Later updates replace these arrays, preserving the last completed turn.
                stable = SharedPromptProgress(
                    index, dict(zip(parameters, totals, strict=True)),
                    tuple(entry.cotangent for entry in stack), largest_drift, reused_chunks,
                )
        close_chunks(0)
    except KeyboardInterrupt:
        if checkpoint is not None and stable is not None:
            stack.clear()
            mx.clear_cache()
            checkpoint.save_shared(stable)
        raise
    return totals, largest_drift, reused_chunks
