"""Reuse checkpoint primals and run the original per-turn pullback independently."""

from collections import OrderedDict
from contextlib import contextmanager
from copy import copy

import mlx.core as mx
from mlx.nn.utils import checkpoint
from mlx.utils import tree_flatten
from mlx_lm.models.inkling2 import layers

from .inkling_journal import JournaledTurn
from .inkling_score import _set_visit_state, _visit_state


class CheckpointOutputs:
    """Store a bounded set of evaluated decoder checkpoint outputs for one fixed policy."""

    def __init__(self, capacity):
        self.capacity = capacity
        self.size = 0
        self.peak_size = 0
        self.hits = 0
        self.fills = 0
        self.skips = 0
        self.entries = OrderedDict()

    @contextmanager
    def for_span(self, prefix, model, after):
        original = layers.DecoderLayer.__call__
        previous = self.entries.get(prefix)
        cached = None if previous is None else previous[0]
        outputs = []
        visits = 0
        if cached is not None:
            next_cache = model.make_cache()
            after.restore(next_cache, after.tensors)
            next_states = [_visit_state(visit) for visit in next_cache]

        def forward(layer, hidden, blocks, *, cache=None, conv_mask=None, messages=None):
            nonlocal visits
            index = visits
            visits += 1
            first_call = True

            def transition(hidden, blocks, mask, messages, kv, conv):
                nonlocal first_call
                initial_call = first_call
                first_call = False
                if initial_call and cached is not None:
                    identity, saved_hidden, appended = cached[index]
                    if identity != id(layer):
                        raise RuntimeError(
                            "The saved checkpoint does not match Inkling's visit order"
                        )
                    if appended is not None:
                        blocks = appended if blocks is None else mx.concatenate((blocks, appended))
                    return (saved_hidden, blocks), next_states[index]
                private = copy(cache)
                private.caches = tuple(copy(part) for part in cache.caches)
                _set_visit_state(private, kv, conv)
                result = original(
                    layer, hidden, blocks, cache=private, conv_mask=mask, messages=messages
                )
                output = result, _visit_state(private)
                if initial_call:
                    appended = None
                    if layer.is_block_boundary:
                        # Take copies the appended block without retaining its full prefix.
                        appended = mx.take(result[1], mx.array([result[1].shape[0] - 1]), axis=0)
                    outputs.append((id(layer), result[0], appended))
                return output

            result, (kv, conv) = checkpoint(layer, transition)(
                hidden, blocks, conv_mask, messages, *_visit_state(cache)
            )
            _set_visit_state(cache, kv, conv)
            return result

        layers.DecoderLayer.__call__ = forward
        try:
            yield
        finally:
            layers.DecoderLayer.__call__ = original
        if cached is not None:
            if visits != len(cached):
                raise RuntimeError("The saved checkpoint does not match Inkling's visit count")
            self.entries.move_to_end(prefix)
            self.hits += 1
            return
        if visits != len(outputs) or not outputs:
            raise RuntimeError("The checkpoint trace did not record every decoder visit")
        tensors = {
            id(value): value for _, value in tree_flatten(outputs) if isinstance(value, mx.array)
        }
        size = sum(value.nbytes for value in tensors.values())
        if size > self.capacity:
            self.skips += 1
            return
        if self.size + size > self.capacity:
            # Prefill backward goes from long prefixes to short ones. Retain
            # earlier boundaries when two turns diverge near the end.
            for key in sorted(self.entries, key=len, reverse=True):
                if len(key) < len(prefix):
                    break
                _, removed = self.entries.pop(key)
                self.size -= removed
                if self.size + size <= self.capacity:
                    break
        if self.size + size > self.capacity:
            self.skips += 1
            return
        mx.eval(list(tensors.values()))
        self.entries[prefix] = outputs, size
        self.size += size
        self.peak_size = max(self.peak_size, self.size)
        self.fills += 1


class RetainedCheckpointTurn(JournaledTurn):
    def __init__(self, policy, turn, *, checkpoint_outputs, journal_prefill):
        super().__init__(policy, turn, journal_prefill=journal_prefill)
        self.checkpoint_outputs = checkpoint_outputs
        self.prefill_step_size = policy.prefill_step_size

    def _vjp(
        self,
        before,
        after,
        span,
        cache_grad,
        advantage,
        *,
        checkpoint_layers=True,
        observe_scores=None,
    ):
        first, end, targets = span
        if not checkpoint_layers or targets is not None or end - first != self.prefill_step_size:
            return super()._vjp(
                before,
                after,
                span,
                cache_grad,
                advantage,
                checkpoint_layers=checkpoint_layers,
                observe_scores=observe_scores,
            )
        prefix = self.turn.prompt_token_ids[:end]
        with self.checkpoint_outputs.for_span(prefix, self.model, after):
            return super()._vjp(before, after, span, cache_grad, advantage, checkpoint_layers=False)
