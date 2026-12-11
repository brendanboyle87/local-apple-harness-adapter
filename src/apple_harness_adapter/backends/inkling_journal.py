"""Reconstruct Inkling's one-token cache states for the backward pass."""

from collections import defaultdict
from dataclasses import dataclass, replace

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten

from .inkling_score import CachedTurn, _CacheState

_CACHE_EDIT_BATCH = 32


@dataclass(frozen=True, slots=True)
class _KvEdit:
    size: int
    slot: int
    evicted: mx.array | None


@dataclass(frozen=True, slots=True)
class _CacheUndo:
    metadata: dict
    tensor_names: tuple[str, ...]
    saved: dict
    edits: dict[str, _KvEdit]

    @classmethod
    def capture(cls, before: _CacheState, after: _CacheState):
        saved, edits = {}, {}
        for name, value in before.tensors.items():
            visit, collection, index, *_ = name.split(".")
            if collection != "0" or index not in ("0", "1") or value.ndim != 4:
                saved[name] = value
                continue

            size = value.shape[2]
            if size > after.tensors[name].shape[2]:
                # A one-token update can trim an oversized sliding prefill buffer.
                saved[name] = value
                continue

            offset = f"{visit}.0.2"
            rotating_index = f"{visit}.0.5"
            slot = after.metadata.get(rotating_index, after.metadata[offset]) - 1
            if slot < 0 or slot >= after.tensors[name].shape[2]:
                raise ValueError(f"Inkling cache update wrote to an invalid slot for {name}")
            # Gather copies the overwritten row without keeping the whole cache alive.
            row = mx.take(value, mx.array([slot]), axis=2) if slot < size else None
            edits[name] = _KvEdit(size, slot, row)
        return cls(before.metadata, tuple(before.tensors), saved, edits)

    def rewind(self, after: _CacheState) -> _CacheState:
        tensors = dict(self.saved)
        for name, edit in self.edits.items():
            value = mx.array(after.tensors[name])
            if value.shape[2] != edit.size:
                value = value[:, :, : edit.size, :]
            if edit.evicted is not None:
                value[:, :, edit.slot : edit.slot + 1, :] = edit.evicted
            tensors[name] = value
        return _CacheState({name: tensors[name] for name in self.tensor_names}, self.metadata)


@dataclass(slots=True)
class _UndoBatch:
    edits: list[_CacheUndo]
    columns: list

    @classmethod
    def pack(cls, edits: list[_CacheUndo]):
        columns = defaultdict(list)
        for index, undo in enumerate(edits):
            for name, value in undo.saved.items():
                columns[True, name, value.shape, value.dtype].append((index, value))
            for name, edit in undo.edits.items():
                if (value := edit.evicted) is not None:
                    columns[False, name, value.shape, value.dtype].append((index, value))

        plans = []
        for (saved, name, _, dtype), rows in columns.items():
            indices = [i for i, _ in rows]
            if saved and len(indices) == 1 and name.split(".")[1] == "0":
                # Preserve a one-off full KV snapshot across a sliding cache trim.
                continue
            slab = mx.stack([value for _, value in rows])
            if dtype == mx.bfloat16:
                slab = slab.view(mx.uint16)
            plans.append((saved, name, indices, dtype, slab))
        mx.eval([plan[-1] for plan in plans])

        packed = []
        for saved, name, indices, dtype, slab in plans:
            # Own the bytes in host memory so old batches release their Metal buffers.
            packed.append((saved, name, indices, dtype, np.array(slab, copy=True)))
            for index in indices:
                entry = edits[index]
                if saved:
                    del entry.saved[name]
                else:
                    entry.edits[name] = replace(entry.edits[name], evicted=None)
        return cls(edits, packed)

    def unpack(self):
        for saved, name, indices, dtype, host in self.columns:
            slab = mx.array(host).view(dtype)
            for offset, index in enumerate(indices):
                entry = self.edits[index]
                if saved:
                    entry.saved[name] = slab[offset]
                else:
                    entry.edits[name] = replace(entry.edits[name], evicted=slab[offset])
        return self.edits


def _reverse_journal(journal):
    while journal:
        entry = journal.pop()
        if isinstance(entry, _UndoBatch):
            yield from reversed(entry.unpack())
            del entry
            mx.clear_cache()
        else:
            yield entry


class JournalPrefill:
    """Reuse the previous turn's matching full prefill chunks within one group."""

    def __init__(self, step_size: int):
        self.step_size = step_size
        self.prompt = ()
        self.states = []

    def start(self, prompt) -> int:
        limit = min(len(self.states), (len(prompt) - 1) // self.step_size)
        matched = 0
        for chunk in range(limit):
            first = chunk * self.step_size
            end = first + self.step_size
            if self.prompt[first:end] != prompt[first:end]:
                break
            matched += 1
        del self.states[matched:]
        self.prompt = prompt
        return matched


class JournaledTurn(CachedTurn):
    """Keep decoder cache edits and differentiate each token separately."""

    def __init__(self, policy, turn, *, journal_prefill=None):
        super().__init__(policy, turn, 1)
        self.journal_prefill = journal_prefill

    def _prompt_journal(self, state):
        journal = []
        prefill = self.journal_prefill
        reused = prefill.start(self.turn.prompt_token_ids) if prefill is not None else 0
        for index, span in enumerate(self.spans):
            if span[2] is not None:
                break
            before = state
            if index < reused:
                state = prefill.states[index]
            else:
                state, _ = self._transition(before, before.tensors, span)
            journal.append(before)
            mx.eval(state.tensors)
            if prefill is not None and index >= reused and span[1] % prefill.step_size == 0:
                prefill.states.append(state)
        return state, journal

    def loss_and_grad(self, advantage, max_logprob_drift):
        initial = _CacheState.capture(self.model.make_cache())
        state, journal = self._prompt_journal(initial)
        pending, scores = [], []
        for span in self.spans[len(journal) :]:
            before = state
            state, logprobs = self._transition(before, before.tensors, span)
            undo = _CacheUndo.capture(before, state)
            pending.append(undo)
            mx.eval(state.tensors, logprobs, [edit.evicted for edit in undo.edits.values()])
            scores.append(logprobs)
            if len(pending) == _CACHE_EDIT_BATCH:
                journal.append(_UndoBatch.pack(pending))
                pending = []
                mx.clear_cache()
        journal.extend(pending)
        drift = self._check_scores(mx.concatenate(scores), max_logprob_drift)
        totals = self._backward(state, _reverse_journal(journal), advantage)
        gradient = tree_unflatten(list(zip(self.parameters, totals, strict=True)))
        return -advantage * len(self.turn.completion_token_ids), drift, gradient

    def _backward(
        self, state, entries, advantage, *, check_decode_boundary=None, observe_scores=None
    ):
        totals = [mx.zeros(weight.shape, dtype=mx.float32) for weight in self.parameters.values()]
        cache_grad = {}
        for span, entry in zip(reversed(self.spans), entries, strict=True):
            if check_decode_boundary is not None and span[2] is None:
                check_decode_boundary(state)
                check_decode_boundary = None
            before = entry.rewind(state) if isinstance(entry, _CacheUndo) else entry
            weights, cache_grad = self._vjp(
                before,
                state,
                span,
                cache_grad,
                advantage,
                checkpoint_layers=span[2] is None,
                observe_scores=observe_scores,
            )
            totals = [
                total + value.astype(mx.float32)
                for total, value in zip(totals, weights, strict=True)
            ]
            mx.eval(totals, cache_grad, before.tensors)
            state = before
        if check_decode_boundary is not None:
            check_decode_boundary(state)
        return totals
