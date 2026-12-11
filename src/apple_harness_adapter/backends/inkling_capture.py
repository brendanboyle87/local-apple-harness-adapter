"""Persist a live Inkling sampler's decode journal for the one-token scorer."""

import hashlib
import json
from dataclasses import asdict
from itertools import chain
from pathlib import Path
from shutil import rmtree
from tempfile import TemporaryDirectory

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten
from safetensors import safe_open
from safetensors.numpy import save_file

from .inkling_checkpoint_outputs import CheckpointOutputs, RetainedCheckpointTurn
from .inkling_journal import _CACHE_EDIT_BATCH, _CacheUndo, _KvEdit, _UndoBatch
from .inkling_runtime import CHECKPOINT_CAPACITY, JOURNAL_VERSION, file_digest
from .inkling_score import _CacheState


def _turn_key(turn):
    data = json.dumps(asdict(turn), separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode()).hexdigest()


def _dtype_name(dtype):
    return str(dtype).rsplit(".", 1)[-1]


def _write(path, entry):
    arrays = {}

    def host(value):
        key = str(len(arrays))
        # The NumPy safetensors writer reads the raw pointer in C order.
        arrays[key] = np.asarray(value, order="C")
        return key

    def device(value):
        storage = value.view(mx.uint16) if value.dtype == mx.bfloat16 else value
        return host(np.array(storage, copy=True, order="C")), _dtype_name(value.dtype)

    if isinstance(entry, _CacheState):
        topology = {
            "metadata": entry.metadata,
            "tensors": {name: device(value) for name, value in entry.tensors.items()},
        }
    else:
        topology = {
            "edits": [
                {
                    "metadata": edit.metadata,
                    "names": edit.tensor_names,
                    "saved": {name: device(value) for name, value in edit.saved.items()},
                    "kv": {name: (kv.size, kv.slot) for name, kv in edit.edits.items()},
                }
                for edit in entry.edits
            ],
            "columns": [
                (saved, name, indices, _dtype_name(dtype), host(value))
                for saved, name, indices, dtype, value in entry.columns
            ],
        }
    save_file(arrays, path, metadata={"journal": json.dumps(topology, allow_nan=False)})
    return file_digest(path)


def _read(path):
    with safe_open(path, framework="numpy") as archive:
        topology = json.loads(archive.metadata()["journal"])

        def device(info):
            key, dtype = info
            return mx.array(archive.get_tensor(key)).view(getattr(mx, dtype))

        if "tensors" in topology:
            return _CacheState(
                {name: device(info) for name, info in topology["tensors"].items()},
                topology["metadata"],
            )
        edits = [
            _CacheUndo(
                row["metadata"],
                tuple(row["names"]),
                {name: device(info) for name, info in row["saved"].items()},
                {name: _KvEdit(size, slot, None) for name, (size, slot) in row["kv"].items()},
            )
            for row in topology["edits"]
        ]
        columns = [
            (saved, name, indices, getattr(mx, dtype), archive.get_tensor(key))
            for saved, name, indices, dtype, key in topology["columns"]
        ]
        return _UndoBatch(edits, columns)


def _batch_path(folder, index):
    return folder / f"{index:05d}.safetensors"


class _Recording:
    def __init__(self, model, prefill, folder):
        self.model, self.prefill, self.folder = model, prefill, folder
        self.last = self.latest = self.end_state = None
        self.pending = []
        self.calls = 0
        self.digests = {}

    def __getattr__(self, name):
        return getattr(self.model, name)

    def __call__(self, tokens, *, cache):
        if self.prefill:
            if tokens.shape[1] > self.prefill:
                raise ValueError("Sampler crossed the prefill boundary")
            self.prefill -= tokens.shape[1]
            return self.model(tokens, cache=cache)
        # MLX-LM evaluates one token ahead of the latest yielded token. Hold
        # its edit back until the following call so we can discard the last one.
        if tokens.shape[1] != 1:
            raise ValueError("Expected one-token sampler decode")
        if self.latest is not None:
            self.pending.append(self.latest)
            if len(self.pending) == _CACHE_EDIT_BATCH:
                self._flush()
                mx.clear_cache()
        before = self.last or _CacheState.capture(cache)
        if self.last is None:
            before = self._copy(before)
        logits = self.model(tokens, cache=cache)
        after = _CacheState.capture(cache)
        self.last = self._copy(after)
        self.latest = _CacheUndo.capture(before, after)
        self.end_state = before
        self.calls += 1
        return logits

    @staticmethod
    def _copy(state):
        return _CacheState(
            {name: mx.array(value) for name, value in state.tensors.items()}, state.metadata
        )

    def _flush(self):
        path = _batch_path(self.folder, len(self.digests))
        self.digests[path.name] = _write(path, _UndoBatch.pack(self.pending))
        self.pending = []

    def finish(self, turn, key):
        count = len(turn.completion_token_ids)
        if self.prefill or self.calls != count + 1:
            raise ValueError("The sampler journal does not cover the returned completion")
        if self.pending:
            self._flush()
        self.digests["end.safetensors"] = _write(self.folder / "end.safetensors", self.end_state)
        manifest = {
            "version": JOURNAL_VERSION,
            "tokens": count,
            "turn": key,
            "sampler_logprobs": turn.old_logprobs,
            "files": self.digests,
            "bytes": sum((self.folder / name).stat().st_size for name in self.digests),
        }
        (self.folder / "manifest.json").write_text(json.dumps(manifest))


class IncompleteCapture(RuntimeError):
    """A collected group must be sampled again from its starting weights and RNG."""


class CaptureDirectory:
    """Store complete per-turn journals until the optimizer commits the group."""

    def __init__(self, path):
        self.path = path
        self.path.mkdir(exist_ok=True)
        self.checkpoints = CheckpointOutputs(CHECKPOINT_CAPACITY)
        self.scored_turns = self.scored_tokens = self.read_bytes = 0

    def sample(self, model, prefill, sample):
        with TemporaryDirectory(prefix=".sampling-", dir=self.path) as name:
            temporary = Path(name)
            recording = _Recording(model, prefill, temporary)
            turn = sample(recording)
            key = _turn_key(turn)
            destination = self.path / key
            recording.finish(turn, key)
            if destination.exists():
                self.require(turn)
            else:
                temporary.rename(destination)
            return turn

    def require(self, turn):
        return self.inspect(self.path, turn)

    @staticmethod
    def inspect(root, turn, *, verify_files=False):
        key = _turn_key(turn)
        folder = root / key
        count = len(turn.completion_token_ids)
        batches = (count + _CACHE_EDIT_BATCH - 1) // _CACHE_EDIT_BATCH
        names = {"end.safetensors", *(_batch_path(folder, i).name for i in range(batches))}
        try:
            manifest = json.loads((folder / "manifest.json").read_text())
            if (
                manifest["version"] == JOURNAL_VERSION
                and manifest["tokens"] == count
                and manifest["turn"] == key
                and manifest["sampler_logprobs"] == list(turn.old_logprobs)
                and names == manifest["files"].keys()
                and all((folder / name).is_file() for name in names)
            ):
                if verify_files and any(
                    file_digest(folder / name) != manifest["files"][name] for name in names
                ):
                    raise IncompleteCapture(f"Damaged sampler capture at {folder}")
                return folder
        except (FileNotFoundError, ValueError, KeyError):
            pass
        raise IncompleteCapture(f"Incomplete or incompatible sampler capture at {folder}")

    @classmethod
    def manifest_hashes(cls, root, rollouts, *, verify_files=False):
        hashes = {}
        for rollout in rollouts:
            for turn in rollout.turns:
                folder = cls.inspect(root, turn, verify_files=verify_files)
                hashes[folder.name] = file_digest(folder / "manifest.json")
        return hashes

    def metrics(self):
        return {
            "decode_capture_turns": self.scored_turns,
            "decode_capture_tokens": self.scored_tokens,
            "decode_capture_bytes": self.read_bytes,
            "prompt_checkpoint_hits": self.checkpoints.hits,
            "prompt_checkpoint_retained_peak_gib": self.checkpoints.peak_size / 2**30,
        }

    def restore_metrics(self, metrics, turns):
        if metrics["decode_capture_turns"] != turns:
            raise ValueError("Scoring cursor differs from persisted capture coverage")
        self.scored_turns = turns
        self.scored_tokens = metrics["decode_capture_tokens"]
        self.read_bytes = metrics["decode_capture_bytes"]
        self.checkpoints.hits = metrics["prompt_checkpoint_hits"]
        self.checkpoints.peak_size = int(metrics["prompt_checkpoint_retained_peak_gib"] * 2**30)

    def cleanup(self):
        rmtree(self.path)


class CapturedTurn(RetainedCheckpointTurn):
    def __init__(self, policy, turn, *, capture, folder, **options):
        super().__init__(policy, turn, **options)
        self.capture, self.folder = capture, folder

    def loss_and_grad(self, advantage, max_logprob_drift):
        manifest = json.loads((self.folder / "manifest.json").read_text())
        count = len(self.turn.completion_token_ids)
        if manifest["version"] != JOURNAL_VERSION or manifest["tokens"] != count:
            raise ValueError("The sampler journal does not match the scoring turn")
        initial = _CacheState.capture(self.model.make_cache())
        expected, prompt = self._prompt_journal(initial)

        def check_boundary(restored):
            if (
                restored.metadata != expected.metadata
                or restored.tensors.keys() != expected.tensors.keys()
            ):
                raise ValueError("The sampler journal did not restore the expected prompt cache")
            equal = [
                mx.array_equal(value, restored.tensors[name])
                for name, value in expected.tensors.items()
            ]
            mx.eval(equal)
            if not all(value.item() for value in equal):
                raise ValueError("The sampler journal changed the prompt cache")

        def read_checked(path):
            if file_digest(path) != manifest["files"][path.name]:
                raise ValueError(f"Corrupt sampler capture at {path}")
            return _read(path)

        def undo():
            for index in reversed(range(len(manifest["files"]) - 1)):
                batch = read_checked(_batch_path(self.folder, index))
                yield from reversed(batch.unpack())
                del batch
                mx.clear_cache()

        # The live pilot uses the generation forward for token probabilities.
        # MLX can return a different primal inside a VJP on the full BF16 model.
        drift = self._check_scores(mx.array(manifest["sampler_logprobs"]), 0.0)
        totals = self._backward(
            read_checked(self.folder / "end.safetensors"),
            chain(undo(), reversed(prompt)),
            advantage,
            check_decode_boundary=check_boundary,
        )
        self.capture.scored_turns += 1
        self.capture.scored_tokens += count
        self.capture.read_bytes += manifest["bytes"]
        gradient = tree_unflatten(list(zip(self.parameters, totals, strict=True)))
        return -advantage * count, drift, gradient
