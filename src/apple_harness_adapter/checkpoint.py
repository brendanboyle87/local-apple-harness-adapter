"""Group-boundary checkpoints for the sequential Harbor runner."""

import fcntl
import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict
from math import isfinite
from pathlib import Path
from time import monotonic
from uuid import uuid4

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

from .backends.inkling_runtime import (
    SCORER,
    checkpoint_files,
    group_identity,
    validate_checkpoint_config,
    verify_commit,
)
from .trace import InklingPiRollout, Turn

CHECKPOINT_VERSION = 1
STATE_FILE = "training.safetensors"
SAMPLING_FILE = "sampling.safetensors"
COLLECTION_FILE = "collected.json"
SCORING_FILE = "scoring.safetensors"


def _write_committed_json(path: Path, document: dict) -> None:
    pending = path.with_name(f".{path.name}.pending")
    with pending.open("w", encoding="utf-8") as out:
        json.dump(document, out, indent=2, allow_nan=False)
        out.write("\n")
    pending.replace(path)


def read_config(path: Path) -> dict:
    return json.loads((path / "config.json").read_text(encoding="utf-8"))


@contextmanager
def lock_run(output: Path, resume: bool):
    if not resume:
        output.mkdir(parents=True, exist_ok=False)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A process already owns the run at {output}") from exc
        yield


def prepare_run(output: Path, config: dict, resume: bool, policy, optimizer) -> list[dict]:
    if config.get("backend") == "inkling-pi" and not config.get("collect_only"):
        validate_checkpoint_config(config)
    if not resume:
        _write_committed_json(output / "config.json", config)
        return []

    previous = read_config(output)
    if config.get("scorer") is not None or previous.get("inkling_shared_prompt_backward"):
        validate_checkpoint_config(previous)
    if previous.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise ValueError("This run predates resumable checkpoints")
    if "harness" in config:
        previous.setdefault("harness", "pi")
    if "backend" not in previous and "model_identity" not in previous:
        previous["backend"] = "inkling"
        # Older runs already compared the requested model and revision below.
        if config.get("backend") == "inkling":
            previous["model_identity"] = config.get("model_identity")
    changed = sorted(
        key
        for key in previous.keys() | config.keys()
        if key != "steps" and previous.get(key) != config.get(key)
    )
    if changed:
        raise ValueError(f"Resume configuration differs for {', '.join(changed)}")

    groups = sorted(output.glob("group-[0-9]*"), key=lambda group: int(group.name[6:]))
    metrics = []
    collect_only = config.get("collect_only", False)
    latest_state = latest_adapter = unfinished = None
    for index, group in enumerate(groups, start=1):
        if group.name != f"group-{index:04d}" or not group.is_dir():
            raise ValueError(f"Unexpected group in run directory: {group}")
        result_file = group / "metrics.json"
        if not result_file.exists():
            if index != len(groups):
                raise ValueError(f"Later groups follow the unfinished group at {group}")
            unfinished = group
            break
        state_file = group / STATE_FILE
        if collect_only and (group / SAMPLING_FILE).is_file():
            state_file = group / SAMPLING_FILE
        if not state_file.is_file():
            raise ValueError(f"Missing checkpoint state for completed group at {group}")
        result = json.loads(result_file.read_text(encoding="utf-8"))
        if config.get("scorer") is not None:
            verify_commit(config, group, result)
        metrics.append(result)
        latest_state = state_file
        if result["updated"]:
            if collect_only:
                raise ValueError(f"Unexpected update in collection group at {group}")
            latest_adapter = group / "adapter"

    if len(metrics) > config["steps"]:
        raise ValueError("Target steps is less than the number of completed groups")
    restart_group = unfinished is not None and len(metrics) < config["steps"]
    if restart_group and config.get("scorer") and (unfinished / COLLECTION_FILE).is_file():
        from .backends.inkling_capture import IncompleteCapture

        try:
            load_scoring_collection(
                unfinished, policy, group_identity(config, unfinished), verify_capture=True
            )
        except IncompleteCapture:
            pass  # Preserve the interrupted group and recollect from the committed RNG.
        else:
            restart_group = False
    if latest_state is not None:
        if collect_only:
            _restore_sampling_state(latest_state, policy)
        else:
            _restore_state(latest_state, policy, optimizer, sum(row["updated"] for row in metrics))
    if latest_adapter is not None:
        policy.load_adapter(latest_adapter)
    if restart_group:
        archive = output / "interrupted"
        archive.mkdir(exist_ok=True)
        unfinished.rename(archive / f"{unfinished.name}-{uuid4().hex}")
    return metrics


def commit_group(
    group: Path, result: dict, policy, optimizer, *, group_started: float | None = None
) -> None:
    if (group / "metrics.json").exists():
        raise ValueError(f"Refusing to replace a committed checkpoint at {group}")
    checkpoint_started = monotonic()
    if result["updated"]:
        pending = group / f".adapter-{uuid4().hex}"
        policy.save(pending)
        adapter = group / "adapter"
        if adapter.exists():
            adapter.rename(group / f".uncommitted-adapter-{uuid4().hex}")
        pending.rename(adapter)
    state = {"sampling_key": policy.sampling_key}
    if optimizer is None:
        destination = group / SAMPLING_FILE
    else:
        state.update(tree_flatten(optimizer.state))
        destination = group / STATE_FILE
    pending = destination.with_suffix(".pending.safetensors")
    mx.save_safetensors(str(pending), state)
    pending.replace(destination)
    if "group_identity" in result:
        result["checkpoint_sha256"] = checkpoint_files(group, result["updated"])
    state_written = monotonic()
    result["checkpoint_seconds"] = round(state_written - checkpoint_started, 2)
    if group_started is not None:
        result["group_seconds"] = round(state_written - group_started, 2)
    # The atomic metrics rename commits the group after its tensors exist.
    _write_committed_json(group / "metrics.json", result)


def collection_digest(document):
    return hashlib.sha256(
        json.dumps(document, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def save_scoring_collection(group, policy, rollouts, collection_metrics, identity, manifests):
    document = {
        "group_identity": identity,
        "capture_manifests": manifests,
        "rollouts": [asdict(rollout) for rollout in rollouts],
        "sampling_key": policy.sampling_key.tolist(),
        "metrics": collection_metrics,
    }
    _write_committed_json(
        group / COLLECTION_FILE, document | {"sha256": collection_digest(document)}
    )


def load_scoring_collection(group, policy, identity, *, verify_capture=False):
    data = json.loads((group / COLLECTION_FILE).read_text(encoding="utf-8"))
    checksum = data.pop("sha256", None)
    if data.get("group_identity") != identity or collection_digest(data) != checksum:
        raise ValueError(f"Incompatible collected group at {group}")
    if not all(type(word) is int and 0 <= word < 2**32 for word in data["sampling_key"]):
        raise ValueError(f"Invalid collected sampling key at {group}")
    key = mx.array(data["sampling_key"], dtype=policy.sampling_key.dtype)
    if key.shape != policy.sampling_key.shape:
        raise ValueError(f"Invalid collected sampling key at {group}")
    rollouts = []
    for item in data["rollouts"]:
        turns = tuple(
            Turn(
                tuple(turn["prompt_token_ids"]),
                tuple(turn["completion_token_ids"]),
                tuple(turn["old_logprobs"]),
                turn["temperature"],
            )
            for turn in item["turns"]
        )
        rollouts.append(InklingPiRollout(**(item | {"turns": turns})))
    if verify_capture:
        from .backends.inkling_capture import CaptureDirectory, IncompleteCapture

        observed = CaptureDirectory.manifest_hashes(
            group / "decode-capture", rollouts, verify_files=True
        )
        if observed != data["capture_manifests"]:
            raise IncompleteCapture("Capture manifests differ from the completed collection")
    return rollouts, data["metrics"], key


class ScoringCheckpoint:
    """Keep the exact weighted gradient and cursor together in one atomic snapshot."""

    def __init__(self, group: Path, capture):
        self.capture = capture
        self.path = group / SCORING_FILE
        self.collection_hash = hashlib.sha256((group / COLLECTION_FILE).read_bytes()).hexdigest()
        self.started = monotonic()
        self.previous_seconds = 0.0
        self.previous_peak = 0.0
        self.resumed_turns = 0

    @staticmethod
    def _digest(arrays, metadata):
        digest = hashlib.sha256(json.dumps(metadata, sort_keys=True, allow_nan=False).encode())
        for name in sorted(arrays):
            digest.update(name.encode())
            digest.update(np.asarray(arrays[name], order="C"))
        return digest.hexdigest()

    def _read(self, path, turn_count):
        arrays = mx.load(str(path))
        metadata = json.loads(bytes(arrays.pop("metadata").tolist()))
        checksum = metadata.pop("sha256", None)
        if checksum != self._digest(arrays, metadata):
            raise ValueError(f"Damaged scoring checkpoint at {path}")
        cursor = metadata["turns"]
        seconds = metadata["scoring_seconds"]
        peak = metadata["peak_mlx_gib"]
        if (
            metadata.get("scorer") != SCORER
            or metadata["collection_hash"] != self.collection_hash
            or type(cursor) is not int
            or not 0 < cursor <= turn_count
            or not isfinite(seconds)
            or seconds < 0
            or not isfinite(peak)
            or peak < 0
        ):
            raise ValueError(f"Invalid scoring checkpoint at {path}")
        self.previous_seconds = seconds
        self.previous_peak = peak
        self.resumed_turns = cursor
        return arrays, metadata

    @staticmethod
    def _check_gradient(path, arrays, expected):
        if (
            arrays.keys() != expected.keys()
            or any(
                value.shape != expected[name].shape or value.dtype != mx.float32
                for name, value in arrays.items()
            )
            or not all(mx.all(mx.isfinite(value)).item() for value in arrays.values())
        ):
            raise ValueError(f"Invalid scoring gradients at {path}")

    def load(self, model, turn_count: int) -> tuple[dict, dict] | None:
        if not self.path.is_file():
            return None
        arrays, metadata = self._read(self.path, turn_count)
        expected = dict(tree_flatten(model.trainable_parameters()))
        self._check_gradient(self.path, arrays, expected)
        self.capture.restore_metrics(metadata["capture"], metadata["turns"])
        # The order also determines the FP32 reduction order in gradient_norm.
        return tree_unflatten([(name, arrays[name]) for name in expected]), metadata

    def _save(self, path, values, metadata):
        metadata = metadata | {
            "collection_hash": self.collection_hash,
            "scorer": SCORER,
            "capture": self.capture.metrics(),
            "scoring_seconds": self.previous_seconds + monotonic() - self.started,
            "peak_mlx_gib": max(self.previous_peak, mx.get_peak_memory() / 2**30),
        }
        metadata["sha256"] = self._digest(values, metadata)
        payload = json.dumps(metadata, allow_nan=False).encode()
        values["metadata"] = mx.array(list(payload), dtype=mx.uint8)
        pending = path.with_name(f".{path.stem}-pending.safetensors")
        mx.save_safetensors(str(pending), values)
        pending.replace(path)

    def save(self, gradients, metadata):
        self._save(self.path, dict(tree_flatten(gradients)), metadata)


def _load_sampling_key(path: Path, policy, state: dict) -> mx.array:
    key = state.pop("sampling_key", None)
    expected = policy.sampling_key
    if key is None or key.shape != expected.shape or key.dtype != expected.dtype:
        raise ValueError(f"Invalid sampling key at {path}")
    return key


def _restore_sampling_state(path: Path, policy) -> None:
    state = mx.load(str(path))
    key = _load_sampling_key(path, policy, state)
    if path.name == STATE_FILE:
        # Historical collection runs wrote an initialized Adam state at step zero.
        step = state.get("step")
        if step is None or step.shape != () or step.item() != 0:
            raise ValueError(f"Invalid legacy collection checkpoint at {path}")
    elif state:
        raise ValueError(f"Unexpected tensors in sampling checkpoint at {path}")
    policy.sampling_key = key


def _restore_state(path: Path, policy, optimizer, updates: int) -> None:
    state = mx.load(str(path))
    key = _load_sampling_key(path, policy, state)
    expected = dict(tree_flatten(optimizer.state))
    if (
        state.keys() != expected.keys()
        or any(
            value.shape != expected[name].shape or value.dtype != expected[name].dtype
            for name, value in state.items()
        )
        or state["step"].item() != updates
        or state["learning_rate"].item() != expected["learning_rate"].item()
        or not all(mx.all(mx.isfinite(value)).item() for value in state.values())
    ):
        raise ValueError(f"Invalid checkpoint state at {path}")
    order = expected if policy.backend == "inkling-pi" else state
    optimizer.state = tree_unflatten([(name, state[name]) for name in order])
    policy.sampling_key = key
