"""Group-boundary checkpoints for the sequential Harbor runner."""

import fcntl
import hashlib
import json
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from math import isfinite
from pathlib import Path
from time import monotonic
from uuid import uuid4

import mlx.core as mx
from mlx.utils import tree_flatten, tree_unflatten

from .trace import InklingPiRollout, Turn

CHECKPOINT_VERSION = 1
STATE_FILE = "training.safetensors"
SAMPLING_FILE = "sampling.safetensors"
COLLECTION_FILE = "collected.json"
SCORING_FILE = "scoring.safetensors"
SHARED_SCORING_FILE = "shared-scoring.safetensors"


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
    if not resume:
        _write_committed_json(output / "config.json", config)
        return []

    previous = read_config(output)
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
        metrics.append(result)
        latest_state = state_file
        if result["updated"]:
            if collect_only:
                raise ValueError(f"Unexpected update in collection group at {group}")
            latest_adapter = group / "adapter"

    if len(metrics) > config["steps"]:
        raise ValueError("Target steps is less than the number of completed groups")
    if latest_state is not None:
        if collect_only:
            _restore_sampling_state(latest_state, policy)
        else:
            _restore_state(latest_state, policy, optimizer, sum(row["updated"] for row in metrics))
    if latest_adapter is not None:
        policy.load_adapter(latest_adapter)
    if unfinished is not None and len(metrics) < config["steps"]:
        has_scoring_checkpoint = (unfinished / COLLECTION_FILE).is_file()
        if config.get("inkling_cache_journal") and not collect_only and has_scoring_checkpoint:
            adapter = unfinished / "adapter"
            if adapter.exists():
                adapter.rename(unfinished / f".uncommitted-adapter-{uuid4().hex}")
        else:
            archive = output / "interrupted"
            archive.mkdir(exist_ok=True)
            unfinished.rename(archive / f"{unfinished.name}-{uuid4().hex}")
    return metrics


def commit_group(
    group: Path, result: dict, policy, optimizer, *, group_started: float | None = None
) -> None:
    checkpoint_started = monotonic()
    if result["updated"]:
        policy.save(group / "adapter")
    state = {"sampling_key": policy.sampling_key}
    if optimizer is None:
        mx.save_safetensors(str(group / SAMPLING_FILE), state)
    else:
        state.update(tree_flatten(optimizer.state))
        mx.save_safetensors(str(group / STATE_FILE), state)
    state_written = monotonic()
    result["checkpoint_seconds"] = round(state_written - checkpoint_started, 2)
    if group_started is not None:
        result["group_seconds"] = round(state_written - group_started, 2)
    # The atomic metrics rename commits the group after its tensors exist.
    _write_committed_json(group / "metrics.json", result)


def save_scoring_collection(group, policy, rollouts, collection_metrics):
    _write_committed_json(
        group / COLLECTION_FILE,
        {
            "rollouts": [asdict(rollout) for rollout in rollouts],
            "sampling_key": policy.sampling_key.tolist(),
            "metrics": collection_metrics,
        },
    )


def load_scoring_collection(group, policy):
    data = json.loads((group / COLLECTION_FILE).read_text(encoding="utf-8"))
    key = mx.array(data["sampling_key"], dtype=policy.sampling_key.dtype)
    if key.shape != policy.sampling_key.shape:
        raise ValueError(f"Invalid collected sampling key at {group}")
    rollouts = []
    for item in data["rollouts"]:
        turns = tuple(
            Turn(
                tuple(turn["prompt_token_ids"]), tuple(turn["completion_token_ids"]),
                tuple(turn["old_logprobs"]), turn["temperature"],
            )
            for turn in item["turns"]
        )
        rollouts.append(InklingPiRollout(**(item | {"turns": turns})))
    policy.sampling_key = key
    return rollouts, data["metrics"]


@dataclass(frozen=True, slots=True)
class SharedPromptProgress:
    turns: int
    gradients: dict
    cotangents: tuple
    max_drift: float
    reused_chunks: int


class ScoringCheckpoint:
    """Keep the exact weighted gradient and cursor together in one atomic snapshot."""

    def __init__(self, group: Path):
        self.path = group / SCORING_FILE
        self.shared_path = group / SHARED_SCORING_FILE
        self.collection_hash = hashlib.sha256((group / COLLECTION_FILE).read_bytes()).hexdigest()
        self.started = monotonic()
        self.previous_seconds = 0.0
        self.previous_peak = 0.0
        self.resumed_turns = 0

    def _read(self, path, turn_count):
        arrays = mx.load(str(path))
        metadata = json.loads(bytes(arrays.pop("metadata").tolist()))
        cursor = metadata["turns"]
        seconds = metadata["scoring_seconds"]
        peak = metadata["peak_mlx_gib"]
        if (
            metadata["collection_hash"] != self.collection_hash
            or type(cursor) is not int or not 0 < cursor <= turn_count
            or not isfinite(seconds) or seconds < 0
            or not isfinite(peak) or peak < 0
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
        self._check_gradient(self.path, arrays, dict(tree_flatten(model.trainable_parameters())))
        return tree_unflatten(list(arrays.items())), metadata

    def load_shared(self, parameters, turn_count, tolerance) -> SharedPromptProgress | None:
        if not self.shared_path.is_file():
            return None
        arrays, metadata = self._read(self.shared_path, turn_count)
        sizes, drift, reused = metadata["prefix_sizes"], metadata["max_drift"], metadata["reused"]
        if (not 0 <= drift <= tolerance or type(reused) is not int or reused < 0
                or any(size is not None and (type(size) is not int or size < 0) for size in sizes)):
            raise ValueError(f"Invalid shared prompt checkpoint at {self.shared_path}")
        gradients = {}
        cotangents = [None if size is None else {} for size in sizes]
        for key, value in arrays.items():
            kind, _, name = key.partition(".")
            if kind == "gradient":
                gradients[name] = value
            else:
                depth, _, cache_key = name.partition(".")
                if (kind != "prefix" or not depth.isdecimal() or int(depth) >= len(sizes)
                        or cotangents[int(depth)] is None or value.dtype != mx.float32):
                    raise ValueError(f"Invalid shared prompt tensor at {self.shared_path}")
                cotangents[int(depth)][cache_key] = value
        self._check_gradient(self.shared_path, gradients, parameters)
        if any(size is not None and size != len(row) for size, row in zip(sizes, cotangents)):
            raise ValueError(f"Missing shared prompt tensors at {self.shared_path}")
        return SharedPromptProgress(metadata["turns"], gradients, tuple(cotangents), drift, reused)

    def _save(self, path, values, metadata):
        payload = json.dumps(
            metadata | {
                "collection_hash": self.collection_hash,
                "scoring_seconds": self.previous_seconds + monotonic() - self.started,
                "peak_mlx_gib": max(self.previous_peak, mx.get_peak_memory() / 2**30),
            },
            allow_nan=False,
        ).encode()
        values["metadata"] = mx.array(list(payload), dtype=mx.uint8)
        pending = path.with_name(f".{path.stem}-pending.safetensors")
        mx.save_safetensors(str(pending), values)
        pending.replace(path)

    def save(self, gradients, metadata):
        self._save(self.path, dict(tree_flatten(gradients)), metadata)

    def save_shared(self, progress: SharedPromptProgress):
        values = {f"gradient.{name}": value for name, value in progress.gradients.items()}
        for depth, cotangent in enumerate(progress.cotangents):
            if cotangent is not None:
                values.update({f"prefix.{depth}.{name}": value for name, value in cotangent.items()})
        self._save(self.shared_path, values, {
            "turns": progress.turns,
            "max_drift": progress.max_drift,
            "reused": progress.reused_chunks,
            "prefix_sizes": [None if row is None else len(row) for row in progress.cotangents],
        })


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
    optimizer.state = tree_unflatten(list(state.items()))
    policy.sampling_key = key
