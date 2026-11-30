"""Read the committed archive and lock Stage 1 fixture selection without loading MLX."""

import hashlib
import json
import struct
from pathlib import Path
from statistics import median

ROOT = Path("runs/lfm3-breadth")
RESULTS = Path("research/cachegrad/phase3/results")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def state_header(path):
    with path.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        return json.loads(handle.read(size))


def inventory():
    plan = read(ROOT / "plan.json")
    for name, digest in plan["engine_files_sha256"].items():
        assert sha(ROOT / "engine" / name) == digest, name
    groups = sorted((ROOT / "training").glob("group-*/metrics.json"))
    updates = []
    rows = []
    prior_adapter = Path(plan["starting_adapter"]).relative_to(Path.cwd())
    steps = 0
    for item in groups:
        metrics = read(item)
        directory = item.parent
        pre_state = (
            directory.parent / f"group-{int(directory.name[6:]) - 1:04d}" / "training.safetensors"
        )
        state = directory / "training.safetensors"
        header = state_header(state)
        names = [n for n in header if n.endswith((".m", ".v"))]
        attempts = sorted(directory.glob("attempt-*.json"))
        assert len(attempts) == len(metrics["advantages"])
        lengths = []
        for path in attempts:
            turns = [
                t
                for t in read(path)["turns"]
                if t["role"] == "agent" and t["trainable"] and not t["discarded"]
            ]
            for turn in turns:
                p, c = len(turn["prompt_token_ids"]), len(turn["completion_token_ids"])
                assert len(turn["per_token_logps"]) == c and turn["loss_mask"] == [0] * p + [1] * c
                lengths.append((p, c))
        assert len(lengths) == sum(metrics["turns"])
        before = prior_adapter
        pre_steps = steps
        if metrics["updated"]:
            steps += 1
            prior_adapter = directory / "adapter"
        entry = {
            "group": int(directory.name[6:]),
            "updated": metrics["updated"],
            "pre_adapter": str(before),
            "pre_state": str(pre_state) if pre_state.is_file() else None,
            "post_state": str(state),
            "post_adapter": str(prior_adapter) if metrics["updated"] else None,
            "pre_steps": pre_steps,
            "post_steps": steps,
            "moment_tensor_count": len(names),
            "learning_rate_stored": "learning_rate" in header,
            "sampling_key_stored": "sampling_key" in header,
            "attempts": len(attempts),
            "turns": len(lengths),
            "completion_tokens": sum(x[1] for x in lengths),
            "median_prompt": median(x[0] for x in lengths),
            "max_context": max(sum(x) for x in lengths),
            "rewards": metrics["effective_rewards"],
            "advantages": metrics["advantages"],
            "raw_drift": metrics.get("max_batched_logprob_drift"),
            "opt_seconds": metrics["optimization_seconds"],
            "task": metrics["task"],
        }
        rows.append(entry)
        if metrics["updated"]:
            updates.append(entry)
    ranked = sorted(updates, key=lambda x: x["raw_drift"])

    def least_expensive(band):
        return min(band, key=lambda x: (x["opt_seconds"], x["group"]))

    fixtures = {
        "low": least_expensive(ranked[: len(ranked) // 4]),
        "typical": least_expensive(ranked[len(ranked) // 3 : 2 * len(ranked) // 3]),
        "high": ranked[-1],
    }
    for row in fixtures.values():
        for name in ("pre_adapter", "post_adapter", "pre_state", "post_state"):
            path = Path(row[name])
            if name.endswith("adapter"):
                path = path / "adapters.safetensors"
            row[name + "_sha256"] = sha(path)
        folder = ROOT / f"training/group-{row['group']:04d}"
        row["trace_hashes"] = {p.name: sha(p) for p in sorted(folder.glob("attempt-*.json"))}
    # The local evaluation archive retains the broad arm. Select four
    # successful and four unsuccessful traces from distinct sources in path order.
    diagnostics = []
    train_sources = {row["task"].split("_")[0] for row in rows}
    seen = set()
    counts = {True: 0, False: 0}
    for path in sorted((ROOT / "evaluation").glob("*/broad/group-0001/attempt-01.json")):
        trace = read(path)
        source = path.parents[2].name.split("_")[0]
        positive = trace["effective_reward"] >= 1
        if source in seen or source in train_sources or counts[positive] == 4 or not trace["ok"]:
            continue
        first = next(
            (
                (i, t)
                for i, t in enumerate(trace["turns"])
                if t["role"] == "agent" and t["trainable"] and not t["discarded"]
            ),
            None,
        )
        if first is None:
            continue
        i, t = first
        seen.add(source)
        counts[positive] += 1
        diagnostics.append(
            {
                "source": source,
                "trace": str(path),
                "sha256": sha(path),
                "turn": i,
                "positive": positive,
                "probe_tokens": min(32, len(t["completion_token_ids"])),
            }
        )
        if len(diagnostics) == 8:
            break
    assert len(diagnostics) == 8
    return {
        "total_groups": len(groups),
        "updated": len(updates),
        "groups": rows,
        "fixtures": fixtures,
        "diagnostics": diagnostics,
    }


if __name__ == "__main__":
    (RESULTS / "inventory.json").write_text(
        json.dumps(inventory(), indent=2, allow_nan=False) + "\n"
    )
