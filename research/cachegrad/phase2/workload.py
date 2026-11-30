"""Summarize local traces and select fixed-token replay fixtures without copying traces."""

import argparse
import itertools
import json
from pathlib import Path
from statistics import median

LFM = Path("runs/lfm3-breadth/training")
INKLING = Path("runs/termgrade-pilot/readiness-rehearsal")


def read(path):
    return json.loads(path.read_text())


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        return {}
    return {
        f"p{pct}": ordered[round((len(ordered) - 1) * pct / 100)]
        for pct in (0, 25, 50, 75, 90, 95, 100)
    }


def eligible(turn):
    return (
        turn["role"] == "agent"
        and turn["trainable"]
        and not turn["discarded"]
        and bool(turn["completion_token_ids"])
    )


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def catalog(root):
    items, trajectory_counts, timed_groups = [], [], []
    sharing = {}
    for path in sorted(root.glob("group-*/metrics.json")):
        group = path.parent
        metrics = read(path)
        if "optimization_seconds" in metrics:
            timed_groups.append(metrics)
        attempts = []
        for i, attempt in enumerate(sorted(group.glob("attempt-*.json"))):
            turns = [(j, t) for j, t in enumerate(read(attempt)["turns"]) if eligible(t)]
            trajectory_counts.append(len(turns))
            attempts.append([tuple(t["prompt_token_ids"]) for _, t in turns])
            ntokens = sum(len(t["completion_token_ids"]) for _, t in turns)
            for ordinal, (j, t) in enumerate(turns):
                group_id = int(group.name.split("-")[-1])
                p, c = len(t["prompt_token_ids"]), len(t["completion_token_ids"])
                items.append(
                    {
                        "attempt": str(attempt),
                        "turn_index": j,
                        "ordinal": ordinal,
                        "group": group_id,
                        "prompt": p,
                        "completion": c,
                        "context": p + c,
                        "group_updated": metrics["updated"],
                        "advantage": metrics["advantages"][i],
                        "attempt_completion_total": ntokens,
                        "group_size": len(metrics["advantages"]),
                    }
                )
        for a, b in itertools.combinations(attempts, 2):
            for ordinal, (left, right) in enumerate(zip(a, b)):
                shared = lcp(left, right)
                sharing.setdefault(ordinal, []).append(
                    (shared, left == right, shared / min(len(left), len(right)))
                )
    grouped = {}
    for ordinal in sorted({x["ordinal"] for x in items}):
        rows = [x for x in items if x["ordinal"] == ordinal]
        grouped[ordinal] = {
            "count": len(rows),
            "prompt_tokens": distribution([x["prompt"] for x in rows]),
            "context_tokens": distribution([x["context"] for x in rows]),
        }
    summary = {
        "turns": len(items),
        "attempts": len(trajectory_counts),
        "group_count": len(list(root.glob("group-*/metrics.json"))),
        "optimized_groups": sum(x["updated"] for x in timed_groups),
        "groups_with_timing_fields": len(timed_groups),
        "requests_per_attempt": distribution(trajectory_counts),
        "prompt": distribution([x["prompt"] for x in items]),
        "completion": distribution([x["completion"] for x in items]),
        "context": distribution([x["context"] for x in items]),
        "by_retained_request_ordinal": grouped,
        "sharing_same_ordinal": {
            ordinal: {
                "pairs": len(rows),
                "exact": sum(row[1] for row in rows),
                "lcp_tokens": distribution([row[0] for row in rows]),
                "median_fraction_of_shorter_prompt": median(row[2] for row in rows),
            }
            for ordinal, rows in sharing.items()
        },
        "group_metrics": {
            key: distribution([x[key] for x in timed_groups if key in x])
            for key in (
                "optimization_peak_mlx_gib",
                "collection_peak_mlx_gib",
                "collection_seconds",
                "optimization_seconds",
                "max_batched_logprob_drift",
                "max_logprob_drift",
            )
        },
        "summed_collection_seconds": sum(x.get("collection_seconds", 0) for x in timed_groups),
        "summed_optimization_seconds": sum(x["optimization_seconds"] for x in timed_groups),
    }
    return summary, items


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    lfm, rows = catalog(LFM)
    inkling, _ = catalog(INKLING)
    short = next(
        x
        for x in rows
        if x["group"] == 41 and x["attempt"].endswith("attempt-01.json") and x["turn_index"] == 0
    )
    partner = next(
        x
        for x in rows
        if x["group"] == 41 and x["attempt"].endswith("attempt-03.json") and x["turn_index"] == 0
    )
    middle = next(
        x
        for x in rows
        if x["group"] == 41 and x["attempt"].endswith("attempt-03.json") and x["turn_index"] == 4
    )
    # Match p90 prompt and p75 completion, preserving a real nonzero update.
    # Prompt length is the workspace driver. The joint p90 tail is outside this pilot.
    upper = min(
        (
            x
            for x in rows
            if 1 < x["group"]
            and x["group_updated"]
            and x["advantage"]
            and (LFM / f"group-{x['group'] - 1:04d}" / "adapter/adapters.safetensors").is_file()
        ),
        key=lambda x: (
            abs(x["prompt"] - lfm["prompt"]["p90"]) / lfm["prompt"]["p90"]
            + abs(x["completion"] - lfm["completion"]["p75"]) / lfm["completion"]["p75"]
        ),
    )
    for summary, cfg in (
        (lfm, LFM / "group-0040/adapter/adapter_config.json"),
        (inkling, INKLING / "group-0001/adapter/adapter_config.json"),
    ):
        summary["archived_lora"] = read(cfg)["lora_parameters"]
    args.output.write_text(
        json.dumps(
            {
                "lfm3": lfm,
                "inkling": inkling,
                "fixtures": {
                    "short": short,
                    "median": middle,
                    "upper": upper,
                    "prefix_partner": partner,
                },
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
