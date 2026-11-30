"""Reduce fixed-group bundles to shareable numerical data without loading a model."""

import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from .inventory import RESULTS, read, state_header

WORK = Path("runs/cachegrad-phase3")


def tensor_offsets(path):
    with path.open("rb") as handle:
        offset = 8 + int.from_bytes(handle.read(8), "little")
    return state_header(path), offset


def tensors(path):
    header, offset = tensor_offsets(path)
    for key, spec in header.items():
        if key == "__metadata__" or not (
            key.startswith(("delta.", "grad.", "clipped.")) or key.endswith((".m", ".v"))
        ):
            continue
        assert spec["dtype"] == "F32", (key, spec["dtype"])
        yield (
            key,
            np.memmap(
                path,
                mode="r",
                dtype="<f4",
                offset=offset + spec["data_offsets"][0],
                shape=tuple(spec["shape"]),
            ),
        )


def archived_byte_match(bundle, info):
    header, offset = tensor_offsets(bundle)
    files = {
        "weights": Path(info["post_adapter"]) / "adapters.safetensors",
        "opt": Path(info["post_state"]),
    }
    for kind, path in files.items():
        archive, start = tensor_offsets(path)
        keys = archive.keys() - {"__metadata__", "sampling_key"}
        assert keys == {k[len(kind) + 1 :] for k in header if k.startswith(f"{kind}.")}
        changed = []
        for key in sorted(keys):
            left = header[f"{kind}.{key}"]
            right = archive[key]
            assert (left["dtype"], left["shape"]) == (right["dtype"], right["shape"])
            first, end = left["data_offsets"]
            reference, last = right["data_offsets"]
            assert end - first == last - reference
            a = np.memmap(bundle, mode="r", dtype="u1", offset=offset + first, shape=end - first)
            b = np.memmap(path, mode="r", dtype="u1", offset=start + reference, shape=end - first)
            if not np.array_equal(a, b):
                changed.append(key)
        yield kind, {"total_tensors": len(keys), "byte_mismatches": changed}


def reduce_pair(path_a, path_b):
    a = dict(tensors(path_a))
    b = dict(tensors(path_b))
    assert a.keys() == b.keys()
    accum = {}
    per_tensor = {}
    for key, values in a.items():
        x = values.reshape(-1).astype(np.float64)
        y = b[key].reshape(-1).astype(np.float64)
        delta = x - y
        numeric = np.array(
            [
                np.dot(x, x),
                np.dot(y, y),
                np.dot(x, y),
                np.dot(delta, delta),
                np.sum(np.sign(x) == np.sign(y)),
                x.size,
                np.max(np.abs(delta)),
            ]
        )
        prefix = key.split(".")[0] if not key.startswith("opt.") else f"adam_{key[-1]}"
        per_tensor[key] = stats(numeric)
        previous = accum.get(prefix)
        if previous is not None:
            numeric[-1] = max(numeric[-1], previous[-1])
            numeric[:-1] += previous[:-1]
        accum[prefix] = numeric
    return {"overall": {kind: stats(s) for kind, s in accum.items()}, "per_tensor": per_tensor}


def stats(s):
    x2, y2, dot, e2, same_sign, size, maximum = (float(v) for v in s)
    return {
        "norm": math.sqrt(x2),
        "reference_norm": math.sqrt(y2),
        "relative_l2": math.sqrt(e2 / y2) if y2 else None,
        "relative_l2_to_first": math.sqrt(e2 / x2) if x2 else None,
        "cosine": min(1.0, max(-1.0, dot / math.sqrt(x2 * y2))) if x2 and y2 else None,
        "coordinate_sign_agreement": same_sign / size,
        "max_abs": maximum,
    }


def policy_summary(result):
    initial = result["phases"]["initial"]["contexts"]
    summaries = {}
    for arm, phase in result["phases"].items():
        training = {"positive": 0, "negative": 0}
        heldout = {"positive": [], "negative": []}
        delta_heldout = {"positive": [], "negative": []}
        kls = {"heldout": [], "training": []}
        entropies = {"heldout": [], "training": []}
        count = 0
        for row, ref in zip(phase["contexts"], initial, strict=True):
            assert row["split"] == ref["split"]
            x, y = np.array(row["selected_logps"]), np.array(ref["selected_logps"])
            if row["split"] == "training":
                kind = "positive" if row["coefficient"] >= 0 else "negative"
                training[kind] += float(row["coefficient"] * np.sum(x - y))
                count += len(x)
            else:
                kind = "positive" if row["positive"] else "negative"
                heldout[kind].extend(x.tolist())
                delta_heldout[kind].extend((x - y).tolist())
            kls[row["split"]].extend(p["initial_to_post_kl"] for p in row["probes"])
            entropies[row["split"]].extend(p["entropy"] for p in row["probes"])
        shifts = {k: float(np.mean(v)) for k, v in delta_heldout.items()}
        summaries[arm] = {
            "training_weighted_delta": training,
            "training_signed_delta": sum(training.values()),
            "training_probed_actions": count,
            "heldout_selected_logp": {k: float(np.mean(v)) for k, v in heldout.items()},
            "heldout_selected_logp_delta": shifts,
            "heldout_signed_delta": (shifts["positive"] - shifts["negative"]) / 2,
            "mean_full_kl": {k: float(np.mean(v)) for k, v in kls.items()},
            "mean_full_entropy": {k: float(np.mean(v)) for k, v in entropies.items()},
        }
    return summaries


def rank(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def adaptive(b, c):
    field = "gradient_difference"
    rows = c["turns"]
    assert [(x["attempt"], x["turn"]) for x in b["turns"]] == [
        (x["attempt"], x["turn"]) for x in rows
    ]
    norms = [x[field]["reference_norm"] for x in rows]
    central = median(v for v in norms if v > 0)
    consequential = [
        n >= central and x[field]["relative_l2"] >= 0.15 for n, x in zip(norms, rows, strict=True)
    ]
    metrics = {}
    for rule, delta in c["adaptive_delta_vs_c"].items():
        chosen = [x["dense_vs_current_max"] > float(rule) for x in rows]
        tp = sum(a and y for a, y in zip(chosen, consequential, strict=True))
        fp, fn = sum(chosen) - tp, sum(consequential) - tp
        time_estimate = sum(
            x["seconds"] if cached else d["seconds"]
            for x, d, cached in zip(rows, b["turns"], chosen, strict=True)
        )
        metrics[rule] = {
            "requests": len(rows),
            "cached": sum(chosen),
            "true_positives": tp,
            "false_positives": fp,
            "false_negatives": fn,
            "sensitivity": tp / (tp + fn) if tp + fn else None,
            "fraction_avoiding_cached": 1 - sum(chosen) / len(rows),
            "adam_delta_vs_c": delta,
            "seconds_excluding_oracle": time_estimate,
            "fraction_saved_excluding_oracle": 1 - time_estimate / c["gradient_seconds"],
        }
    observed = [x for x in rows if x[field]["relative_l2"] is not None]
    ref = rank([x[field]["relative_l2"] for x in observed])
    assoc = {}
    for key, values in {
        "max_drift": [x["dense_vs_current_max"] for x in observed],
        "rms_drift": [x["dense_vs_current_rms"] for x in observed],
        "advantage_weighted_drift": [x["dense_vs_current_adv_weighted"] for x in observed],
        "prompt": [x["prompt"] for x in observed],
        "completion": [x["completion"] for x in observed],
        "absolute_advantage": [abs(x["advantage"]) for x in observed],
    }.items():
        r = rank(values)
        assoc[key] = float(np.corrcoef(r, ref)[0, 1]) if np.std(r) and np.std(ref) else None
    return {"rules": metrics, "nonzero_cached_norm_median": central, "spearman": assoc}


def gate(comparisons):
    trial = {}
    for fixture, output in comparisons.items():
        if output["policy"] is None:
            continue
        results = {k: read(RESULTS / fixture / f"{k}.json") for k in "ABC"}
        b, c = (output["policy"][k] for k in "BC")
        shift = c["heldout_signed_delta"] - b["heldout_signed_delta"]
        sign_shifts = {
            key: c["heldout_selected_logp_delta"][key] - b["heldout_selected_logp_delta"][key]
            for key in ("positive", "negative")
        }
        kl_b, kl_c = (x["mean_full_kl"]["heldout"] for x in (b, c))
        relative_update = output["arm_pairs"]["B_vs_C"]["overall"]["delta"]["relative_l2_to_first"]
        trial[fixture] = {
            "signed_C_minus_B": shift,
            "heldout_sign_C_minus_B": sign_shifts,
            "kl_B": kl_b,
            "kl_C": kl_c,
            "directional_pass": shift >= max(0.002, abs(b["heldout_signed_delta"]) / 10)
            and sign_shifts["positive"] > -0.002
            and sign_shifts["negative"] < 0.002
            and kl_c <= max(1.25 * kl_b, kl_b + 0.001),
            "optimizer_delta_relative_to_B": relative_update,
            "material_optimizer_diagnostic": relative_update >= 0.10,
            "guard_advantage_pass": not results["B"]["would_update"]
            and results["C"]["would_update"],
        }
    if len(trial) != 3:
        return None
    rules = {
        limit: rule["sensitivity"] is not None
        and rule["sensitivity"] >= 0.80
        and rule["fraction_avoiding_cached"] >= 0.70
        and rule["adam_delta_vs_c"]["relative_l2"] <= 0.05
        and rule["fraction_saved_excluding_oracle"] >= 0.30
        for limit, rule in comparisons["typical"]["adaptive"]["rules"].items()
    }
    direction = sum(row["directional_pass"] for row in trial.values())
    guard = sum(row["guard_advantage_pass"] for row in trial.values())
    return {
        "fixtures": trial,
        "directional_groups_passing": direction,
        "guard_groups_passing": guard,
        "adaptive_rules_passing_heldback": rules,
        "online_gate": direction >= 2 or guard >= 2,
    }


def main():
    comparisons = {}
    for fixture, info in read(RESULTS / "inventory.json")["fixtures"].items():
        local = WORK / fixture
        out = RESULTS / fixture
        if not all((out / f"{arm}.json").is_file() for arm in "ABC"):
            continue
        items = {k: read(out / f"{k}.json") for k in "ABC"}
        matched = list(zip(items["B"]["turns"], items["C"]["turns"], strict=True))
        replayed = [(b, c) for b, c in matched if b["replayed"]]
        comparisons[fixture] = {
            "group": info["group"],
            "A_archived_byte_match": dict(archived_byte_match(local / "A.safetensors", info)),
            "archive_guard": {
                k: {"would_update": d["would_update"], "rejected_turns": d["rejected_turns"]}
                for k, d in items.items()
            },
            "current_score_cross_check": {
                "dense_replay_turns": len(replayed),
                "mismatches_in_max_archive_drift": sum(
                    b["accepted_drift"] != c["archive_max"] for b, c in replayed
                ),
                "dense_replay_turns_if_using_C_scores_as_behavior": sum(
                    c["dense_vs_current_max"] > 0.2 for b, c in matched
                ),
            },
            "arm_pairs": {
                f"{k}_vs_{ref}": reduce_pair(
                    local / f"{k}.safetensors", local / f"{ref}.safetensors"
                )
                for k, ref in (("B", "A"), ("B", "C"), ("A", "C"))
            },
            "adaptive": adaptive(items["B"], items["C"]),
            "policy": policy_summary(read(out / "policy.json"))
            if (out / "policy.json").is_file()
            else None,
        }
        (out / "summary.json").write_text(
            json.dumps(comparisons[fixture], indent=2, allow_nan=False) + "\n"
        )
    decision = gate(comparisons)
    if decision is not None:
        (RESULTS / "decision.json").write_text(
            json.dumps(decision, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
