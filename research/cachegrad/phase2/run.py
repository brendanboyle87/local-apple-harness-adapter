"""Run matched archived LFM3 gradient measurements in one local process per case."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.generate import generate_step

from apple_harness_adapter.backends.lfm3 import LFM3Policy

from ..benchmarks.run import (
    MODEL_REVISION,
    footprint,
    lfm3_model,
    lfm3_problem,
    provenance,
    system,
)
from ..models import assert_agreement, compare_outputs, spans, to_host
from .depth import DepthProblem
from .workload import LFM, read

ROOT = Path("research/cachegrad/phase2/results")
TOL = dict(score_atol=0.0, grad_rtol=0.02, grad_atol=2e-6)
MODEL = "LiquidAI/LFM3-1.7B-MLX-bf16"


def fixture(case):
    return read(ROOT / "workload.json")["fixtures"][case]


def archived_problem(case, model=None):
    row = fixture(case)
    adapter = LFM / f"group-{row['group'] - 1:04d}" / "adapter"
    turn = read(Path(row["attempt"]))["turns"][row["turn_index"]]
    prompt, completion = turn["prompt_token_ids"], turn["completion_token_ids"]
    temperature = turn["sampling_params"]["temperature"]
    assert len(prompt) == row["prompt"] and len(completion) == row["completion"]
    if model is None:
        policy = LFM3Policy(MODEL, MODEL_REVISION, rank=32, seed=733)
        policy.load_adapter(adapter)
        model = policy.model
    coeff = -row["advantage"] / (row["group_size"] * row["attempt_completion_total"])
    start = len(prompt) - 1
    prefill = LFM3Policy.prefill_step_size
    problem = DepthProblem(
        model,
        mx.array([(prompt + completion)[:-1]]),
        mx.array([0] * start + completion),
        mx.array([0.0] * start + [coeff] * len(completion)),
        start,
        spans(len(prompt), len(completion), prefill, 1),
        temperature,
    )
    details = {
        **row,
        "prefill": prefill,
        "decode": 1,
        "temperature": temperature,
        "token_cotangent": coeff,
        "adapter": str(adapter),
        "prompt_sha256": hashlib.sha256(np.asarray(prompt, dtype="<i4")).hexdigest(),
        "completion_sha256": hashlib.sha256(np.asarray(completion, dtype="<i4")).hexdigest(),
    }
    return problem, prompt, completion, np.array(turn["per_token_logps"]), details


def forced_scores(model, prompt, completion, temperature, prefill):
    tokens = iter(completion)

    def sampler(_):
        return mx.array([next(tokens, completion[-1])], dtype=mx.uint32)

    scores = []
    for expected, (chosen, raw_logp) in zip(
        completion,
        generate_step(
            mx.array(prompt),
            model,
            max_tokens=len(completion),
            prefill_step_size=prefill,
            sampler=sampler,
            stream=mx.default_stream(mx.default_device()),
        ),
        strict=True,
    ):
        assert chosen == expected
        scaled = raw_logp / temperature
        scores.append((scaled[chosen] - mx.logsumexp(scaled)).item())
    return np.array(scores)


def score_error(scores, expected):
    diff = scores - expected
    return {
        "max_absolute": float(np.max(np.abs(diff))),
        "rms": float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))),
    }


def measured(p, method, *, profile=False):
    scores, gradients, stats = p.run(method, "sampler", profile_backward=profile)
    stats.update(footprint())
    if method in ("slab_depth", "cached_depth"):
        sizes = [end - first for first, end in p.blocks if end - first > 1]
        stats["depth_remat_token_layer_visits"] = len(p.model.layers) * sum(sizes)
        stats["depth_remat_model_layer_calls"] = len(p.model.layers) * len(sizes)
        stats["recomputed_model_layer_calls"] += stats["depth_remat_model_layer_calls"]
    return to_host(scores, gradients, stats)


def describe(p, actual, reference, current, archived):
    scores, _, stats = actual
    weights = np.array(p.weights)
    info = {
        "stats": stats,
        "loss": float(np.dot(scores.astype(np.float64), weights)),
        "scores": scores[p.start :].tolist(),
        "vs_current_sampler": score_error(scores[p.start :], current),
        "vs_archive": score_error(scores[p.start :], archived),
    }
    if reference is not None:
        info["vs_reference"] = compare_outputs(actual, reference, weights)
    return info


def validate(p, actual, reference, recorded):
    try:
        c = assert_agreement(actual, reference, np.array(p.weights), **TOL)
        assert c["gradient"]["relative_l2"] <= TOL["grad_rtol"]
        assert np.array_equal(actual[0][p.start :], recorded), "sampler scores drifted"
        return "pass"
    except AssertionError as exc:
        return f"fail: {exc}"


def run(args):
    if args.case == "pilot":
        model, tokenizer = lfm3_model("bf16")
        raw = read(Path("research/cachegrad/results/slabs-lfm3-profile.json"))["cases"][-1]
        p1, current, _ = lfm3_problem(model, tokenizer, (1024, 32, 256, 1), raw["completions"])
        p = DepthProblem(
            model, p1.tokens, p1.targets, p1.weights, p1.start, p1.blocks, p1.temperature
        )
        archived = np.array(raw["sampling_scores"])
        settings = {
            "prompt": 1024,
            "completion": 32,
            "prefill": 256,
            "decode": 1,
            "adapter": "Phase 1 rank-2 seeded factors",
        }
        shape = None
    else:
        p, prompt, completion, archived, settings = archived_problem(args.case)
        current = forced_scores(p.model, prompt, completion, p.temperature, settings["prefill"])
        shape = None
        if args.shape_check:
            shape = score_error(
                forced_scores(p.model, prompt, completion, p.temperature, 1024), current
            )
    mx.clear_cache()
    settings.update(
        {
            "model_revision": MODEL_REVISION,
            "trainable_tensors": len(p.names),
            "trainable_parameters": sum(value.size for value in p.parameters),
            "trainable_payload_bytes": sum(value.nbytes for value in p.parameters),
            "blocks": p.blocks,
        }
    )
    methods = args.methods or (
        ["checkpointed"]
        if args.native
        else [
            "checkpointed",
            "unsegmented",
            "slab_views",
            "slab_depth",
        ]
    )
    if args.controls:
        methods += ["detached_kv", "detached_conv"]
    out = {
        **provenance(),
        "case": args.case,
        "settings": settings,
        "system_before": args.system_before,
        "methods": methods,
        "runs": [],
        "allocator_cache_limit_bytes": args.cache_limit_gib * 2**30
        if args.cache_limit_gib
        else None,
        "archive_vs_current_sampler": score_error(current, archived),
        "archived_scores": archived.tolist(),
        "current_sampler_scores": current.tolist(),
        "prefill_1024_vs_archive_shape": shape,
        "tolerances": TOL,
    }

    if args.scores_only:
        out["methods"] = []
        out["system_after"] = system()
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
        return

    for method in methods:
        print(f"{args.case} warm-up {method}", flush=True)
        p.run(method, "sampler")
    for repeat in range(args.repeats):
        records = {}
        order = methods if repeat % 2 == 0 else list(reversed(methods))
        for method in order:
            print(f"{args.case} repeat {repeat + 1} {method}", flush=True)
            records[method] = measured(p, method)
        reference = records.get("unsegmented")
        result = {}
        for method, actual in records.items():
            info = describe(p, actual, reference, current, archived)
            if (
                method in ("unsegmented", "slab_views", "slab_depth", "cached_depth")
                and reference is not None
            ):
                info["validation"] = validate(p, actual, reference, current)
            if method.startswith("detached_") and reference is not None:
                error = info["vs_reference"]
                info["negative_control_pass"] = (
                    error["scores_max_absolute"] == 0.0
                    and validate(p, actual, reference, current) != "pass"
                )
            result[method] = info
        out["runs"].append(result)
        out["system_after"] = system()
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    if args.profile:
        out["profiles"] = {}
        for method in ("slab_views", "slab_depth"):
            print(f"{args.case} diagnostic {method}", flush=True)
            actual = measured(p, method, profile=True)
            detail = describe(p, actual, reference, current, archived)
            detail["validation"] = validate(p, actual, reference, current)
            out["profiles"][method] = detail
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=("pilot", "short", "median", "upper"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--cache-limit-gib", type=int, default=0)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--controls", action="store_true")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--shape-check", action="store_true")
    parser.add_argument("--scores-only", action="store_true", help="Only replay prompt and tokens")
    parser.add_argument("--methods", nargs="+")
    args = parser.parse_args()
    expected = "0" if args.native else "1"
    if os.environ.get("MLX_SDPA_VJP_FALLBACK") != expected:
        parser.error(f"Set MLX_SDPA_VJP_FALLBACK={expected}")
    args.system_before = system()
    if args.cache_limit_gib:
        mx.set_cache_limit(args.cache_limit_gib * 2**30)
    with Path("runs/.lfm3-workload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args)


if __name__ == "__main__":
    main()
