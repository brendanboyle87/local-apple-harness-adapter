"""Replay complete GRPO groups from archived weights, moments and fixed trajectories."""

import argparse
import fcntl
import json
import math
import os
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten, tree_unflatten

import apple_harness_adapter
from apple_harness_adapter.backends.lfm3 import LFM3Policy
from apple_harness_adapter.checkpoint import _restore_state
from apple_harness_adapter.grpo import GRPO, gradient_norm
from apple_harness_adapter.trace import Rollout, Turn, group_advantages

from ..benchmarks.run import footprint, provenance, system
from ..models import spans
from ..phase2.depth import DepthProblem
from .inventory import RESULTS, ROOT, read, sha

WORK = Path("runs/cachegrad-phase3")
RULES = (0.20, 0.50)


def atomic(path, data):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def archive(fixture):
    row = read(RESULTS / "inventory.json")["fixtures"][fixture]
    folder = ROOT / f"training/group-{row['group']:04d}"
    metrics = read(folder / "metrics.json")
    rollouts = []
    for i, path in enumerate(sorted(folder.glob("attempt-*.json"))):
        assert sha(path) == row["trace_hashes"][path.name]
        trace = read(path)
        turns = tuple(
            Turn(
                tuple(t["prompt_token_ids"]),
                tuple(t["completion_token_ids"]),
                tuple(t["per_token_logps"]),
                t["sampling_params"]["temperature"],
            )
            for t in trace["turns"]
            if t["role"] == "agent" and t["trainable"] and not t["discarded"]
        )
        assert len(turns) == metrics["turns"][i]
        rollouts.append(
            Rollout(
                trace["task_name"],
                turns,
                metrics["correctness"][i],
                metrics["tool_calls"][i],
                metrics["blocked_tool_calls"][i],
            )
        )
    assert group_advantages(rollouts) == row["advantages"]
    return row, rollouts


def policy_for(row):
    plan = read(ROOT / "plan.json")
    assert (
        Path(apple_harness_adapter.__file__).resolve().parent
        == (ROOT / "engine/apple_harness_adapter").resolve()
    )
    policy = LFM3Policy(plan["model"], plan["revision"], plan["rank"], plan["training_seed"])
    adapter = Path(row["pre_adapter"])
    assert sha(adapter / "adapters.safetensors") == row["pre_adapter_sha256"]
    policy.load_adapter(adapter)
    return policy, plan


def problem(policy, turn, advantage):
    start = len(turn.prompt_token_ids) - 1
    count = len(turn.completion_token_ids)
    return DepthProblem(
        policy.model,
        mx.array(turn.input_ids[:-1])[None],
        mx.array([0] * start + [int(t) for t in turn.completion_token_ids]),
        mx.array([0.0] * start + [-advantage] * count),
        start,
        spans(start + 1, count, policy.prefill_step_size, 1),
        turn.temperature,
    )


def compare_arrays(a, b):
    # Per-request check on device. Compress the comparison to three scalars.
    sq_a = sum(mx.sum(x * x) for x in a.values())
    sq_b = sum(mx.sum(x * x) for x in b.values())
    sq_diff = sum(mx.sum((a[k] - y) ** 2) for k, y in b.items())
    mx.eval(sq_a, sq_b, sq_diff)
    an, bn, en = (math.sqrt(x.item()) for x in (sq_a, sq_b, sq_diff))
    return {
        "reference_norm": bn,
        "norm": an,
        "relative_l2": en / bn if bn else None,
        "cosine": max(-1.0, min(1.0, (an**2 + bn**2 - en**2) / (2 * an * bn)))
        if an and bn
        else None,
    }


def delta_stats(a, b):
    diff = [mx.max(mx.abs(a[k] - v)) for k, v in b.items()]
    mx.eval(diff)
    peaks = [x.item() for x in diff]
    return {"max_abs": max(peaks), "differing_tensors": sum(x != 0 for x in peaks)}


def load_optimizer(policy, row, plan):
    path = Path(row["pre_state"])
    assert sha(path) == row["pre_state_sha256"]
    opt = optim.Adam(learning_rate=plan["learning_rate"])
    opt.init(policy.model.trainable_parameters())
    _restore_state(path, policy, opt, row["pre_steps"])
    mx.eval(opt.state)
    return opt


def update(policy, row, plan, gradients, initial):
    policy.model.update(tree_unflatten(list(initial.items())))
    opt = load_optimizer(policy, row, plan)
    accum_bytes = sum(v.nbytes for v in gradients.values())
    opt_bytes = sum(v.nbytes for _, v in tree_flatten(opt.state))
    raw_tree = tree_unflatten(list(gradients.items()))
    mx.reset_peak_memory()
    start = perf_counter()
    norm = gradient_norm(raw_tree)
    assert math.isfinite(norm) and norm > 0
    clipped = {k: v / norm for k, v in gradients.items()} if norm > 1 else gradients
    mx.eval(clipped)
    opt.update(policy.model, tree_unflatten(list(clipped.items())))
    mx.eval(policy.model.parameters(), opt.state)
    mx.synchronize()
    duration = perf_counter() - start
    peak = mx.get_peak_memory()
    after = dict(tree_flatten(policy.model.trainable_parameters()))
    deltas = {k: after[k] - v for k, v in initial.items()}
    opt_flat = dict(tree_flatten(opt.state))
    finite = [mx.all(mx.isfinite(x)) for x in (*deltas.values(), *opt_flat.values())]
    mx.eval(deltas, finite)
    assert all(x.item() for x in finite)
    stats = {
        "global_norm": norm,
        "clip_scale": min(1.0, 1 / norm),
        "optimizer_seconds": duration,
        "optimizer_peak_mlx_bytes": peak,
        "grad_accum_payload_bytes": accum_bytes,
        "optimizer_payload_bytes": opt_bytes,
        "optimizer_step": opt.step.item(),
        "max_parameter_delta": max(mx.max(mx.abs(x)).item() for x in deltas.values()),
    }
    assert stats["max_parameter_delta"] > 0 and opt.step.item() == row["post_steps"]
    return after, deltas, opt_flat, clipped, stats


def save_update(folder, method, after, deltas, opt, clipped, raw):
    prefix = folder / f"{method}.safetensors"
    data = {
        f"{kind}.{k}": value
        for kind, tree in (
            ("weights", after),
            ("delta", deltas),
            ("opt", opt),
            ("clipped", clipped),
            ("grad", raw),
        )
        for k, value in tree.items()
    }
    mx.save_safetensors(str(prefix), data)


def replay(fixture, arm):
    row, rollouts = archive(fixture)
    before = system()
    policy, plan = policy_for(row)
    mx.set_cache_limit(4 * 2**30)
    # Keep the initial Adam resident during gradient measurement, as in production.
    optimizer = load_optimizer(policy, row, plan)
    initial = dict(tree_flatten(policy.model.trainable_parameters()))
    trainer = GRPO(policy, plan["learning_rate"], plan["max_logprob_drift"]) if arm == "A" else None
    folder = WORK / fixture
    folder.mkdir(parents=True, exist_ok=True)
    turns_dir = folder / "dense-turns"
    turns_dir.mkdir(exist_ok=True)
    results_dir = RESULTS / fixture
    results_dir.mkdir(exist_ok=True)
    results_path = results_dir / f"{arm}.json"
    reports = []
    timed = instrument = 0.0
    resident = mx.get_active_memory()
    peak = resident
    aggregate = None
    hybrids = {limit: None for limit in RULES}
    check_methods = set()
    for i, (rollout, advantage) in enumerate(zip(rollouts, row["advantages"], strict=True), 1):
        token_total = sum(len(t.completion_token_ids) for t in rollout.turns)
        weight = 1 / (len(rollouts) * token_total)
        for j, turn in enumerate(rollout.turns, 1):
            print(f"{fixture}/{arm} attempt {i} turn {j}", flush=True)
            prompt, completion = len(turn.prompt_token_ids), len(turn.completion_token_ids)
            started = perf_counter()
            mx.reset_peak_memory()
            if arm == "A":
                (loss, raw_drift), grad_tree = trainer.loss_and_grad(policy.model, turn, advantage)
                raw = float(raw_drift.item())
                grads = dict(tree_flatten(grad_tree))
                scores = None
                own_peak = mx.get_peak_memory()
                method = "production_dense"
            else:
                method = (
                    "checkpointed"
                    if arm == "B"
                    else "cached_depth"
                    if prompt * completion <= 1_200_000 and prompt <= 4500
                    else "slab_depth"
                )
                scores, grad_tree, stats = problem(policy, turn, advantage).run(
                    method, "fp32" if arm == "B" else "sampler"
                )
                scores = scores[prompt - 1 :]
                grads = dict(tree_flatten(grad_tree))
                raw = float(mx.max(mx.abs(scores - mx.array(turn.old_logprobs))).item())
                own_peak = stats["peak_mlx_bytes"]
            accepted_drift = raw
            replayed = math.isfinite(raw) and raw > plan["max_logprob_drift"] and arm != "C"
            if replayed:
                accepted_drift = float(
                    mx.max(
                        mx.abs(policy.replay_sampling_logprobs(turn) - mx.array(turn.old_logprobs))
                    ).item()
                )
            contribution = {k: v * weight for k, v in grads.items()}
            aggregate = (
                contribution
                if aggregate is None
                else {k: aggregate[k] + v for k, v in contribution.items()}
            )
            mx.eval(aggregate)
            mx.synchronize()
            elapsed = perf_counter() - started
            timed += elapsed
            peak = max(peak, own_peak, mx.get_peak_memory())
            diag = perf_counter()
            if scores is None:
                scores = policy.score(policy.model, turn)
            vector = np.array(scores.astype(mx.float32))
            diff = vector - np.array(turn.old_logprobs)
            report = {
                "attempt": i,
                "turn": j,
                "prompt": prompt,
                "completion": completion,
                "method": method,
                "advantage": advantage,
                "weight": weight,
                "seconds": elapsed,
                "archive_max": raw,
                "archive_rms": float(np.sqrt(np.mean(diff**2))),
                "accepted_drift": accepted_drift,
                "replayed": replayed,
                "accepted": math.isfinite(accepted_drift)
                and accepted_drift <= plan["max_logprob_drift"],
                "peak_mlx_bytes": own_peak,
                **footprint(),
            }
            other = turns_dir / f"{i:02d}-{j:02d}.safetensors"
            if arm == "B":
                mx.save_safetensors(
                    str(other),
                    {"score": mx.array(vector), **{f"g.{k}": v for k, v in contribution.items()}},
                )
            if arm == "C":
                if method not in check_methods:
                    sampler = policy.replay_sampling_logprobs(turn)
                    drift = float(mx.max(mx.abs(sampler - scores)).item())
                    report["checked_current_sampler_drift"] = drift
                    if drift != 0:
                        raise ValueError(f"Sampler-shaped score differed by {drift}")
                    check_methods.add(method)
                dense = mx.load(str(other))
                ds = np.array(dense.pop("score"))
                b_grad = {k[2:]: v for k, v in dense.items()}
                error = ds - vector
                report.update(
                    dense_vs_current_max=float(np.max(np.abs(error))),
                    dense_vs_current_rms=float(np.sqrt(np.mean(error**2))),
                    dense_vs_current_adv_weighted=float(abs(advantage) * np.mean(np.abs(error))),
                    gradient_difference=compare_arrays(b_grad, contribution),
                )
                for limit in RULES:
                    arm_grad = contribution if report["dense_vs_current_max"] > limit else b_grad
                    values = {k: np.array(v) for k, v in arm_grad.items()}
                    if hybrids[limit] is None:
                        hybrids[limit] = values
                    else:
                        for k, value in values.items():
                            hybrids[limit][k] += value
                del dense, b_grad, arm_grad, values
            reports.append(report)
            instrument += perf_counter() - diag
            atomic(results_dir / f"{arm}-progress.json", reports)
    clip_input = aggregate
    del optimizer
    after, delta, opt_state, clipped, opt_stats = update(policy, row, plan, clip_input, initial)
    save_update(folder, arm, after, delta, opt_state, clipped, clip_input)
    archive_check = None
    if arm == "A":
        archived_path = Path(row["post_adapter"]) / "adapters.safetensors"
        state_file = Path(row["post_state"])
        assert (
            sha(archived_path) == row["post_adapter_sha256"]
            and sha(state_file) == row["post_state_sha256"]
        )
        actual = mx.load(str(archived_path))
        actual_state = mx.load(str(state_file))
        arch_delta = {k: v - initial[k] for k, v in actual.items()}
        archive_check = {
            "adapter": delta_stats(after, actual),
            "optimizer": delta_stats(opt_state, {k: actual_state[k] for k in opt_state}),
            "historical_delta_comparison": compare_arrays(delta, arch_delta),
        }
    rules = {}
    if arm == "C":
        for limit, gradient in hybrids.items():
            _, mixed_delta, _, _, _ = update(
                policy, row, plan, {k: mx.array(v) for k, v in gradient.items()}, initial
            )
            rules[str(limit)] = compare_arrays(mixed_delta, delta)
    after_system = system()
    rejected = [f"{x['attempt']}/{x['turn']}" for x in reports if not x["accepted"]]
    atomic(
        results_path,
        {
            **provenance(),
            "arm": arm,
            "fixture": fixture,
            "group": row["group"],
            "system_before": before,
            "system_after": after_system,
            "adapter_sha256": row["pre_adapter_sha256"],
            "adam_sha256": row["pre_state_sha256"],
            "turns": reports,
            "resident_mlx_bytes": resident,
            "gradient_seconds": timed,
            "instrumentation_seconds": instrument,
            "complete_gradient_peak_mlx_bytes": peak,
            "would_update": not rejected,
            "rejected_turns": rejected,
            "historical_check": archive_check,
            "optimizer": opt_stats,
            "adaptive_delta_vs_c": rules,
        },
    )
    (results_dir / f"{arm}-progress.json").unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=("low", "typical", "high"))
    parser.add_argument("arm", choices=("A", "B", "C"))
    args = parser.parse_args()
    assert mx.__version__ == ("0.32.4" if args.arm == "A" else "0.32.5")
    assert os.getenv("MLX_SDPA_VJP_FALLBACK") == ("1" if args.arm == "C" else "0")
    with Path("runs/.lfm3-workload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        replay(args.fixture, args.arm)
