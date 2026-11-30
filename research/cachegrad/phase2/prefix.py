"""Two fixed LFM3 continuations with shared prefill and optional delayed backward."""

import argparse
import fcntl
import json
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np

from ..benchmarks.run import footprint, provenance, system
from ..models import assert_agreement, capture, compare_outputs, restore, to_host
from ..segmented import State
from .run import TOL, archived_problem, forced_scores, score_error


def prefix(p, params):
    state = capture(p.model.make_cache())
    for block in p.blocks:
        if block[0] >= p.start:
            break
        state, _ = p.transition(params, state, block, "sampler")
    return state


def suffix(p, params, state):
    p.update(params)
    cache = restore(p.model.make_cache(), state)
    pieces = []
    for first, end in p.blocks:
        if first < p.start:
            continue
        h = p.model.model(p.tokens[:, first:end], cache=cache)
        pieces.append(p.selected(h, first, end, "sampler"))
    return mx.concatenate(pieces)


def step(problems, method):
    primary = problems[0]
    params = primary.parameters
    weights = [p.weights[p.start :] for p in problems]
    n_params = len(params)
    mx.synchronize()
    mx.clear_cache()
    resident = mx.get_active_memory()
    mx.reset_peak_memory()
    done = []
    forward = backward = 0.0
    state_bytes = adjoint_bytes = 0
    started = perf_counter()
    try:
        if method == "independent":
            grads = None
            for p in problems:
                mark = perf_counter()

                def objective(*params):
                    return [p.direct(params, "unsegmented", "sampler")[p.start :]]

                [scores], g = mx.vjp(objective, list(params), [p.weights[p.start :]])
                mx.eval(scores)
                forward += perf_counter() - mark
                mark = perf_counter()
                grads = g if grads is None else [a + b for a, b in zip(grads, g, strict=True)]
                mx.eval(grads)
                backward += perf_counter() - mark
                done.append(scores)
        elif method == "shared_graph":
            mark = perf_counter()

            def objective(*params):
                state = prefix(primary, params)
                return [suffix(p, params, state) for p in problems]

            done, grads = mx.vjp(objective, list(params), weights)
            mx.eval(done)
            forward = perf_counter() - mark
            mark = perf_counter()
            mx.eval(grads)
            backward = perf_counter() - mark
        else:
            mark = perf_counter()
            state = prefix(primary, params)
            mx.eval(state.tensors)
            state_bytes = state.nbytes
            forward = perf_counter() - mark
            param_sum = carry_sum = None
            for p, weight in zip(problems, weights, strict=True):
                mark = perf_counter()

                def objective(*args):
                    return [suffix(p, args[:n_params], State(args[n_params:], state.metadata))]

                [scores], g = mx.vjp(objective, [*params, *state.tensors], [weight])
                mx.eval(scores)
                forward += perf_counter() - mark
                mark = perf_counter()
                param = g[:n_params]
                carry = [x.astype(mx.float32) for x in g[n_params:]]
                param_sum = (
                    param
                    if param_sum is None
                    else [a + b for a, b in zip(param_sum, param, strict=True)]
                )
                carry_sum = (
                    carry
                    if carry_sum is None
                    else [a + b for a, b in zip(carry_sum, carry, strict=True)]
                )
                mx.eval(param_sum, carry_sum)
                adjoint_bytes = max(adjoint_bytes, sum(x.nbytes for x in carry_sum))
                backward += perf_counter() - mark
                done.append(scores)

            mark = perf_counter()

            def prefix_outputs(*params):
                return list(prefix(primary, params).tensors)

            incoming = [g.astype(x.dtype) for g, x in zip(carry_sum, state.tensors, strict=True)]
            _, g = mx.vjp(prefix_outputs, list(params), incoming)
            grads = [a + b for a, b in zip(param_sum, g, strict=True)]
            mx.eval(grads)
            backward += perf_counter() - mark
        scores = mx.concatenate(done)
        mx.eval(scores)
        mx.synchronize()
        duration = perf_counter() - started
        n_prefill = sum(first < primary.start for first, _ in primary.blocks)
        prefix_forward = (
            1 if method == "shared_graph" else len(problems) if method == "independent" else 2
        )
        prefix_backward = len(problems) if method == "independent" else 1
        stats = {
            "peak_mlx_bytes": mx.get_peak_memory(),
            "resident_mlx_bytes": resident,
            "allocator_cache_end_bytes": mx.get_cache_memory(),
            "forward_seconds": forward,
            "backward_seconds": backward,
            "total_seconds": duration,
            "gradient_bytes": sum(x.nbytes for x in grads),
            "saved_prefix_payload_bytes": state_bytes,
            "summed_adjoint_payload_bytes": adjoint_bytes,
            "prefill_forward_calls": n_prefill * prefix_forward,
            "prefill_backward_calls": n_prefill * prefix_backward,
            "prefill_forward_token_positions": primary.start * prefix_forward,
            "prefill_backward_token_positions": primary.start * prefix_backward,
            "prefill_forward_layer_visits": n_prefill * prefix_forward * len(primary.model.layers),
            "prefill_backward_layer_visits": n_prefill
            * prefix_backward
            * len(primary.model.layers),
            **footprint(),
        }
        return to_host(scores, dict(zip(primary.names, grads, strict=True)), stats)
    finally:
        primary.update(params)


def run(output, repeats):
    before = system()
    p, prompt, a, arc_a, config_a = archived_problem("short")
    other, other_prompt, b, arc_b, config_b = archived_problem("prefix_partner", p.model)
    assert prompt == other_prompt and p.temperature == other.temperature
    assert config_a["adapter"] == config_b["adapter"]
    assert p.blocks[:1] == other.blocks[:1] and p.blocks[0][1] == p.start
    assert a != b
    models = (p, other)
    current = np.concatenate(
        [
            forced_scores(job.model, prompt, tokens, job.temperature, details["prefill"])
            for job, tokens, details in zip(models, (a, b), (config_a, config_b), strict=True)
        ]
    )
    weights = np.concatenate([np.array(job.weights[job.start :]) for job in models])
    methods = ("independent", "shared_graph", "delayed")
    out = {
        **provenance(),
        "system_before": before,
        "fixtures": [config_a, config_b],
        "score_vs_archive": score_error(current, np.concatenate([arc_a, arc_b])),
        "tolerances": TOL,
        "runs": [],
    }
    for method in methods:
        print("prefix warm-up", method, flush=True)
        step(models, method)
    for r in range(repeats):
        arms = {}
        for method in methods if r % 2 == 0 else reversed(methods):
            print("prefix repeat", r + 1, method, flush=True)
            arms[method] = step(models, method)
        result = {}
        for name, arm in arms.items():
            try:
                cmp = assert_agreement(arm, arms["independent"], weights, **TOL)
                assert cmp["gradient"]["relative_l2"] <= TOL["grad_rtol"]
                assert np.array_equal(arm[0], current), "sampler scores drifted"
                check = "pass"
            except AssertionError as exc:
                check = f"fail: {exc}"
            result[name] = {
                "stats": arm[2],
                "sampled_scores": arm[0].tolist(),
                "sampler_error": score_error(arm[0], current),
                "validation": check,
                "loss": float(np.dot(arm[0].astype(np.float64), weights)),
                "vs_independent": compare_outputs(arm, arms["independent"], weights),
            }
        out["runs"].append(result)
        out["system_after"] = system()
        output.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    with Path("runs/.lfm3-workload.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, args.repeats)
