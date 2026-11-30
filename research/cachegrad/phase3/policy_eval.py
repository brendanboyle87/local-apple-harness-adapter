"""Evaluate fixed contexts with a common, one-token LFM3 sampler-shaped forward."""

import argparse
import fcntl
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
from mlx.utils import tree_unflatten

from apple_harness_adapter.trace import Turn

from ..benchmarks.run import provenance, system
from .inventory import RESULTS, read, sha
from .replay import WORK, archive, atomic, policy_for


def sampler(model, prompt, actions, temperature, prefill_size, count):
    cache = model.make_cache()
    inputs = mx.array(prompt + actions[: count - 1])[None]
    prefix = len(prompt) - 1
    for start in range(0, prefix, prefill_size):
        model(inputs[:, start : min(prefix, start + prefill_size)], cache=cache)
        mx.eval([part.state for part in cache])
    selected = []
    full = {}
    probe = {0, count // 2, count - 1}
    for t, action in enumerate(actions[:count]):
        logits = model(inputs[:, prefix + t : prefix + t + 1], cache=cache)[:, -1, :]
        logprobs = (logits - mx.logsumexp(logits, keepdims=True))[0]
        mx.eval(logprobs)
        scaled = logprobs / temperature
        selected.append((scaled[action] - mx.logsumexp(scaled)).item())
        if t in probe:
            values = np.array(scaled.astype(mx.float32), dtype=np.float64)
            shifted = values - np.max(values)
            full[t] = shifted - np.log(np.exp(shifted).sum())
    return np.asarray(selected), full


def contexts(rollouts, metadata):
    for i, (rollout, advantage) in enumerate(zip(rollouts, metadata["advantages"], strict=True), 1):
        if not rollout.turns:
            continue
        action_total = sum(len(turn.completion_token_ids) for turn in rollout.turns)
        for j in sorted({0, len(rollout.turns) - 1}):
            turn = rollout.turns[j]
            yield (
                {
                    "split": "training",
                    "attempt": i,
                    "turn": j + 1,
                    "advantage": advantage,
                    "coefficient": advantage / (len(rollouts) * action_total),
                },
                turn.prompt_token_ids,
                turn.completion_token_ids,
                turn.temperature,
                min(48, len(turn.completion_token_ids)),
            )
    for heldout in read(RESULTS / "inventory.json")["diagnostics"]:
        path = Path(heldout["trace"])
        assert sha(path) == heldout["sha256"]
        trace = read(path)["turns"][heldout["turn"]]
        yield (
            {"split": "heldout", "source": heldout["source"], "positive": heldout["positive"]},
            tuple(trace["prompt_token_ids"]),
            tuple(trace["completion_token_ids"]),
            trace["sampling_params"]["temperature"],
            heldout["probe_tokens"],
        )


def diagnostics(fixture):
    meta, rollouts = archive(fixture)
    system_before = system()
    policy, _ = policy_for(meta)
    mx.set_cache_limit(4 * 2**30)
    phases = {}
    reference = []
    diagnostic_contexts = list(contexts(rollouts, meta))
    sampler_check = None
    for arm in ("initial", "A", "B", "C"):
        if arm != "initial":
            data = mx.load(str(WORK / fixture / f"{arm}.safetensors"))
            weights = [(k[8:], v) for k, v in data.items() if k.startswith("weights.")]
            policy.model.update(tree_unflatten(weights))
            mx.eval(policy.model.parameters())
            del data, weights
        started = perf_counter()
        mx.reset_peak_memory()
        rows = []
        for i, (info, prompt, actions, temp, count) in enumerate(diagnostic_contexts):
            print(f"{fixture}/diagnostics {arm} {i + 1}/{len(diagnostic_contexts)}", flush=True)
            selected, full = sampler(
                policy.model, prompt, actions, temp, policy.prefill_step_size, count
            )
            if arm == "initial" and i == 0:
                turn = Turn(prompt, actions[:count], (0.0,) * count, temp)
                recorded = np.array(policy.replay_sampling_logprobs(turn).astype(mx.float32))
                sampler_check = float(np.max(np.abs(selected - recorded)))
                assert sampler_check == 0, sampler_check
            if arm == "initial":
                reference.append(full)
            probes = []
            for position, logp in full.items():
                logq = reference[i][position]
                p = np.exp(logp)
                q = np.exp(logq)
                probes.append(
                    {
                        "position": position,
                        "entropy": float(-np.sum(p * logp)),
                        "initial_to_post_kl": float(np.sum(q * (logq - logp))),
                    }
                )
            rows.append(
                {
                    **info,
                    "prompt_tokens": len(prompt),
                    "total_completion": len(actions),
                    "temperature": temp,
                    "selected_logps": selected.tolist(),
                    "probes": probes,
                }
            )
        mx.synchronize()
        phases[arm] = {
            "seconds": perf_counter() - started,
            "peak_mlx_bytes": mx.get_peak_memory(),
            "contexts": rows,
        }
        atomic(RESULTS / fixture / "policy-progress.json", phases)
    atomic(
        RESULTS / fixture / "policy.json",
        {
            **provenance(),
            "fixture": fixture,
            "system_before": system_before,
            "system_after": system(),
            "common_sampler_check_max_abs": sampler_check,
            "phases": phases,
        },
    )
    (RESULTS / fixture / "policy-progress.json").unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", choices=("low", "typical", "high"))
    args = parser.parse_args()
    assert mx.__version__ == "0.32.5"
    with (WORK.parent / ".lfm3-workload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        diagnostics(args.fixture)
