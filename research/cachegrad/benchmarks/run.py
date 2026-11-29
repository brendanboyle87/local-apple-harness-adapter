"""Local single-model comparisons. Run from the repository root."""

import argparse
import ctypes
import fcntl
import hashlib
import importlib.metadata as metadata
import json
import os
import platform
import resource
import subprocess
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_map
from mlx_lm.generate import generate_step
from mlx_lm.tuner.utils import linear_to_lora_layers

from research.cachegrad.models import Problem, assert_agreement, compare_outputs, comparison
from research.cachegrad.models import TINY_TOLERANCES, spans, tiny_problem, to_host


MODEL_REVISION = "52041852d5b5c59bfe120c075d2744ab97959d91"
MODEL_PATH = Path.home() / ".cache/huggingface/hub/models--LiquidAI--LFM3-1.7B-MLX-bf16"
MODEL_PATH = MODEL_PATH / "snapshots" / MODEL_REVISION
ARCHIVED_TRACE = Path("runs/lfm3-breadth/training/group-0041/attempt-01.json")


def shell(*command):
    return subprocess.check_output(command, text=True).strip()


def system():
    # /health is read-only. An existing server may keep weights without any clients.
    try:
        with urlopen("http://127.0.0.1:8767/health", timeout=2) as response:
            health = json.load(response)
            serving = {key: health[key] for key in ("default_model", "engine_pool")}
    except (URLError, TimeoutError):
        serving = None
    return {
        "memory_pressure": shell("memory_pressure", "-Q"),
        "swap": shell("sysctl", "vm.swapusage"),
        "omlx": serving,
    }


def footprint():
    # Darwin rusage_info_v0 starts with a 16-byte UUID, then ten uint64 fields.
    data = (ctypes.c_uint64 * 12)()
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    if libproc.proc_pid_rusage(os.getpid(), 0, ctypes.byref(data)) != 0:
        raise OSError("proc_pid_rusage failed")
    return {
        "process_footprint_end_bytes": data[9],
        "process_rss_end_bytes": data[8],
        "process_rss_high_water_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


def provenance():
    names = ("mlx", "mlx-metal", "mlx-lm", "numpy", "transformers", "huggingface-hub")
    return {
        "software": {name: metadata.version(name) for name in names},
        "mlx_lm_source": json.loads(metadata.distribution("mlx-lm").read_text("direct_url.json")),
        "harness_commit": shell("git", "rev-parse", "HEAD"),
        "python": platform.python_version(),
        "macos": shell("sw_vers"),
        "hardware": shell("sysctl", "-n", "hw.model", "hw.memsize", "machdep.cpu.brand_string"),
        "sdpa_vjp_fallback": os.environ.get("MLX_SDPA_VJP_FALLBACK", "0"),
    }


def lfm3_model(precision):
    from apple_harness_adapter.backends.lfm3 import LFM3Policy

    mx.random.seed(733)
    model, tokenizer = LFM3Policy.load_checkpoint(MODEL_PATH)
    if precision == "fp32":
        model.set_dtype(mx.float32)
    elif precision == "int4":
        nn.quantize(model, group_size=64, bits=4)
    model.freeze()
    keys = (
        "model.layers.0.conv.in_proj",
        "model.layers.2.self_attn.k_proj",
        "model.layers.2.self_attn.v_proj",
    )
    linear_to_lora_layers(model, 0, {"rank": 2, "scale": 1.0, "dropout": 0.0, "keys": keys})
    # Nonzero matrices allow checking both factors. FP32 adapter weights preserve
    # within-block reduction accuracy and retain an explicit FP32 master gradient.
    adapter = tree_map(
        lambda a: a.astype(mx.float32) if a.ndim else a, model.trainable_parameters()
    )
    model.update(adapter)
    for name, module in model.named_modules():
        if name in keys:
            module.lora_b = mx.random.normal(module.lora_b.shape) * 0.005
    model.eval()
    mx.eval(model.parameters())
    mx.clear_cache()
    return model, tokenizer


def lfm3_problem(model, tokenizer, config, fixed_completion):
    prompt_size, completion_size, prefill, decode = config
    if ARCHIVED_TRACE.is_file():
        # Use a tail of the shortest archived prompt, and sample anew at current weights.
        row = json.loads(ARCHIVED_TRACE.read_text())["turns"][0]
        assert len(row["prompt_token_ids"]) >= prompt_size
        prompt = row["prompt_token_ids"][-prompt_size:]
        source = f"{ARCHIVED_TRACE}:turns[0].prompt_token_ids[-{prompt_size}:]"
    else:
        text = "Compare the two reports and state the main differences. "
        prompt = tokenizer.encode(text * prompt_size, add_special_tokens=False)[-prompt_size:]
        source = "Repeated deterministic text fixture"
    temperature = 0.8
    key = mx.random.key(553)

    forced = iter(fixed_completion or [])

    def sampler(logp):
        nonlocal key
        token = next(forced, None)
        if token is not None:
            return mx.array([token], dtype=mx.uint32)
        key, next_key = mx.random.split(key)
        return mx.random.categorical(logp / temperature, key=next_key)

    sampled, recorded = [], []
    for token, logp in generate_step(
        mx.array(prompt),
        model,
        max_tokens=completion_size,
        prefill_step_size=prefill,
        sampler=sampler,
        stream=mx.default_stream(mx.default_device()),
    ):
        scaled = logp / temperature
        sampled.append(token)
        recorded.append((scaled[token] - mx.logsumexp(scaled)).item())
    assert len(sampled) == completion_size
    if fixed_completion is not None:
        assert sampled == fixed_completion
    start = prompt_size - 1
    weights = [0.0] * start + [
        (-1) ** i * (1 + i % 3) / completion_size for i in range(completion_size)
    ]
    problem = Problem(
        model,
        mx.array([(prompt + sampled)[:-1]]),
        mx.array([0] * start + sampled),
        mx.array(weights),
        start,
        spans(*config),
        temperature,
    )
    return problem, np.array(recorded), source


def measure(p, specs, repeat, sampled=None):
    weights = np.array(p.weights)
    results = {}
    for method, normalization in specs:
        name = f"{method}/{normalization}"
        try:
            scores, grads, stats = p.run(method, normalization)
        except RuntimeError as exc:
            raise RuntimeError(f"{name}: {exc}") from exc
        stats.update(footprint())
        out = to_host(scores, grads, stats)
        del scores, grads
        results[name] = out
    plain = {
        name: {
            "scores": scores[p.start :].tolist(),
            "loss": float(np.dot(scores, weights)),
            "stats": stats,
            **(
                {
                    "sampling_drift": comparison(scores[p.start :], sampled),
                    "sampling_rms": float(np.sqrt(np.mean((scores[p.start :] - sampled) ** 2))),
                }
                if sampled is not None
                else {}
            ),
        }
        for name, (scores, _, stats) in results.items()
    }
    reference = "unsegmented/sampler" if sampled is not None else "unsegmented/fp32"
    if reference not in results:
        reference = "dense/sampler"
    compares = {
        name: compare_outputs(value, results[reference], weights)
        for name, value in results.items()
        if name != reference
    }
    if sampled is None:
        checks = TINY_TOLERANCES
    elif p.model.model.embed_tokens.weight.dtype == mx.float32:
        checks = dict(score_atol=2e-5, grad_rtol=2e-3, grad_atol=2e-6)
    else:
        # BF16 activation cotangents are rounded at each boundary; FP32 LoRA totals.
        checks = dict(score_atol=0.0, grad_rtol=2e-2, grad_atol=2e-6)
    validations = {}
    pairs = [
        ("segmented/" + reference.split("/")[-1], reference),
        ("checkpointed/fp32", "dense/fp32"),
    ]
    pairs.extend(
        (method + "/" + reference.split("/")[-1], reference)
        for method in ("flat_snapshots", "slabbed", "slab_views")
    )
    if sampled is not None:
        pairs.extend(
            [("segmented/fp32", "unsegmented/fp32"), ("checkpointed/sampler", "dense/sampler")]
        )
    pairs = [(lhs, rhs) for lhs, rhs in pairs if lhs in results and rhs in results]
    for lhs, rhs in pairs:
        compare_key = f"{lhs} vs {rhs}"
        compares[compare_key] = compare_outputs(results[lhs], results[rhs], weights)
        try:
            assert_agreement(results[lhs], results[rhs], weights, **checks)
            validations[compare_key] = "pass"
        except AssertionError as exc:
            validations[compare_key] = f"fail: {exc}"
    if sampled is not None:
        for method in ("slabbed", "slab_views"):
            name = f"{method}/sampler"
            if name in results:
                exact = np.array_equal(results[name][0][p.start :], sampled)
                validations[f"{method} vs recorded sampler"] = (
                    "pass" if exact else "fail: sampler drift"
                )
    if "slabbed/sampler" in results:
        for method in ("detached_kv/sampler", "detached_conv/sampler"):
            if method not in results:
                continue
            control = compares[method]
            guards = (
                control["scores_max_absolute"] == 0 and control["gradient"]["relative_l2"] > 0.02
            )
            validations[method + " negative control"] = (
                "pass" if guards else "fail: detached cache control did not isolate gradients"
            )
    prefix = {}
    if sampled is None:
        array = "model.embed_tokens.weight"
        expected = results[reference][1][array][3]
        prefix = {
            name: comparison(grad[array][3], expected) for name, (_, grad, _) in results.items()
        }
    return {
        "repeat": repeat,
        "method_order": list(results),
        "methods": plain,
        "comparisons": compares,
        "tolerances": checks,
        "validations": validations,
        "prefix_only_embedding_row": prefix,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("tiny", "lfm3"))
    parser.add_argument("--precision", choices=("bf16", "fp32", "int4"), default="bf16")
    parser.add_argument(
        "--fused-heads", action="store_true", help="Use fused-eligible tiny head shapes"
    )
    parser.add_argument("--profile", action="store_true", help="LFM3 conservative context sweep")
    parser.add_argument(
        "--slab-experiment", action="store_true", help="Compare the two flat replay stores"
    )
    parser.add_argument(
        "--backward-profile",
        action="store_true",
        help="Measure prefix restoration and VJP at the 1024/32 LFM3 point",
    )
    parser.add_argument(
        "--dense-only", action="store_true", help="Measure native dense LFM3 comparators"
    )
    parser.add_argument(
        "--fixture", type=Path, help="Use another run’s completion IDs for controlled replay"
    )
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if (args.slab_experiment or args.backward_profile) and args.model != "lfm3":
        parser.error("The slab and backward profiling experiments require lfm3")
    result = {**provenance(), "model": args.model, "system_before": system(), "cases": []}
    if args.backward_profile:
        result["experiment"] = "prefix_view_and_backward_attribution"
    elif args.slab_experiment:
        result["experiment"] = "full_attention_kv_slabs"
    if args.model == "tiny":
        cases = [
            (6, 5, 2, 1),
            (17, 7, 6, 3),
            (41, 11, 7, 4),
            (256, 64, 64, 16),
            (1024, 128, 128, 32),
            (2048, 256, 256, 64),
        ]
        if args.fused_heads:
            cases = cases[3:]
        specs = [(m, "fp32") for m in ("dense", "checkpointed", "unsegmented", "segmented")]
        result["config"] = {
            "seed": 733,
            "hidden": 128 if args.fused_heads else 64,
            "head_dim": 64 if args.fused_heads else 16,
            "layers": 3,
            "intermediate": 384 if args.fused_heads else 192,
            "q_heads": 2 if args.fused_heads else 4,
            "kv_heads": 1 if args.fused_heads else 2,
            "vocab": 128,
            "precision": "fp32",
        }
    else:
        model, tokenizer = lfm3_model(args.precision)
        cases = (
            [(17, 5, 8, 1), (65, 8, 32, 1)]
            if not args.profile
            else [
                (192, 16, 64, 1),
                (384, 24, 96, 1),
                (1024, 32, 256, 1),
                (1024, 32, 256, 8),
            ]
        )
        specs = [
            (method, norm)
            for norm in ("fp32", "sampler")
            for method in ("dense", "checkpointed", "unsegmented", "segmented")
        ]
        if args.backward_profile:
            cases = [(1024, 32, 256, 1)]
            specs = [
                (method, "sampler")
                for method in ("dense", "checkpointed", "unsegmented", "slabbed", "slab_views")
            ]
        elif args.slab_experiment:
            cases = [case for case in cases if case[3] == 1]
            specs = [
                (method, "sampler")
                for method in (
                    "dense",
                    "checkpointed",
                    "unsegmented",
                    "segmented",
                    "flat_snapshots",
                    "slabbed",
                )
            ]
        result["config"] = {
            "revision": MODEL_REVISION,
            "weights_sha256": (MODEL_PATH / "model.safetensors").resolve().name,
            "config_sha256": hashlib.sha256((MODEL_PATH / "config.json").read_bytes()).hexdigest(),
            "lora_targets": sorted(
                {
                    name.rsplit(".lora_", 1)[0]
                    for name, module in model.named_modules()
                    if hasattr(module, "lora_a")
                }
            ),
            "quantization": {
                "bits": 4,
                "group_size": 64,
                "activation_quantization": False,
                "cache_quantization": False,
            }
            if args.precision == "int4"
            else None,
            "seed": 733,
            "sampler_seed": 553,
            "precision": args.precision,
            "lora_rank": 2,
            "lora_scale": 1.0,
            "lora_dropout": 0.0,
            "initial_lora_b_std": 0.005,
        }
    fixed = {}
    if args.fixture is not None:
        fixed = {
            (r["prompt"], r["completion"], r["prefill"], r["decode"]): r
            for r in json.loads(args.fixture.read_text())["cases"]
        }
    result["forced_completion_replay"] = str(args.fixture) if args.fixture else None
    for config in cases:
        print(f"{args.model} {result['config']['precision']} {config}", flush=True)
        if args.model == "lfm3":
            fixture = fixed.get(config)
            if fixed and fixture is None:
                raise ValueError(f"No matching case in fixture for {config}")
            p, sampled, source = lfm3_problem(
                model, tokenizer, config, fixture["completions"] if fixture else None
            )
            run_specs = specs
            if args.dense_only:
                run_specs = [
                    (method, norm) for method, norm in specs if method in ("dense", "checkpointed")
                ]
            elif not (args.profile or args.backward_profile):
                run_specs = specs + [("detached_kv", "sampler"), ("detached_conv", "sampler")]
        else:
            p = tiny_problem(*config, fused_heads=args.fused_heads)
            sampled, source = None, "fixed seed and integer fixture"
            run_specs = specs + ([("detached", "fp32")] if config[0] < 100 else [])
        prompt_hash = hashlib.sha256(np.asarray(p.tokens[0, : config[0]], dtype="<i4")).hexdigest()
        if args.model == "lfm3" and fixture and fixture["prompt_sha256"] != prompt_hash:
            raise ValueError("Prompt differs from the supplied fixture")
        row = {
            "prompt_sha256": prompt_hash,
            "prompt": config[0],
            "completion": config[1],
            "prefill": config[2],
            "decode": config[3],
            "source": source,
            "temperature": p.temperature,
            "trainable_count": sum(a.size for a in p.parameters),
            "blocks": p.blocks,
            "weights": p.weights.tolist(),
            "completions": p.targets.tolist()[p.start :],
            "sampling_scores": sampled.tolist() if sampled is not None else None,
            "runs": [],
        }
        repeats = (
            3
            if args.profile or args.backward_profile or (args.model == "tiny" and config[0] >= 256)
            else 1
        )
        if repeats > 1:
            # Warm up all kernels and the Python execution path before recorded repeats.
            for method, normalization in run_specs:
                p.run(method, normalization)
        for repeat in range(repeats):
            order = run_specs if repeat % 2 == 0 else list(reversed(run_specs))
            row["runs"].append(measure(p, order, repeat, sampled))
        if args.backward_profile and not args.dense_only:
            reference = to_host(*p.run("unsegmented", "sampler"))
            diagnostics = {}
            for method in ("slabbed", "slab_views"):
                actual = to_host(*p.run(method, "sampler", profile_backward=True))
                stats = actual[2]
                try:
                    assert_agreement(
                        actual, reference, np.array(p.weights), **row["runs"][0]["tolerances"]
                    )
                    assert all(
                        phase["replay_score_max_absolute"] == 0
                        and phase["unused_kv_adjoint_max_absolute"] == 0
                        for phase in stats["backward_phases"]
                    ), "Block replay scores or unused KV adjoints differed"
                    status = "pass"
                except AssertionError as exc:
                    status = f"fail: {exc}"
                diagnostics[method] = {
                    "stats": stats,
                    "compared_to_unsegmented": compare_outputs(
                        actual, reference, np.array(p.weights)
                    ),
                    "validation": status,
                }
            row["backward_diagnostics"] = diagnostics
        result["cases"].append(row)
        del p
        result["system_after"] = system()
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    failures = [
        message
        for case in result["cases"]
        for run in case["runs"]
        for message in run["validations"].values()
        if message != "pass"
    ]
    failures.extend(
        diagnostic["validation"]
        for case in result["cases"]
        for diagnostic in case.get("backward_diagnostics", {}).values()
        if diagnostic["validation"] != "pass"
    )
    if failures:
        print(f"{len(failures)} parity checks failed; inspect {args.output}", flush=True)
        raise SystemExit(1)


if __name__ == "__main__":
    with Path("runs/.lfm3-workload.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        main()
