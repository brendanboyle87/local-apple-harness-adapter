"""Numerical and on-disk compatibility contract for Inkling Pi training."""

import hashlib
import json
import platform
from inspect import signature
from uuid import UUID
from importlib.metadata import PackageNotFoundError, distribution, version

from . import DEFAULT_MODELS, DEFAULT_REVISIONS

MODEL = DEFAULT_MODELS["inkling-pi"]
REVISION = DEFAULT_REVISIONS[MODEL]
MLX_LM_REVISION = "de9a97b3080b56a8f8de5846c0562c7a84ffba85"
CONFIG_SHA256 = "df541505558c5dcc6b1268129b015a016850a42cda7bfb8739ec58420df9238f"
CACHE_LIMIT = 4 * 2**30
CHECKPOINT_CAPACITY = 8 * 2**30
PREFILL = 2048
JOURNAL_VERSION = 3
VERSIONS = {
    "mlx": "0.32.4",
    "mlx-metal": "0.32.4",
    "mlx-lm": "0.32.3.dev30+gde9a97b30",
    "transformers": "5.24.1",
    "tokenizers": "0.23.3",
    "numpy": "2.5.5",
    "safetensors": "0.8.0",
}
SCORER = {
    "implementation": "inkling-pi.decode-capture",
    "version": 1,
    "journal_version": JOURNAL_VERSION,
    "model": MODEL,
    "revision": REVISION,
    "model_config_sha256": CONFIG_SHA256,
    "runtime": VERSIONS,
    "mlx_lm_revision": MLX_LM_REVISION,
    "prefill_tokens": PREFILL,
    "decode_tokens": 1,
    "metal_cache_limit": CACHE_LIMIT,
    "prompt_checkpoint_capacity": CHECKPOINT_CAPACITY,
    "optimizer": "AdamW(bias_correction=True,weight_decay=0,betas=(0.9,0.999),eps=1e-8)",
    "max_gradient_norm": 1.0,
    "max_token_score_drift": 0.0,
    "device": "metal",
    "expert_reduction": "fixed-fanout-fp32",
    "inkling_kernels": False,
    "lora_scale": 2.0,
}


def validate_runtime(model, revision):
    if (model, revision) != (MODEL, REVISION):
        raise ValueError(f"Inkling Pi training requires {MODEL} at {REVISION}")
    try:
        for package, required in VERSIONS.items():
            installed = version(package)
            if installed != required:
                raise ValueError(f"Inkling requires {package}=={required}, found {installed}")
        origin = distribution("mlx-lm").read_text("direct_url.json")
        if json.loads(origin or "{}").get("vcs_info", {}).get("commit_id") != MLX_LM_REVISION:
            raise ValueError(f"Install the pinned mlx-lm Git revision {MLX_LM_REVISION}")
    except PackageNotFoundError as exc:
        raise ValueError(f"Missing Inkling runtime package: {exc}") from exc

    import mlx.core as mx
    from mlx_lm.generate import generate_step
    from mlx_lm.models.inkling2 import Model, layers

    if not mx.metal.is_available() or mx.default_device() != mx.Device(mx.gpu):
        raise ValueError("Inkling Pi training requires the Metal device")
    if not all(
        callable(getattr(mx, name, None))
        for name in ("custom_function", "gather_qmm", "vjp", "checkpoint", "set_cache_limit")
    ):
        raise ValueError("Missing MLX operations required by Inkling decode capture")
    if not callable(getattr(layers, "_gather_sort", None)):
        raise ValueError("Inkling requires Metal and the pinned sorted-expert dispatch")
    sampler_args = {"prompt_cache", "prefill_step_size", "prompt_progress_callback", "stream"}
    if not sampler_args.issubset(signature(generate_step).parameters) or not callable(
        getattr(Model, "make_cache", None)
    ):
        raise ValueError(
            "Missing Inkling sampler or cache capabilities required for decode capture"
        )
    mx.set_cache_limit(CACHE_LIMIT)


def validate_checkpoint_config(config):
    if config.get("inkling_shared_prompt_backward"):
        raise ValueError(
            "Invalid shared-prompt backward checkpoint. Start a fresh output directory."
        )
    if config.get("scorer") != SCORER:
        raise ValueError(
            "Incompatible or unidentified Inkling scorer. Start a fresh output directory."
        )

    try:
        valid_run = UUID(hex=config.get("run_id", "")).version == 4
    except (TypeError, ValueError, AttributeError):
        valid_run = False
    if (
        not valid_run
        or not config.get("execution_runtime")
        or config.get("backend") != "inkling-pi"
    ):
        raise ValueError("Incomplete Inkling checkpoint identity. Start a fresh output directory.")


def file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def group_identity(config, group):
    fixed = {key: value for key, value in config.items() if key != "steps"}
    payload = json.dumps([fixed, group.name], sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def checkpoint_files(group, updated):
    files = [group / "training.safetensors"]
    if updated:
        files.extend(
            group / "adapter" / name
            for name in ("adapters.safetensors", "adapter_metadata.json", "adapter_config.json")
        )
    return {str(path.relative_to(group)): file_digest(path) for path in files}


def verify_commit(config, group, result):
    if (
        type(result.get("updated")) is not bool
        or result.get("group_identity") != group_identity(config, group)
        or result.get("checkpoint_sha256") != checkpoint_files(group, result["updated"])
    ):
        raise ValueError(f"Incompatible or damaged Inkling group checkpoint at {group}")


def execution_runtime(*, harbor=False):
    import mlx.core as mx

    device = mx.device_info()
    runtime = {
        "gpu": device["device_name"],
        "architecture": device["architecture"],
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
    }
    if harbor:
        from ..harbor import PI_VERSION

        if version("harbor") != "0.25.0":
            raise ValueError("Inkling Pi requires harbor==0.25.0")
        runtime.update(harbor=version("harbor"), pi=PI_VERSION)
    return runtime
