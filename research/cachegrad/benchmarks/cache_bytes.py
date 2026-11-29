"""Measure allocator cost of retaining equally spaced MLX-LM KV snapshots."""

import json
from pathlib import Path

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from research.cachegrad.models import capture


def measure(length, snapshots):
    chunk = 256
    cache = [KVCache() for _ in range(4)]
    assert length % (snapshots * chunk) == 0
    interval = length // snapshots
    mx.synchronize()
    mx.clear_cache()
    baseline = mx.get_active_memory()
    mx.reset_peak_memory()
    saved = []
    for end in range(chunk, length + 1, chunk):
        keys = mx.full((1, 8, chunk, 64), end / chunk, dtype=mx.bfloat16)
        values = -keys
        for part in cache:
            part.update_and_fetch(keys, values)
        mx.eval([part.state for part in cache])
        if end % interval == 0 and end < length:
            saved.append(capture(cache))
    del keys, values
    live = mx.get_active_memory() - baseline
    peak = mx.get_peak_memory() - baseline
    saved_bytes = sum(state.nbytes for state in saved)
    final_bytes = sum(part.nbytes for part in cache)
    for index, state in enumerate(saved, start=1):
        boundary = index * interval
        assert state.tensors[0][0, 0, -1, 0].item() == boundary / chunk
    # Logged before the Python references leave scope. The final cache is held in every arm.
    return {
        "tokens": length,
        "retained_boundaries_plus_final": snapshots,
        "final_kv_payload_bytes": final_bytes,
        "saved_checkpoint_payload_bytes": saved_bytes,
        "active_delta_bytes": live,
        "peak_delta_bytes": peak,
    }


if __name__ == "__main__":
    configurations = [(length, count) for length in (1024, 2048, 4096) for count in (1, 4)]
    output = {
        "mlx": mx.__version__,
        "chunk": 256,
        "layers": 4,
        "kv_heads": 8,
        "head_dim": 64,
        "dtype": "bf16",
        "runs": [measure(*config) for config in configurations],
    }
    Path("research/cachegrad/results/cache-bytes.json").write_text(
        json.dumps(output, indent=2) + "\n"
    )
