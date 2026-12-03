"""Launch the archived replay from the sibling MLX training lab checkout."""

import os
import sys
from pathlib import Path


if __name__ == "__main__":
    checkout = Path(__file__).resolve().parents[2]
    lab = Path(os.environ.get("MLX_TRAINING_LAB", checkout.parent / "mlx-training-lab"))
    lab = lab.expanduser().resolve()
    replay = lab / "research/inkling/10-exact-replay-optimization/replay.py"
    if not replay.is_file():
        raise SystemExit(
            f"Replay driver missing at {replay}. Set MLX_TRAINING_LAB to the lab checkout."
        )
    adapter = Path(os.environ.get("HARNESS_ADAPTER_ROOT", checkout)).expanduser().resolve()
    paths = [str(adapter / "src"), str(adapter / "examples/inkling-pi")]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = os.environ | {"PYTHONPATH": os.pathsep.join(paths)}
    os.execve(sys.executable, [sys.executable, str(replay), *sys.argv[1:]], env)
