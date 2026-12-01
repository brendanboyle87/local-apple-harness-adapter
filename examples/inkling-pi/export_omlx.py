"""Reuse the published Inkling Pi converter to pack a locally trained MLX checkpoint."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download
from safetensors.numpy import load_file, save_file

CONVERTER = "brendanboyle/Inkling-2-Mini-Pi-MLX"
CONVERTER_REVISION = "8466a3315e375f6c30f68f7f6e61307ad767aa85"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")

    converter = snapshot_download(
        CONVERTER, revision=CONVERTER_REVISION, allow_patterns=["convert.py", "convert_omlx.py"]
    )
    sys.path.insert(0, converter)
    from convert_omlx import (
        BASE,
        BASE_REVISION,
        OMLX_LAYOUT_VERSION,
        RANK,
        SCALE,
        convert,
        key,
        projection_layout,
        repack,
        sha256,
        verify,
        write_json,
    )

    config_path = args.adapter / "adapter_config.json"
    metadata_path = args.adapter / "adapter_metadata.json"
    weight_path = args.adapter / "adapters.safetensors"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    config = json.loads(config_path.read_text(encoding="utf-8"))
    lora = config["lora_parameters"]
    if (
        metadata["backend"] != "inkling-pi"
        or config["fine_tune_type"] != "lora"
        or (lora["rank"], lora["scale"], lora["dropout"]) != (RANK, SCALE, 0.0)
    ):
        parser.error("Expected a rank-32 Inkling Pi adapter at scale 2")
    weights = load_file(weight_path)
    targets = metadata["lora_targets"]
    if weights.keys() != {f"{target}.lora_{factor}" for target in targets for factor in "ab"}:
        raise ValueError("Adapter weights differ from the recorded training targets")
    source = {
        key(target, factor): weights[f"{target}.lora_{factor}"].T
        for target in targets
        for factor in "ab"
    }
    base_path = Path(hf_hub_download(BASE, "config.json", revision=BASE_REVISION))
    base_config = json.loads(base_path.read_text(encoding="utf-8"))
    layout = projection_layout(base_config)
    packed = repack(convert(source), layout)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        candidate = Path(temporary) / "adapter"
        candidate.mkdir()
        packed_config = candidate / "adapter_config.json"
        packed_weights = candidate / "adapters.safetensors"
        write_json(
            packed_config,
            {
                "model": BASE,
                "fine_tune_type": "lora",
                "num_layers": base_config["text_config"]["num_hidden_layers"],
                "lora_parameters": {
                    "rank": max(RANK * len(projection.sources) for projection in layout.values()),
                    "scale": SCALE,
                    "dropout": 0.0,
                    "keys": list(layout),
                },
            },
        )
        save_file(packed, packed_weights)
        checks = verify(source, layout, packed_weights)
        write_json(
            candidate / "provenance.json",
            {
                "source": metadata,
                "source_sha256": {
                    path.name: sha256(path) for path in (config_path, metadata_path, weight_path)
                },
                "converter": {"id": CONVERTER, "revision": CONVERTER_REVISION},
                "base": {"id": BASE, "revision": BASE_REVISION, "config_sha256": sha256(base_path)},
                "omlx_layout_version": OMLX_LAYOUT_VERSION,
                "output_sha256": {
                    path.name: sha256(path) for path in (packed_config, packed_weights)
                },
                "conversion_checks": checks,
            },
        )
        candidate.rename(output)
    print(json.dumps({"output": str(output), **checks}, indent=2))


if __name__ == "__main__":
    main()
