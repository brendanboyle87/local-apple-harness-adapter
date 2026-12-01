"""Prepare an unchanged upstream Tasksmith task with this project's offline Pi image."""

import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import tomllib
from pathlib import Path

from huggingface_hub import hf_hub_download

DATASET = "harness-hub/UltraTerminals"
DATASET_REVISION = "24e4ce50aeb68d33563f219613028c06c38591d2"
RECIPE = "trl-lib/trl-recipes"
RECIPE_REVISION = "51eba78146938c1a4154845f05de147468454e28"
TASK_LIST = "recipes/harness-adapters/Inkling-2-Mini/pi_adapted_tasks.txt"
PI_FILES = Path(__file__).resolve().parents[1] / "harbor/write-answer/environment"


def task_dockerfile(path: Path) -> str:
    contents = path.read_text(encoding="utf-8").rstrip()
    if "fast-diff-match-patch==" in contents:
        # The pinned package has no aarch64 wheel and its source build needs C++.
        marker = "RUN python -m pip install"
        contents = contents.replace(
            marker,
            "RUN apt-get update && apt-get install -y --no-install-recommends g++ "
            "&& rm -rf /var/lib/apt/lists/*\n" + marker,
            1,
        )
    return contents


def prepare(task_id: str, output: Path) -> None:
    task_list = Path(
        hf_hub_download(RECIPE, TASK_LIST, repo_type="space", revision=RECIPE_REVISION)
    )
    if not task_id.startswith("tasksmith-") or task_id not in task_list.read_text().splitlines():
        raise ValueError(f"{task_id!r} is outside the released Inkling Pi Tasksmith tasks")
    inventory = Path(
        hf_hub_download(
            DATASET, "data/coding.jsonl", repo_type="dataset", revision=DATASET_REVISION
        )
    )
    with inventory.open(encoding="utf-8") as rows:
        task = next(row for row in map(json.loads, rows) if row["task_id"] == task_id)
    archive = Path(
        hf_hub_download(
            DATASET, task["bundle_archive"], repo_type="dataset", revision=DATASET_REVISION
        )
    )
    with archive.open("rb") as bundle:
        digest = hashlib.file_digest(bundle, "sha256").hexdigest()
    if digest != task["bundle_sha256"]:
        raise ValueError("UltraTerminals task bundle checksum mismatch")

    output.mkdir(parents=True, exist_ok=True)
    destination = output / task_id
    if destination.exists():
        raise FileExistsError(destination)
    with tempfile.TemporaryDirectory(dir=output) as scratch:
        with tarfile.open(archive) as bundle:
            bundle.extractall(scratch, filter="data")
        task_path = Path(scratch) / task_id
        with (task_path / "task.toml").open("rb") as config_file:
            config = tomllib.load(config_file)
        if config["agent"]["user"] != "learner" or any(
            config[phase].get("network_mode") != "no-network"
            for phase in ("agent", "environment", "verifier")
        ):
            raise ValueError("Expected Tasksmith's offline learner and verifier configuration")
        environment = task_path / "environment"
        pi_files = environment / ".local-pi"
        pi_files.mkdir()
        for filename in ("package.json", "package-lock.json"):
            shutil.copyfile(PI_FILES / filename, pi_files / filename)
        dockerfile = environment / "Dockerfile"
        original = task_dockerfile(dockerfile)
        verifier_dockerfile = task_path / "tests/Dockerfile"
        if verifier_dockerfile.is_file():
            verifier_dockerfile.write_text(
                task_dockerfile(verifier_dockerfile) + "\n", encoding="utf-8"
            )
        node = (PI_FILES / "Dockerfile").read_text(encoding="utf-8").splitlines()[0]
        dockerfile.write_text(
            f"{node} AS local-pi\n"
            "WORKDIR /opt/harbor-pi\n"
            "COPY .local-pi/package*.json ./\n"
            "RUN npm ci --omit=dev --ignore-scripts\n\n"
            f"{original}\n\n"
            "COPY --from=local-pi /usr/local/bin/node /usr/local/bin/node\n"
            "COPY --from=local-pi /opt/harbor-pi /opt/harbor-pi\n"
            "RUN ln -s /opt/harbor-pi/node_modules/.bin/pi /usr/local/bin/pi "
            "&& install -D -o learner -g learner -m 644 /dev/null /home/learner/.nvm/nvm.sh\n",
            encoding="utf-8",
        )
        task_path.rename(destination)
    print(
        json.dumps(
            {
                "task": str(destination),
                "dataset": DATASET,
                "dataset_revision": DATASET_REVISION,
                "bundle_sha256": digest,
                "recipe_revision": RECIPE_REVISION,
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task_id")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prepare(args.task_id, args.output.resolve())


if __name__ == "__main__":
    main()
