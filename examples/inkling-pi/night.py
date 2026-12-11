"""Run or resume a bounded Inkling Pi training session on one Mac."""

import argparse
import fcntl
import json
import os
import re
import select
import shlex
import signal
import subprocess
import sys
from contextlib import closing
from datetime import datetime, timedelta, timezone
from math import floor
from pathlib import Path
from time import monotonic, time
from urllib.request import urlopen

from apple_harness_adapter.backends.inkling_runtime import (
    MODEL,
    REVISION,
    validate_checkpoint_config,
    verify_commit,
)


GIB = 2**30
MEASURED_PEAK_GIB = 57.94
MAX_SESSION_SECONDS = 8 * 60 * 60
MAX_SESSIONS = 10
REPOSITORY = Path(__file__).resolve().parents[2]


def shell(*args):
    return subprocess.check_output(args, text=True).strip()


def memory_status(peak_gib, omlx_health):
    pressure = shell("memory_pressure", "-Q")
    free_percent = int(re.search(r"free percentage: (\d+)%", pressure)[1])
    level = int(shell("sysctl", "-n", "kern.memorystatus_vm_pressure_level"))
    capacity = int(shell("sysctl", "-n", "hw.memsize"))
    rows = [
        line.split(None, 2) for line in shell("ps", "-ww", "-axo", "pid=,ucomm=,args=").splitlines()
    ]
    processes = [row for row in rows if len(row) == 3]
    markers = (
        "mlx_lm.server",
        "mlx_lm.lora",
        "apple_harness_adapter.cli",
        "inkling-pi/replay.py",
        "inkling-pi/check.py",
        "journal_group.py",
        "prefix_pullback.py",
        "shared_group.py",
        "prompt_checkpoint.py",
        "journal_cache_cadence.py",
        "capture_decode.py",
        "capture_live.py",
        "capture_cache_audit.py",
        "mlxpulse serve",
        "apple-harness harbor",
    )
    workers = [
        f"{pid} {name}"
        for pid, name, invocation in processes
        if ("python" in name.lower() or name.endswith("apple-harness"))
        and (any(marker in invocation for marker in markers) or name.endswith("apple-harness"))
    ]
    serving = {"loaded_count": 0, "current_model_memory": 0}
    if any(
        Path(invocation.split(None, 1)[0]).name == "omlx-server" for _, _, invocation in processes
    ):
        with urlopen(omlx_health, timeout=5) as response:
            serving = json.load(response)["engine_pool"]
    llama_models = {}
    for _, _, invocation in processes:
        if "llama-server" not in invocation:
            continue
        args = shlex.split(invocation)
        if Path(args[0]).name != "llama-server" or "--models-preset" not in args:
            continue
        port = int(args[args.index("--port") + 1]) if "--port" in args else 8080
        with urlopen(f"http://127.0.0.1:{port}/models", timeout=5) as response:
            llama_models.update(
                {row["id"]: row["status"]["value"] for row in json.load(response)["data"]}
            )
    status = {
        "llama_models": llama_models,
        "free_percent": free_percent,
        "pressure_level": level,
        "worker_processes": workers,
        "loaded_inference_models": serving["loaded_count"],
        "inference_model_gib": serving["current_model_memory"] / GIB,
    }
    if workers:
        raise RuntimeError("An MLX model workload is already active\n" + "\n".join(workers))
    if any(value not in ("unloaded", "sleeping") for value in llama_models.values()):
        raise RuntimeError(f"Local llama.cpp model is active: {llama_models}")
    available = capacity * free_percent / 100 / GIB
    # Leave space in the pressure reading for macOS and the Harbor containers.
    peak_gib = max(MEASURED_PEAK_GIB, peak_gib)
    if level != 1 or available < peak_gib + 16:
        raise RuntimeError(
            f"{available:.1f} GiB available against a {peak_gib:.1f} GiB measured peak"
        )
    return status


def inspect_groups(output):
    path = output / "config.json"
    config = json.loads(path.read_text()) if path.exists() else None
    if config is not None:
        validate_checkpoint_config(config)
    committed, pending = 0, False
    for index, group in enumerate(sorted(output.glob("group-[0-9]*")), 1):
        if group.name != f"group-{index:04d}" or not group.is_dir() or pending:
            raise ValueError(f"Unexpected training group at {group}")
        receipt = group / "metrics.json"
        if not receipt.is_file():
            pending = True
            continue
        result = json.loads(receipt.read_text())
        if len(result["effective_rewards"]) != 2 or not (group / "training.safetensors").is_file():
            raise ValueError(f"Missing two-rollout training checkpoint at {group}")
        if config is None:
            raise ValueError(f"Missing committed Inkling configuration at {output}")
        verify_commit(config, group, result)
        committed += 1
    return committed, pending


def wait_until(process, deadline):
    if process.poll() is not None:
        return True
    watch = select.kevent(
        process.pid,
        filter=select.KQ_FILTER_PROC,
        flags=select.KQ_EV_ADD | select.KQ_EV_ENABLE | select.KQ_EV_ONESHOT,
        fflags=select.KQ_NOTE_EXIT,
    )
    with closing(select.kqueue()) as queue:
        try:
            queue.control([watch], 0)
        except ProcessLookupError:
            process.wait()
            return True
        if not queue.control(None, 1, max(0.0, deadline - monotonic())):
            return process.poll() is not None
    process.wait()
    return True


def overnight_window(start_hour, now):
    local = datetime.fromtimestamp(now)
    start = local.replace(hour=start_hour, minute=0, second=0, microsecond=0)
    if start > local:
        start -= timedelta(days=1)
    beginning = start.timestamp()
    return beginning, beginning + MAX_SESSION_SECONDS


def request_stop(_signal, _frame):
    raise KeyboardInterrupt


def run_window(command, log, seconds):
    started = monotonic()
    deadline = started + seconds
    reason = "exited"
    worker = subprocess.Popen(
        command, cwd=REPOSITORY, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
    )
    awake = None
    previous_handler = signal.signal(signal.SIGTERM, request_stop)
    try:
        awake = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(worker.pid)])
        graceful_at = deadline - min(30.0, seconds / 4)
        if not wait_until(worker, graceful_at):
            reason = "session_deadline"
            worker.send_signal(signal.SIGINT)
            wait_until(worker, deadline)
    except KeyboardInterrupt:
        reason = "interrupted"
        worker.send_signal(signal.SIGINT)
        wait_until(worker, min(deadline, monotonic() + 30))
    finally:
        if worker.poll() is None:
            try:
                os.killpg(worker.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        code = worker.wait()
        if awake is not None:
            awake.terminate()
            awake.wait()
        signal.signal(signal.SIGTERM, previous_handler)
    return code, reason, monotonic() - started


def command_for(args, resume):
    command = [
        sys.executable,
        "-m",
        "apple_harness_adapter.cli",
        "--backend",
        "inkling-pi",
        "--model",
        MODEL,
        "--revision",
        REVISION,
        "harbor",
        "--attempts",
        "2",
        "--steps",
        str(args.groups),
        "--output",
        str(args.output),
        "--max-context",
        "16384",
    ]
    for task in args.task:
        command.extend(("--task", str(task)))
    if resume:
        command.append("--resume")
    return command


def write_json(path, payload):
    temp = path.with_suffix(".pending")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=lambda p: Path(p).resolve(), required=True)
    parser.add_argument("--task", type=lambda p: Path(p).resolve(), action="append", required=True)
    parser.add_argument("--groups", type=int, default=100)
    parser.add_argument("--seconds", type=int, default=MAX_SESSION_SECONDS)
    parser.add_argument(
        "--night-start-hour",
        type=int,
        choices=range(24),
        help="run within an eight-hour window starting at this local hour",
    )
    parser.add_argument("--measured-peak-gib", type=float, default=MEASURED_PEAK_GIB)
    parser.add_argument("--omlx-health", default="http://127.0.0.1:8767/health")
    args = parser.parse_args()
    if not 1 <= args.groups <= 100 or not 1 <= args.seconds <= MAX_SESSION_SECONDS:
        parser.error("Expected up to 100 groups and a session of up to eight hours")
    if not 0 < args.measured_peak_gib < float("inf"):
        parser.error("Expected a finite measured memory peak")
    sessions = args.output.with_name(args.output.name + "-sessions")
    sessions.mkdir(parents=True, exist_ok=True)
    with (sessions / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        resume = (args.output / "config.json").is_file()
        before, pending = inspect_groups(args.output)
        if before == args.groups:
            print(json.dumps({"committed_groups": before, "status": "complete"}))
            return
        if before > args.groups:
            raise ValueError("The target is below the number of committed groups")
        receipts = [
            json.loads(path.read_text()) for path in sorted(sessions.glob("session-*.json"))
        ]
        if len(receipts) >= MAX_SESSIONS:
            raise RuntimeError("The recorded ten-session budget is exhausted")
        if any("elapsed_seconds" not in receipt for receipt in receipts):
            raise RuntimeError("A prior session receipt is missing its exit time")
        if args.night_start_hour is not None:
            begins, ends = overnight_window(args.night_start_hour, time())
            if time() >= ends:
                print(json.dumps({"status": "outside_overnight_window"}))
                return
            if any(
                begins <= datetime.fromisoformat(receipt["started_at"]).timestamp() < ends
                for receipt in receipts
            ):
                print(json.dumps({"status": "session_already_recorded_for_this_night"}))
                return
        if args.output.exists() and not resume:
            raise ValueError(f"No committed training configuration in {args.output}")
        preflight = memory_status(args.measured_peak_gib, args.omlx_health)
        seconds = args.seconds
        if args.night_start_hour is not None:
            seconds = min(seconds, floor(ends - time()))
            if seconds <= 0:
                print(json.dumps({"status": "outside_overnight_window"}))
                return
        path = sessions / f"session-{len(receipts) + 1:02d}.json"
        report = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "limit_seconds": seconds,
            "groups_before": before,
            "resumed_partial_group": pending,
            "preflight": preflight,
            "command": command_for(args, resume),
        }
        if args.night_start_hour is not None:
            report["overnight_window_started_at"] = datetime.fromtimestamp(
                begins, timezone.utc
            ).isoformat()
            report["overnight_window_ends_at"] = datetime.fromtimestamp(
                ends, timezone.utc
            ).isoformat()
        write_json(path, report)
        start = monotonic()
        try:
            with path.with_suffix(".log").open("wb") as log:
                code, reason, elapsed = run_window(report["command"], log, seconds)
        except OSError as error:
            report |= {
                "elapsed_seconds": monotonic() - start,
                "stop_reason": "process_error",
                "error": str(error),
            }
            write_json(path, report)
            raise
        report |= {
            "ended_at": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": elapsed,
            "returncode": code,
            "stop_reason": reason,
        }
        write_json(path, report)
        after, pending = inspect_groups(args.output)
        try:
            postflight = memory_status(args.measured_peak_gib, args.omlx_health)
        except (RuntimeError, OSError, ValueError) as error:
            postflight = {"observed_issue": str(error)}
        report |= {
            "groups_after": after,
            "partial_group_pending": pending,
            "postflight": postflight,
        }
        write_json(path, report)
        print(json.dumps(report, indent=2))
        if reason == "exited":
            if code:
                raise SystemExit(code)
            if after != args.groups:
                raise RuntimeError(
                    f"Trainer exited before the requested {args.groups} groups committed"
                )


if __name__ == "__main__":
    main()
