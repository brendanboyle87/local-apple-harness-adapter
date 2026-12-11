import importlib.util
import io
import json
import select
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("fcntl")


spec = importlib.util.spec_from_file_location(
    "inkling_night", Path(__file__).resolve().parents[1] / "examples/inkling-pi/night.py"
)
night = importlib.util.module_from_spec(spec)
spec.loader.exec_module(night)


def test_completed_groups_have_both_rollouts_and_training_state(tmp_path):
    group = tmp_path / "group-0001"
    group.mkdir()
    assert night.inspect_groups(tmp_path) == (0, True)
    (group / "metrics.json").write_text('{"effective_rewards": [0, 1]}')
    with pytest.raises(ValueError, match="training checkpoint"):
        night.inspect_groups(tmp_path)
    (group / "training.safetensors").touch()
    with pytest.raises(ValueError, match="Missing committed Inkling configuration"):
        night.inspect_groups(tmp_path)
    from apple_harness_adapter.backends.inkling_runtime import SCORER
    from apple_harness_adapter.backends.inkling_runtime import checkpoint_files, group_identity

    config = {
        "scorer": SCORER,
        "backend": "inkling-pi",
        "execution_runtime": {"gpu": "test"},
        "run_id": "88d009d1689a4cdc9178c457d8f82af5",
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    (group / "metrics.json").write_text(
        json.dumps(
            {
                "updated": False,
                "effective_rewards": [0, 0],
                "group_identity": group_identity(config, group),
                "checkpoint_sha256": checkpoint_files(group, False),
            }
        )
    )
    assert night.inspect_groups(tmp_path) == (1, False)


def test_launch_command_keeps_two_rollouts_and_resumes():
    args = SimpleNamespace(groups=100, output=Path("run"), task=[Path("released-task")])
    command = night.command_for(args, resume=True)
    assert command[command.index("--attempts") + 1] == "2"
    assert command[command.index("--steps") + 1] == "100"
    assert command[:3] == [sys.executable, "-m", "apple_harness_adapter.cli"]
    assert not any("backward" in arg or "capture" in arg for arg in command)
    assert command[-1] == "--resume"


@pytest.mark.parametrize(
    "script",
    [
        "runs/inkling-overnight/journal_group.py",
        "examples/inkling-pi/replay.py --arm independent",
        "examples/inkling-pi/check.py runs/check",
    ],
)
def test_preflight_detects_an_active_python_trainer_with_a_long_path(monkeypatch, script):
    def system(*command):
        match command[0]:
            case "memory_pressure":
                return "System-wide memory free percentage: 80%"
            case "sysctl" if command[-1] == "hw.memsize":
                return str(128 * night.GIB)
            case "sysctl":
                return "1"
            case "ps":
                assert "pid=,ucomm=,args=" in command
                return (
                    "99 python3.12 runs/inkling-pi-mlx/.venv-py312/bin/python "
                    f"{script}\n22 python3.12 omlx-server\n"
                )
            case _:
                raise AssertionError(command)

    def healthy(*args, **kwargs):
        return io.BytesIO(b'{"engine_pool":{"loaded_count":1,"current_model_memory":536870912}}')

    monkeypatch.setattr(night, "shell", system)
    monkeypatch.setattr(night, "urlopen", healthy)
    with pytest.raises(RuntimeError, match=r"99 python3\.12"):
        night.memory_status(50, "http://127.0.0.1:8767/health")


@pytest.mark.parametrize(
    ("now", "existing", "expected"),
    [
        (datetime(2026, 12, 2, 14), False, "outside_overnight_window"),
        (datetime(2026, 12, 2, 1), True, "session_already_recorded_for_this_night"),
    ],
)
def test_overnight_start_checks_the_previous_evening_and_existing_session(
    tmp_path, monkeypatch, capsys, now, existing, expected
):
    output = tmp_path / "training"
    if existing:
        receipts = tmp_path / "training-sessions"
        receipts.mkdir()
        (receipts / "session-01.json").write_text(
            json.dumps(
                {
                    "started_at": datetime(2026, 12, 1, 22).astimezone().isoformat(),
                    "elapsed_seconds": 25.0,
                }
            )
        )
    monkeypatch.setattr(night, "time", now.timestamp)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "night.py",
            "--output",
            str(output),
            "--task",
            "released-task",
            "--measured-peak-gib",
            "50",
            "--night-start-hour",
            "22",
        ],
    )
    monkeypatch.setattr(night, "memory_status", lambda *_: pytest.fail("Started a second session"))
    night.main()
    assert json.loads(capsys.readouterr().out)["status"] == expected


def test_a_late_overnight_start_shares_the_original_deadline():
    now = datetime(2026, 12, 2, 1).timestamp()
    begins, ends = night.overnight_window(22, now)
    assert begins == datetime(2026, 12, 1, 22).timestamp()
    assert ends - begins == 8 * 60 * 60
    assert ends - now == 5 * 60 * 60


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS process notifications and caffeinate")
@pytest.mark.parametrize(
    ("handler", "exit_code"),
    [("lambda *_: exit(42)", 42), ("signal.SIG_IGN", -signal.SIGKILL)],
)
def test_session_deadline_signals_the_owned_worker(tmp_path, handler, exit_code):
    command = [
        sys.executable,
        "-c",
        f"import signal,time; signal.signal(signal.SIGINT,{handler}); time.sleep(20)",
    ]
    with (tmp_path / "child.log").open("wb") as log:
        code, reason, elapsed = night.run_window(command, log, 1)
    assert (code, reason) == (exit_code, "session_deadline")
    assert elapsed < 3


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS process notifications and caffeinate")
def test_termination_lets_the_owned_trainer_exit():
    child = (
        "import signal,time; signal.signal(signal.SIGINT,lambda *_: exit(42)); "
        "print('ready',flush=True); time.sleep(20)"
    )
    supervisor = (
        "import runpy,sys; night = runpy.run_path(sys.argv[1]); "
        "print(night['run_window']([sys.executable,'-c',sys.argv[2]],sys.stdout,20)[:2])"
    )
    with subprocess.Popen(
        [sys.executable, "-c", supervisor, spec.origin, child],
        stdout=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            assert select.select([process.stdout], [], [], 5)[0]
            assert process.stdout.readline().strip() == "ready"
            process.terminate()
            assert process.communicate(timeout=5)[0].strip() == "(42, 'interrupted')"
        finally:
            if process.poll() is None:
                process.kill()


@pytest.mark.parametrize("outcome", ["deadline", "trainer_error", "spawn_error"])
def test_session_receipt_preserves_command_deadline_and_failure(tmp_path, monkeypatch, outcome):
    output = tmp_path / "session"
    monkeypatch.setattr(
        sys, "argv", ["night.py", "--output", str(output), "--task", "fixture", "--seconds", "60"]
    )
    monkeypatch.setattr(night, "memory_status", lambda *_: {"loaded_inference_models": 0})

    def worker(command, log, seconds):
        assert seconds == 60
        if outcome == "spawn_error":
            raise OSError("cannot launch")
        return (42, "exited", 1.0) if outcome == "trainer_error" else (-2, "session_deadline", 60.0)

    monkeypatch.setattr(night, "run_window", worker)
    if outcome == "deadline":
        night.main()
    else:
        with pytest.raises((OSError, SystemExit)):
            night.main()
    receipt = json.loads((tmp_path / "session-sessions/session-01.json").read_text())
    assert receipt["command"][1:3] == ["-m", "apple_harness_adapter.cli"]
    assert receipt["limit_seconds"] == 60
    assert (
        receipt["stop_reason"]
        == {
            "deadline": "session_deadline",
            "trainer_error": "exited",
            "spawn_error": "process_error",
        }[outcome]
    )
