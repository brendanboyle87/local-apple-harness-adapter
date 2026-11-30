"""Keep the upper-context MLX process inside a conservative host footprint."""

import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-gib", required=True, type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    child = subprocess.Popen(command)
    libproc = ctypes.CDLL("/usr/lib/libproc.dylib")
    data = (ctypes.c_uint64 * 12)()
    peak = 0
    stopped = False
    try:
        while child.poll() is None:
            if libproc.proc_pid_rusage(child.pid, 0, ctypes.byref(data)) == 0:
                peak = max(peak, data[9])
                if peak > args.limit_gib * 2**30:
                    stopped = True
                    child.terminate()
                    break
            time.sleep(0.5)
        try:
            status = child.wait(timeout=10)
        except subprocess.TimeoutExpired:
            child.kill()
            status = child.wait()
    except BaseException:
        if child.poll() is None:
            child.terminate()
        raise
    args.output.write_text(
        json.dumps(
            {
                "limit_gib": args.limit_gib,
                "sample_interval_seconds": 0.5,
                "max_sampled_physical_footprint_bytes": peak,
                "terminated": stopped,
                "exit_status": status,
            },
            indent=2,
        )
        + "\n"
    )
    raise SystemExit(1 if status else 0)


if __name__ == "__main__":
    main()
