"""Measure one native run on a shot, including startup and GPU-wide VRAM sampling."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("log", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    smi = shutil.which("nvidia-smi") or "/usr/lib/wsl/lib/nvidia-smi"

    def memory():
        out = subprocess.check_output(
            [
                smi,
                "-i",
                "0",
                "--query-gpu=memory.used",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        return int(out.strip())

    baseline = maximum = memory()
    with args.log.open("x") as log:
        start = time.monotonic()
        with subprocess.Popen(args.command, stdout=log, stderr=log) as child:
            while child.poll() is None:
                maximum = max(maximum, memory())
                time.sleep(0.25)
        elapsed = time.monotonic() - start
    report = dict(
        command=args.command,
        seconds=elapsed,
        initial_device_MiB=baseline,
        peak_device_MiB=maximum,
        returncode=child.returncode,
    )
    args.log.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return child.returncode


if __name__ == "__main__":
    raise SystemExit(main())
