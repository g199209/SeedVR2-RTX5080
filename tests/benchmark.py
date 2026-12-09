"""Measure a fresh native process, peak RSS, and sampled GPU-wide VRAM on WSL."""

import argparse
import ctypes
import json
import os
from pathlib import Path
import subprocess
import time


class Memory(ctypes.Structure):
    _fields_ = [
        ("version", ctypes.c_uint),
        ("total", ctypes.c_uint64),
        ("reserved", ctypes.c_uint64),
        ("free", ctypes.c_uint64),
        ("used", ctypes.c_uint64),
    ]


def checked(rc):
    if rc:
        raise RuntimeError(f"NVML error {rc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check-budgets", action="store_true")
    parser.add_argument("log", type=Path)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    nvml = ctypes.CDLL("libnvidia-ml.so.1")
    checked(nvml.nvmlInit_v2())
    try:
        gpu = ctypes.c_void_p()
        checked(nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(gpu)))
        memory = Memory(version=ctypes.sizeof(Memory) | (2 << 24))

        def used():
            checked(nvml.nvmlDeviceGetMemoryInfo_v2(gpu, ctypes.byref(memory)))
            return memory.used

        baseline = peak = used()
        with args.log.open("x") as log:
            start = time.monotonic()
            with subprocess.Popen(args.command, stdout=log, stderr=log) as child:
                while True:
                    peak = max(peak, used())
                    pid, status, usage = os.wait4(child.pid, os.WNOHANG)
                    if pid:
                        child.returncode = os.waitstatus_to_exitcode(status)
                        break
                    time.sleep(0.05)
            elapsed = time.monotonic() - start
    finally:
        nvml.nvmlShutdown()
    within = peak <= 14 * (1 << 30) and usage.ru_maxrss * 1024 <= 16 * (1 << 30)
    report = dict(
        command=args.command,
        seconds=elapsed,
        initial_device_MiB=baseline >> 20,
        peak_device_MiB=peak / (1 << 20),
        peak_RSS_MiB=usage.ru_maxrss / 1024,
        within_budgets=within,
        returncode=child.returncode,
    )
    args.log.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)
    return child.returncode or int(args.check_budgets and not within)


if __name__ == "__main__":
    raise SystemExit(main())
