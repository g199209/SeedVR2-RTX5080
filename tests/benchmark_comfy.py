"""Time the saved SeedVR2 workflow in a fresh local ComfyUI process.

Run with ComfyUI's Python environment. The workflow JSON is the 'prompt' tag of
the reference MP4. Only local inputs/outputs and the two weight folders are used.
"""

import argparse
import json
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

parser = argparse.ArgumentParser()
for name in ("comfy", "models", "workflow", "input", "output"):
    parser.add_argument(name, type=Path)
args = parser.parse_args()
if args.output.exists():
    raise FileExistsError(args.output)
wf = json.loads(args.workflow.read_text())
for node in wf.values():
    if node["class_type"] == "LoadVideo":
        node["inputs"]["file"] = args.input.name
    if node["class_type"] == "SaveVideo":
        node["inputs"]["filename_prefix"] = "seedvr2-benchmark"
    node.pop("is_changed", None)
with tempfile.TemporaryDirectory(prefix="seedvr2-reference-") as tmp:
    root = Path(tmp)
    for folder in ("input", "output", "custom_nodes", "user", "temp"):
        (root / folder).mkdir()
    shutil.copyfile(args.input, root / "input" / args.input.name)
    paths = root / "extra.yaml"
    paths.write_text(
        "seedvr2:\n  base_path: "
        + json.dumps(str(args.models.resolve()))
        + "\n  vae: vae\n  diffusion_models: diffusion_models\n"
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"

    def request(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            url + path, data, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=20) as reply:
            return json.load(reply)

    started = time.monotonic()
    with args.output.with_suffix(".server.log").open("x", encoding="utf-8") as log:
        child = subprocess.Popen(
            [
                sys.executable,
                "-B",
                "main.py",
                "--port",
                str(port),
                "--listen",
                "127.0.0.1",
                "--base-directory",
                str(root),
                "--extra-model-paths-config",
                str(paths),
                "--disable-all-custom-nodes",
                "--disable-auto-launch",
                "--offline",
                "--database-url",
                "sqlite:///:memory:",
            ],
            cwd=args.comfy,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            while True:
                if child.poll() is not None or time.monotonic() - started > 180:
                    raise RuntimeError("ComfyUI startup failed")
                try:
                    request("/system_stats")
                    break
                except (TimeoutError, urllib.error.URLError):
                    time.sleep(0.5)
            ready = time.monotonic()
            pid = request("/prompt", {"prompt": wf})["prompt_id"]
            while True:
                if child.poll() is not None or time.monotonic() - ready > 1800:
                    raise RuntimeError("ComfyUI job stopped or timed out")
                item = request("/history/" + pid).get(pid)
                if item:
                    if item["status"]["status_str"] != "success":
                        raise RuntimeError(item["status"])
                    break
                time.sleep(0.25)
            finished = time.monotonic()
            files = list((root / "output").rglob("*.mp4"))
            if len(files) != 1:
                raise RuntimeError(f"expected one output, found {files}")
            shutil.copyfile(files[0], args.output)
            report = dict(
                startup_seconds=ready - started,
                request_seconds=finished - ready,
                cold_total_seconds=finished - started,
                prompt_id=pid,
            )
            args.output.with_suffix(".timing.json").write_text(
                json.dumps(report, indent=2)
            )
            print(json.dumps(report), flush=True)
        finally:
            child.terminate()
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
