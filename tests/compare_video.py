"""Check container timing/audio, per-frame SSIM and temporal luma residual against a reference."""

import argparse
import json
from pathlib import Path
import re
import subprocess
import numpy as np


def probe(path, entries, select=None):
    args = ["ffprobe", "-v", "error"]
    if select:
        args += ["-select_streams", select]
    return json.loads(
        subprocess.check_output(args + ["-show_entries", entries, "-of", "json", path])
    )


def audio_hash(path):
    return subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:a:0",
            "-c",
            "copy",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    ).strip()


def main():
    p = argparse.ArgumentParser()
    for name in ("source", "reference", "output"):
        p.add_argument(name, type=Path)
    args = p.parse_args()

    def timestamps(path):
        return [
            x["best_effort_timestamp_time"]
            for x in probe(path, "frame=best_effort_timestamp_time", "v:0")["frames"]
        ]

    pts = timestamps(args.source)
    out = probe(
        args.output,
        "stream=codec_name,width,height,nb_frames,duration,color_space,color_transfer",
    )["streams"]
    if out[0]["codec_name"] != "h264" or (out[0]["width"], out[0]["height"]) != (
        2688,
        1536,
    ):
        raise ValueError(out)
    if timestamps(args.output) != pts:
        raise ValueError("source/output video PTS differ")
    audio_streams = [
        probe(path, "stream=codec_name", "a:0")["streams"]
        for path in (args.source, args.output)
    ]
    if audio_streams[0] != audio_streams[1]:
        raise ValueError("audio stream layout differs")
    if audio_streams[0]:
        if audio_hash(args.source) != audio_hash(args.output):
            raise ValueError("AAC payload differs")
        entries = "packet=pts_time,dts_time,duration_time"
        if probe(args.source, entries, "a:0") != probe(args.output, entries, "a:0"):
            raise ValueError("AAC packet timestamps differ")
    ssim = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            args.reference,
            "-i",
            args.output,
            "-lavfi",
            "ssim=shortest=1",
            "-an",
            "-f",
            "null",
            "-",
        ],
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    score = float(re.findall(r"All:([0-9.]+)", ssim.stderr)[-1])

    def luma(path):
        return subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-threads",
                "3",
                "-i",
                path,
                "-vf",
                "extractplanes=y",
                "-fps_mode",
                "passthrough",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-",
            ],
            stdout=subprocess.PIPE,
        )

    procs = [luma(f) for f in (args.reference, args.output)]
    count = 0
    previous = None
    delta = 0.0
    squared = 0.0
    try:
        while True:
            pair = [proc.stdout.read(2688 * 1536) for proc in procs]
            if not all(pair):
                if any(pair):
                    raise ValueError("reference/output frame counts differ")
                break
            a, b = [np.frombuffer(x, np.uint8).astype(np.int16) for x in pair]
            err = a - b
            squared += np.mean(err.astype(np.float32) ** 2)
            if previous is not None:
                delta += np.mean(np.abs(err - previous))
            previous = err
            count += 1
        for proc in procs:
            if proc.wait():
                raise RuntimeError("FFmpeg decode failed")
    finally:
        for proc in procs:
            proc.stdout.close()
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    print(
        json.dumps(
            dict(
                frames=count,
                pts_match=True,
                ssim=score,
                luma_psnr_dB=float(10 * np.log10(255**2 / (squared / count)))
                if squared
                else None,
                luma_identical=bool(squared == 0),
                temporal_luma_mae=delta / max(1, count - 1),
                streams=out,
            ),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
