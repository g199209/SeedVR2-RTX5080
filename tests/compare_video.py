"""Check container timing/audio, per-frame SSIM and temporal luma residual against a reference."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import numpy as np

from scale_geometry import scale_geometry


def probe(path, entries, select=None):
    args = ["ffprobe", "-v", "error"]
    if select:
        args += ["-select_streams", select]
    return json.loads(
        subprocess.check_output(args + ["-show_entries", entries, "-of", "json", path])
    )


def audio_packet_digest(path):
    # Hash packet boundaries, timing and payload in order even for a multi-hour AAC track.
    with subprocess.Popen(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a:0",
            "-show_entries",
            "packet=pts_time,dts_time,duration_time,data_hash",
            "-show_data_hash",
            "sha256",
            "-of",
            "compact",
            path,
        ],
        stdout=subprocess.PIPE,
    ) as proc:
        digest = hashlib.file_digest(proc.stdout, "sha256").digest()
        if proc.wait():
            raise RuntimeError("ffprobe failed while reading AAC packets")
    return digest


def pixel_hash(path):
    result = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            path,
            "-map",
            "0:v:0",
            "-c:v",
            "rawvideo",
            "-pix_fmt",
            "yuv420p",
            "-fps_mode",
            "passthrough",
            "-f",
            "hash",
            "-hash",
            "sha256",
            "-",
        ],
        text=True,
    )
    return result.strip().removeprefix("SHA256=")


def dimensions(path):
    stream = probe(path, "stream=width,height", "v:0")["streams"][0]
    return stream["width"], stream["height"]


def quality(reference, output):
    width, height = dimensions(output)
    if dimensions(reference) != (width, height):
        raise ValueError("quality reference/output dimensions differ")
    ssim = subprocess.run(
        [
            "ffmpeg",
            "-hide_banner",
            "-i",
            reference,
            "-i",
            output,
            "-lavfi",
            "[0:v]settb=1/1,setpts=N[ref];[1:v]settb=1/1,setpts=N[out];"
            "[ref][out]ssim=shortest=1:stats_file=-",
            "-an",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    score = float(re.findall(r"All:([0-9.]+)", ssim.stderr)[-1])

    frame_ssim = [float(x) for x in re.findall(r"All:([0-9.]+)", ssim.stdout)]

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

    procs = [luma(f) for f in (reference, output)]
    count = 0
    previous = None
    deltas = []
    squares = []
    try:
        while True:
            pair = [proc.stdout.read(width * height) for proc in procs]
            if not all(pair):
                if any(pair):
                    raise ValueError("reference/output frame counts differ")
                break
            a, b = [np.frombuffer(x, np.uint8).astype(np.int16) for x in pair]
            err = a - b
            squares.append(float(np.mean(err.astype(np.float32) ** 2)))
            if previous is not None:
                deltas.append(float(np.mean(np.abs(err - previous))))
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

    if not count or len(frame_ssim) != count:
        raise ValueError("incomplete per-frame metrics")
    mse = sum(squares) / count
    scores = dict(
        frames=count,
        ssim=score,
        worst_frame_ssim=min(frame_ssim),
        worst_ssim_frame_0based=int(np.argmin(frame_ssim)),
        luma_psnr_dB=float(10 * np.log10(255**2 / mse)) if mse else None,
        luma_identical=bool(mse == 0),
        temporal_luma_mae=sum(deltas) / max(1, count - 1),
    )
    return scores, dict(ssim=frame_ssim, luma_mse=squares, temporal_luma_mae=deltas)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument(
        "reference",
        type=Path,
        nargs="?",
        help="Quality reference for pixel comparisons",
    )
    p.add_argument("output", type=Path)
    p.add_argument("--scale", type=float, default=2.0, help="Scale used by the CLI")
    comparison = p.add_mutually_exclusive_group()
    comparison.add_argument(
        "--floor-against",
        type=Path,
        help="Require each frame to match or exceed this encode against the same reference",
    )
    comparison.add_argument(
        "--compare-against",
        type=Path,
        help="Report per-frame differences to this encode without enforcing a zero-loss floor",
    )
    p.add_argument(
        "--exact-pixels-against",
        type=Path,
        help="Require identical decoded Y, U and V bytes to the control video",
    )
    args = p.parse_args()
    if args.reference is None and (
        args.compare_against or args.floor_against or args.exact_pixels_against
    ):
        p.error("pixel comparisons require a reference video")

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
    _, expected = scale_geometry(*dimensions(args.source), args.scale)
    if out[0]["codec_name"] != "h264" or dimensions(args.output) != expected:
        raise ValueError(f"expected H.264 at {expected}, got {out}")
    if timestamps(args.output) != pts:
        raise ValueError("source/output video PTS differ")
    audio_streams = [
        probe(path, "stream=codec_name", "a:0")["streams"]
        for path in (args.source, args.output)
    ]
    if audio_streams[0] != audio_streams[1]:
        raise ValueError("audio stream layout differs")
    if audio_streams[0]:
        if audio_packet_digest(args.source) != audio_packet_digest(args.output):
            raise ValueError("AAC packet payload or timestamps differ")
    source_video = probe(args.source, "stream=start_time,duration", "v:0")
    if source_video != probe(args.output, "stream=start_time,duration", "v:0"):
        raise ValueError("source/output video presentation interval differs")
    if args.reference is None:
        print(json.dumps(dict(frames=len(pts), pts_match=True, streams=out), indent=2))
        return 0
    scores, frames = quality(args.reference, args.output)
    scores.update(pts_match=True, streams=out)
    passed = True
    control = args.floor_against or args.compare_against
    if control:
        if timestamps(control) != pts:
            raise ValueError("quality floor video PTS differ from source")
        _, floor = quality(args.reference, control)
        checks = {}
        for metric, values in frames.items():
            # MSE is monotonic in the opposite direction to PSNR, including for identical frames.
            direction = 1 if metric == "ssim" else -1
            margins = [
                direction * (a - b) for a, b in zip(values, floor[metric], strict=True)
            ]
            misses = [i for i, value in enumerate(margins) if value < 0]
            checks[metric] = dict(
                samples=len(margins),
                below_floor=len(misses),
                min_margin=min(margins, default=None),
                median_margin=float(np.median(margins)) if margins else None,
            )
            if misses:
                # A temporal residual belongs to the later frame in the pair.
                checks[metric]["first_failing_frame_0based"] = misses[0] + (
                    metric == "temporal_luma_mae"
                )
                passed = False
        finite_psnr = [
            float(10 * np.log10(b / a))
            for a, b in zip(frames["luma_mse"], floor["luma_mse"], strict=True)
            if a and b
        ]
        scores["frame_psnr_delta_dB"] = dict(
            min_finite=min(finite_psnr, default=None),
            median_finite=float(np.median(finite_psnr)) if finite_psnr else None,
            infinite_gains=sum(
                a == 0 and b > 0
                for a, b in zip(frames["luma_mse"], floor["luma_mse"], strict=True)
            ),
            infinite_losses=sum(
                a > 0 and b == 0
                for a, b in zip(frames["luma_mse"], floor["luma_mse"], strict=True)
            ),
        )
        if args.floor_against:
            scores["per_frame_quality_floor"] = dict(passed=passed, metrics=checks)
        else:
            scores["per_frame_comparison"] = checks
            passed = True
    if args.exact_pixels_against:
        if timestamps(args.exact_pixels_against) != pts:
            raise ValueError("pixel comparison video PTS differ from source")
        actual = pixel_hash(args.output)
        expected = pixel_hash(args.exact_pixels_against)
        scores["decoded_yuv420p"] = dict(
            identical=actual == expected, sha256=actual, control_sha256=expected
        )
        passed = passed and actual == expected
    print(json.dumps(scores, indent=2, allow_nan=False))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
