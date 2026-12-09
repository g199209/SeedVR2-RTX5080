"""Generate a short 2x validation input with cuts, flat fields, thin lines and seeded noise."""

import argparse
import subprocess
from pathlib import Path

import numpy as np


def frames():
    height, width = 768, 1344
    y, x = np.indices((height, width), dtype=np.int32)
    rng = np.random.default_rng(8675309)
    for i in range(13):
        if i < 3:
            image = np.repeat((16 + x * 190 // width)[..., None], 3, 2).astype(np.uint8)
            image[130:470, 100 + 43 * i : 320 + 43 * i] = (12, 15, 23)
        elif i < 7:
            image = np.stack(
                [
                    ((x + 3 * i) // 3 + y // 4) % 2 * 210 + 20,
                    ((x + 7 * i) // 13) % 2 * 180 + 20,
                    ((x - y + 11 * i) // 7) % 2 * 225 + 15,
                ],
                axis=2,
            ).astype(np.uint8)
        elif i < 9:
            image = np.full((height, width, 3), 235 if i == 7 else 20, np.uint8)
        else:
            image = rng.integers(6, 250, size=(height, width, 3), dtype=np.uint8)
        yield image


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    cmd = [
        "ffmpeg",
        "-n",
        "-nostdin",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pixel_format",
        "rgb24",
        "-video_size",
        "1344x768",
        "-framerate",
        "24",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-crf",
        "12",
        "-pix_fmt",
        "yuv420p",
        "-colorspace",
        "bt709",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        args.output,
    ]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin:
            for frame in frames():
                encoder.stdin.write(frame.tobytes())
        if encoder.wait():
            raise SystemExit(encoder.returncode)
