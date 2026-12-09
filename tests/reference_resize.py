"""Export ComfyUI's PyAV decode and RGB8/Pillow resize for one frame or a full clip."""

import argparse

import av
import numpy as np
from PIL import Image

from scale_geometry import scale_geometry

parser = argparse.ArgumentParser()
parser.add_argument("input")
parser.add_argument("output")
parser.add_argument("--all-frames", action="store_true")
parser.add_argument("--scale", type=float, default=2.0)
args = parser.parse_args()

with av.open(args.input) as container, open(args.output, "wb") as output:
    count = 0
    for frame in container.decode(video=0):
        if frame.format.name == "yuvj420p":
            rgb = frame.to_ndarray(format="rgb24")
        else:
            rgb = np.clip(frame.to_ndarray(format="gbrpf32le") * 255, 0, 255).astype(
                np.uint8
            )
        content, aligned = scale_geometry(frame.width, frame.height, args.scale)
        resized = Image.fromarray(rgb).resize(content, Image.Resampling.LANCZOS)
        padded = np.pad(
            np.asarray(resized),
            ((0, aligned[1] - content[1]), (0, aligned[0] - content[0]), (0, 0)),
            mode="edge",
        )
        output.write(padded.tobytes())
        count += 1
        if not args.all_frames:
            break
    if not count:
        raise ValueError("no video frames")
