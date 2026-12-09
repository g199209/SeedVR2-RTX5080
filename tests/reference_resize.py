"""Export ComfyUI's PyAV decode and RGB8/Pillow resize for one frame or a full clip."""

import argparse

import av
import numpy as np
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("input")
parser.add_argument("output")
parser.add_argument("--all-frames", action="store_true")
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
        resized = Image.fromarray(rgb).resize((2688, 1536), Image.Resampling.LANCZOS)
        output.write(np.asarray(resized).tobytes())
        count += 1
        if not args.all_frames:
            break
    if not count:
        raise ValueError("no video frames")
