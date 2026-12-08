"""Export the RGB8/Pillow reference for the first decoded H.264 frame."""

import subprocess
import sys
import numpy as np
from PIL import Image

raw = subprocess.check_output(
    [
        "ffmpeg",
        "-loglevel",
        "error",
        "-i",
        sys.argv[1],
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gbrpf32le",
        "-",
    ]
)
planes = np.frombuffer(raw, dtype="<f4").reshape(3, 768, 1344)
rgb = (planes[[2, 0, 1]].transpose(1, 2, 0) * 255).clip(0, 255).astype("uint8")
np.asarray(Image.fromarray(rgb).resize((2688, 1536), Image.Resampling.LANCZOS)).tofile(
    sys.argv[2]
)
