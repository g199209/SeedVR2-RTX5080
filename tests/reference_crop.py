"""Encode nine frames of a real crop into the 7B parity fixture's conditioning tensor."""

import argparse
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("comfy", type=Path)
p.add_argument("vae", type=Path)
p.add_argument("video", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
sys.path.insert(0, str(args.comfy.resolve()))
import av
import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file
from comfy.ldm.seedvr.vae import MemoryState, VideoAutoencoderKLWrapper

frames = []
with av.open(str(args.video)) as container:
    for frame in container.decode(video=0):
        rgb = (frame.to_ndarray(format="gbrpf32le") * 255).clip(0, 255).astype(np.uint8)
        im = Image.fromarray(rgb).resize((2688, 1536), Image.Resampling.LANCZOS)
        frames.append(np.array(im.crop((896, 480, 1408, 736))))
        if len(frames) == 9:
            break
if len(frames) != 9:
    raise ValueError("nine decoded frames are required")
with torch.inference_mode():
    vae = VideoAutoencoderKLWrapper().eval()
    vae.load_state_dict(load_file(str(args.vae)))
    vae = vae.to(device="cuda", dtype=torch.float16)
    x = (
        torch.from_numpy(np.stack(frames))
        .float()
        .div_(255)
        .mul_(2)
        .sub_(1)
        .permute(3, 0, 1, 2)[None]
        .cuda()
        .half()
    )
    z = (
        vae.encoder(x, MemoryState.DISABLED, None, head_frames=None).chunk(2, dim=1)[0]
        * 0.9152
    )
    z.movedim(1, -1).contiguous().cpu().numpy().tofile(args.output)
