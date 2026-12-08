"""Export a nine-frame causal VAE fixture with the installed ComfyUI implementation."""

import argparse
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument("comfy", type=Path)
p.add_argument("weights", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
sys.path.insert(0, str(args.comfy.resolve()))
import torch
from safetensors.torch import load_file
from comfy.ldm.seedvr.vae import MemoryState, VideoAutoencoderKLWrapper

args.output.mkdir(parents=True, exist_ok=True)


def save(name, tensor):
    tensor.movedim(1, -1).contiguous().half().cpu().numpy().tofile(args.output / name)


with torch.inference_mode():
    model = VideoAutoencoderKLWrapper().eval()
    model.load_state_dict(load_file(str(args.weights)))
    model = model.to(device="cuda", dtype=torch.float16)
    source = (
        torch.rand((1, 3, 9, 64, 64), generator=torch.Generator().manual_seed(42))
        .cuda()
        .half()
        * 2
        - 1
    )
    z = (
        model.encoder(source, MemoryState.DISABLED, None, head_frames=None).chunk(
            2, dim=1
        )[0]
        * 0.9152
    )
    out = model.decoder(z / 0.9152, MemoryState.DISABLED, None, tail_frames=None)
    save("pixels.f16", source)
    save("latent.f16", z)
    save("decoded.f16", out)
