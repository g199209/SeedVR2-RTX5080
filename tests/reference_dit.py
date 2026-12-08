"""Export tensors for native 7B validation from the installed ComfyUI runtime."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

parser = argparse.ArgumentParser()
parser.add_argument("comfy", type=Path)
parser.add_argument("weights", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument(
    "--latent",
    type=Path,
    required=True,
    help="THWC FP16 conditioning from reference_crop.py",
)
args = parser.parse_args()
sys.path.insert(0, str(args.comfy.resolve()))
import comfy.model_management as mm
import comfy.sd

args.output.mkdir(parents=True, exist_ok=True)


def save(name, value):
    value.contiguous().half().cpu().numpy().tofile(args.output / name)


with torch.inference_mode():
    patcher = comfy.sd.load_diffusion_model(str(args.weights))
    mm.load_models_gpu([patcher])
    model = patcher.model.diffusion_model
    dtype = patcher.model.get_dtype()
    z = torch.from_numpy(np.fromfile(args.latent, np.float16).reshape(1, 3, 32, 64, 16))
    z = z.movedim(-1, 1).cuda().contiguous()
    noise = torch.randn(z.shape, generator=torch.Generator().manual_seed(42)).cuda()
    cond = torch.cat([z, torch.ones_like(z[:, :1])], dim=1)
    save("z.f16", z.movedim(1, -1))
    save("noise.f16", noise.movedim(1, -1))

    probe = (
        torch.randn((128, 3072), generator=torch.Generator().manual_seed(33))
        .cuda()
        .to(dtype)
    )
    save("linear_in.f16", probe)
    save("linear_out.f16", model.blocks[0].attn.proj_qkv.vid(probe))

    def record_first_block(module, inputs, result):
        save("block0.f16", result[0])

    handle = model.blocks[0].register_forward_hook(record_first_block)
    velocity = model(
        noise.to(dtype),
        torch.tensor([1000.0], device="cuda", dtype=dtype),
        model.positive_conditioning.unsqueeze(0).to(dtype),
        condition=cond.to(dtype),
        transformer_options={"cond_or_uncond": [0]},
    )
    handle.remove()
    save("result.f16", (noise - velocity.float()).movedim(1, -1))
    print(f"{args.weights.name} {dtype} {tuple(velocity.shape)}")
