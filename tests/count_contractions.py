"""Dense video projection and stride-one Winograd GEMM work for the bulk 2x path."""

import argparse
import json


def ceil_div(n, divisor):
    return (n + divisor - 1) // divisor


def tile_ops(h, w, first, vae):
    def conv(t, height, width, channels, output):
        m = (
            6
            if vae == "fast"
            and min(channels, output) >= 128
            and min(height, width) >= 48
            else 4
        )
        spatial_tiles = ceil_div(height, m) * ceil_div(width, m)
        taps = 1 if vae == "fast" and first and t == 1 else 3
        return 2 * (m + 2) ** 2 * spatial_tiles * channels * output * taps * t

    t = 1 if first else 4
    c = 128
    enc = 0
    for level, out in enumerate((128, 256, 512, 512)):
        for _ in range(2):
            enc += conv(t, h >> level, w >> level, c, out)
            enc += conv(t, h >> level, w >> level, out, out)
            c = out
        if level in (1, 2):
            t = ceil_div(t, 2)
    enc += 4 * conv(t, h // 8, w // 8, c, c) + conv(t, h // 8, w // 8, c, 32)

    t = 1
    dec = conv(t, h // 8, w // 8, 16, 512) + 4 * conv(t, h // 8, w // 8, 512, 512)
    c = 512
    for level, out in enumerate((512, 512, 256, 128)):
        hh, ww = h >> (3 - level), w >> (3 - level)
        for _ in range(3):
            dec += conv(t, hh, ww, c, out)
            dec += conv(t, hh, ww, out, out)
            c = out
        if level < 3:
            if level < 2 and not first:
                t *= 2
            dec += conv(t, hh * 2, ww * 2, c, c)
    return enc, dec


def count(frames, tile, chunk, vae="fast"):
    latents = 1 + ceil_div(frames - 1, 4)
    stride = tile - 64

    def widths(pixels):
        return [
            min(tile, pixels - x)
            for x in range(0, pixels, stride)
            if x == 0 or pixels - x > 64
        ]

    enc = dec = 0
    for h in widths(1536):
        for w in widths(2688):
            for first, reps in ((True, 1), (False, latents - 1)):
                a, b = tile_ops(h, w, first, vae)
                enc += a * reps
                dec += b * reps
    latent_window = 1 + (chunk - 1) // 4
    step = latent_window - min(2, latent_window - 1)
    windows = []
    for start in range(0, latents, step):
        length = min(latent_window, latents - start)
        windows.append(length)
        if start + length == latents:
            break
    tokens = sum(windows) * 96 * 168
    # QKV, output projection, MLP expansion and contraction at hidden width 3072.
    dit = 2 * tokens * 36 * (3 + 1 + 4 + 4) * 3072**2
    return dict(
        vae_encode_flops=enc,
        vae_decode_flops=dec,
        dit_projection_ops=dit,
        latent_frames=latents,
        dit_windows=windows,
        video_tokens=tokens,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=141)
    parser.add_argument("--tile", type=int, default=768)
    parser.add_argument("--chunk", type=int, default=13)
    parser.add_argument(
        "--mode", "--vae", dest="vae", choices=("fast", "reference"), default="fast"
    )
    parser.add_argument("--precision", choices=("nvfp4", "int8"), default="nvfp4")
    parser.add_argument(
        "--sm-mhz",
        type=int,
        help="Estimate contraction-only seconds at a fixed RTX 5080 clock",
    )
    args = parser.parse_args()
    if (
        args.frames < 1
        or args.tile not in range(128, 1537, 16)
        or args.chunk not in range(1, 130, 4)
    ):
        parser.error(
            "expected positive frame count and supported CLI tile and chunk sizes"
        )
    work = count(args.frames, args.tile, args.chunk, args.vae)
    if args.sm_mhz is not None:
        if args.sm_mhz <= 0:
            parser.error("SM clock must be positive")
        clock_ratio = args.sm_mhz / 2617
        # NVIDIA Blackwell whitepaper Appendix B lists dense rates at boost clock.
        vae_rate = 112.6e12 * clock_ratio
        dit_rate = (900.4e12 if args.precision == "nvfp4" else 450.2e12) * clock_ratio
        vae_seconds = (work["vae_encode_flops"] + work["vae_decode_flops"]) / vae_rate
        dit_seconds = work["dit_projection_ops"] / dit_rate
        work["contraction_lower_bound_seconds"] = dict(
            vae=vae_seconds, dit=dit_seconds, combined=vae_seconds + dit_seconds
        )
    print(json.dumps(work, indent=2))
