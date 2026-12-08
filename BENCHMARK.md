# RTX 5080 benchmark

## Workload and measurement

The input is the 141-frame `shot_001` H.264/AAC MP4, 1344×768 at 24 fps. The expected output is 2688×1536, 5.875 seconds. The archived ComfyUI standard 7B INT8 ConvRot render provides the reference for all quality scores. Each native run uses a fresh CLI process, seed 42, a 768-pixel VAE tile, 64-pixel spatial overlap, and LAB color transfer.

The three configurations below ran sequentially on the same WSL2 RTX 5080 and the same executable (SHA-256 `a5feda26e14fac7bd2efdd4628f6837ede390bfab8b7a79691b26b2cdde20110`). Wall time includes loading weights, video I/O, inference, finalization and process exit. GPU-wide memory was sampled approximately every 250 ms. The initial device reading was about 1,352 MiB. The stage timers synchronize CUDA at phase boundaries.

| DiT | Pixel frames per chunk | Wall time | VAE encode | DiT + merge | VAE decode | Peak device memory | SSIM | Luma PSNR | Temporal luma MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INT8 ConvRot | 13 | 188.4 s | 41.1 s | 52.3 s | 90.5 s | 14,702 MiB | 0.9838 | 43.97 dB | 1.256 |
| NVFP4 | 13 | 166.6 s | 41.1 s | 32.1 s | 90.8 s | 14,706 MiB | 0.9677 | 38.65 dB | 1.819 |
| INT8 ConvRot | 21 | 177.1 s | 41.1 s | 42.5 s | 89.9 s | 14,699 MiB | 0.9520 | 36.08 dB | 2.368 |

INT8 with 13 pixel frames per chunk is the production default. It most closely reproduced the accepted reference. NVFP4 saved 20.2 seconds in the DiT stage. Increasing the INT8 chunk size changed temporal context and produced the largest frame-to-frame residual. All three outputs preserved video PTS and AAC packet payload. Quality comparisons include the effects of the video encoder. Temporal MAE is the mean absolute first difference of the native-minus-reference luma residual, measured in 8-bit luma levels.

## Fresh ComfyUI replay

A fresh Windows ComfyUI process on the same GPU executed the workflow embedded in the archived output. Startup took **9.18 s**, the prompt took **365.07 s**, and the total was **374.26 s**. Input staging preceded the timer for ComfyUI. The native INT8 CLI opens its input and writes the MP4 within its **188.4 s** wall time. This is **1.99×** against the cold ComfyUI process or **1.94×** against prompt time alone. Both processes used the OS file cache. The fresh and archived ComfyUI outputs had identical decoded luma and SSIM 1.0. Native H.264 uses NVENC P5/QP 16, producing a 42.1 MiB file versus roughly 20 MiB from ComfyUI.

A final rebuild using the default CLI arguments completed the same shot in **185.1 s** wall time (executable SHA-256 `4f8b3067857adc55e8768273c46ebbb85a8a2e0aa7ce85fa9b12a3ac2d8acd8b`). It reached 14,785 MiB total device memory and reproduced the INT8 quality scores in the table against the fresh replay. VAE decode accounted for 89.8 s. This final run was **2.02×** faster than the full fresh ComfyUI process and **1.97×** faster than its prompt alone.

## Kernel measurements and validation

- The initial native full-shot run took 394.5 s including process exit. The VAE decoder took 249.9 s. Nsight Systems attributed 70% of the initial 768-pixel tile GPU kernel time to cuDNN implicit-GEMM convolution.
- Spatial Winograd convolution, direct reads of the temporal halo and FP32 GEMM accumulation reduced full-shot VAE decode to approximately 90 s. The inverse transform retains FP32 intermediates on deep low-resolution layers.
- FP16 GEMM accumulation improved tile time from approximately 0.34 s to 0.31 s for four decoded frames. It exceeded the VAE fixture's 2.5% relative-RMS limit and was excluded from the production path.
- The first full-resolution resized frame differed from the RGB8/Pillow reference by 0.107 RGB8 levels RMS and at most 2 levels. The nine-frame VAE fixture exercised both the first slice and continued causal history. Encode relative RMS was at most 0.24%, and decode at most 1.29%.
- Both native quantized QKV projections matched the ComfyUI projection fixture to better than 1e-6 relative RMS. The full 36-block test uses a real nine-frame crop, identical conditioning, and the same noise. The production INT8 path passed the 0.12 final-latent relative-RMS limit. NVFP4 remains an experimental comparison path. Its full latent differed from its same-precision ComfyUI reference by approximately 0.27 relative RMS.

A second ComfyUI NVFP4 run on the same crop and noise, using PyTorch efficient attention and disabling BF16 reduced-precision GEMM reduction, differed from the original ComfyUI NVFP4 latent by 0.269 relative RMS. This quantifies sensitivity to backend arithmetic on this crop. INT8 remains the selection for reference fidelity.

A six-frame, audio-free VFR input exercised final padding and trimming. All six input timestamps were reproduced, including the two nonuniform intervals.

## Reproduction

Use `tests/benchmark.py` and `tests/compare_video.py` as described in the [README](README.md). Keep the same source, frame count, seed, VAE tiles and output codec settings when comparing DiT configurations. Keep other GPU jobs idle during timing.

A final experiment folded the identity residual add into the Winograd inverse transform. The old/new/new/old sequence of 768-pixel tile runs gave median warm times of 0.346 s and 0.347 s per four output frames, respectively. The separate residual add was retained.
