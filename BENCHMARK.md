# RTX 5080 benchmark

## VRAM by output scale

Commit `9aeb9ce` processed the same 13-frame 960×540 H.264 clip at three scales with the default SeedVR2-7B NVFP4 fast settings. Each run started in a fresh process with 1.03 GiB already in use on the RTX 5080. NVML sampled device-wide memory every 50 ms, including the desktop.

| Scale | Encoded output | VAE tiles per frame | Peak VRAM (GiB) |
|---|---|---:|---:|
| 1× | 960×544 | 2 | 8.97 |
| 2× | 1920×1088 | 6 | 11.83 |
| 4× | 3840×2160 | 18 | 12.48 |

Going from 2× to 4× increased the sampled peak by 0.65 GiB. The VAE processes the additional tiles sequentially, while full-frame buffers and the DiT token count grow with the aligned output area. In a separate 29-frame control using a prototype build, holding the output at 2688×1536 and changing the input size for 1.5×, 2× and 4× gave peaks of 12.65–13.01 GiB.

## Bounded streaming release

The C++23/CUDA engine processes each temporal segment with the standard SeedVR2-7B NVFP4 DiT, the FP16 VAE and the same 2× spatial geometry. One decoder, encoder and muxer cover the entire input. Segment boundaries reset VAE history and the DiT window grid. The CLI writes resized frames, decoded tiles and latents to bounded RAM or VRAM. The only disk data written by inference is the output MP4.

Wall time includes process startup and finalization. Peak RSS is Linux `wait4` high water for the native process. Peak VRAM is NVML v2 device-wide `memory.used` sampled every 50 ms on the WSL display GPU. Acceptance ceilings are 16,384 MiB and 14,336 MiB respectively.

| Input and settings | Segment lengths | Wall time | Peak RSS, MiB | Peak VRAM, MiB |
|---|---|---:|---:|---:|
| 425 project frames, automatic segment length | 208 + 208 + 9 | 372.9 s | 9,901 | 13,560 |
| Original shot_001, 24 fps | 141 | 123.1 s | 7,531 | 13,272 |
| 200 project frames, explicit cut at 101 | 101 + 99 | 178.8 s | 7,059 | 13,224 |
| Same 200 frames, cut on the temporal stride | 104 + 96 | 178.5 s | 7,109 | 13,598 |
| 10-hour timeline, NVFP4 on stdin | 8 + 8 + 4 | 28.2 s | 6,020 | 12,774 |
| Independent street clip, 10 fps | 64 + 64 + 13 | 129.2 s | 6,667 | 13,312 |
| Stress clip with a separate 1,536 MiB CUDA allocation | 13 | 15.8 s | 6,017 | 12,859 |
| Audio-free VFR, INT8 ConvRot | 5 + 1 | 13.0 s | 9,318 | 12,291 |

The automatic 425-frame run used the same 208-frame capacity on all three segments, including the short tail. Its measured throughput was **1.14 frames/s**. Extrapolating that throughput to 10 hours at 24 fps gives **8.8 days** on this GPU.

The 141-frame output MP4 matched the previous fused release byte-for-byte (SHA-256 `50aebd5bd75b8aca9b2eb088377891e30f016388944fc6e2402c6c6b2ac86711`). That run previously took 122.6 s and reached 15,840 MiB. On the modified engine the VAE encoder, DiT and VAE decoder took 29.2 s, 26.3 s and 64.5 s.

With an explicit 101-frame cut, the 200-frame output scored 0.968736 mean SSIM against the earlier *continuous native NVFP4 output* of the same input. Frames 0–88 were identical in the SSIM test. At frame 101 (the first frame of segment two), SSIM was 0.955438. The minimum was 0.844629 at frame 141, where the input jumps back to the beginning of the project shot. Differences can extend beyond a segment boundary as the local temporal sampling grids change. The continuous baseline took 173.9 s and reached 15,876 MiB. The earlier cross-segment replay prototype took 253.7 s on this input.

The VAE samples every four pixel frames and the default DiT windows advance by two latent frames. Choosing an independent segment length divisible by eight keeps both grids in phase across segments. Moving the explicit cut from 101 to 104 raised mean SSIM against continuous inference from 0.968736 to **0.984759**, worst-frame SSIM from 0.844629 to **0.944068**, and luma PSNR from 37.71 to **41.92 dB**. The mean SSIM over the first eight frames after the new cut was 0.972470. This rule depends only on the model geometry and memory allowance. At default settings the frame buffers fit 208 frames per segment.

On the independent street footage, 64-frame aligned segments scored 0.973836 SSIM against the ComfyUI INT8 reference, compared with 0.975902 for continuous native NVFP4. The worst frame lost 0.020017 SSIM against that reference.

In the GPU-pressure test the board already used 3,079 MiB before the CLI started. The segment pool had 9,984 MiB available. The compact VAE retained original FP16 weights and rebuilt the current Winograd filter as needed. The stress output scored 0.826728 SSIM against the ComfyUI INT8 reference. A retry test injected two consecutive CUDA allocation failures after the sixth decoded tile readback. Reference mode recovered at the active tile and matched every decoded Y, U and V byte of the native NVFP4 stress control (SHA-256 `55da8b8098baac795711a363c15992ecd6153c869a6e7a7868dab66837117713`).

The long-timeline fixture has 20 video frames spaced 1,800 s apart and AAC through 36,000 s. Its last video PTS is 6,156,000,000 ticks at 1/180000. The integration run pipes the input through stdin, forces three independent segments and checks the output presentation interval, every video PTS and all 280,690 AAC packet payloads and timestamps. A separate planner check walks all 864,000 frames at 24 fps and 2,160,000 frames at 60 fps with partial final segments. Full-rate 10-hour model inference has not been timed.

To generate a fresh sparse timeline and validate it on the current machine, run the following from the repository root. The FFmpeg-generated silent track has 281,251 AAC packets. Piping this file through the CLI took 27.0 s, peaked at 6,021 MiB RSS and 12,854 MiB GPU-wide, and preserved all video timestamps and AAC packets. The reader validates the NVDEC surface when an early stream probe has no decoded pixel format.

```sh
ffmpeg -n -v error -f lavfi -i 'testsrc2=size=1344x768:rate=1/1800' \
  -f lavfi -i 'anullsrc=r=8000:cl=mono' -t 36000 -c:v libx264 -bf 0 \
  -video_track_timescale 180000 -c:a aac -b:a 12k -movflags +faststart sparse.mp4
TMPDIR=/nonexistent python3 tests/benchmark.py --check-budgets sparse.log \
  ./build/seedvr2 - sparse-2x.mp4 --segment-frames 8 < sparse.mp4
python3 tests/compare_video.py sparse.mp4 sparse-2x.mp4
cmake --build build --target validate_budget && ./build/validate_budget
```

## Fused VAE release

On the 141-frame `shot_001`, the default native 7B NVFP4 engine took **122.6 s** from process launch to exit. The previous native release, commit `8d01383`, took **137.2 s** with the same hardware monitoring, or **1.12×** speedup. A separate uninstrumented baseline run took 134.0 s. The source, seed, target resolution (2688×1536), VAE tile geometry, FP16/FP32 VAE arithmetic, DiT checkpoint and all 17 four-latent DiT windows were fixed. The released runtime source is `d20a06d`. The measured executable SHA-256 is `f55304f149fba1eb47f9aefd02397d203c5c7da0acf883b4c02b7a2d1254b3f8`.

The rebuilt CLI (SHA-256 `b01dcbbcf9925416986bfd91afff2d4ee91c8590762d55e04250aa612b7dea19`) reproduced the measured stress MP4 byte-for-byte. All 95 CUDA functions had identical SASS instructions in the measured and rebuilt binaries.

### Fusion regions

- The eligible continuing fast-mode upsampler computes its 1×1 projection with a CUTLASS GEMM. Its epilogue rounds the accumulator to FP16, adds the FP16 bias and stores directly into spatial and temporal pixel-shuffle positions. The wide projection tensor and separate shuffle pass disappear on this path.
- Eligible F(6,3) convolutions point a single cuBLAS pointer batch at all 64 coefficient planes and the overlapping temporal windows. The same transformed weights and input taps are reused. The inverse transform adds the residual and accumulates FP32 sums and squares from the FP16 outputs. A final reduction supplies GroupNorm across the entire spatial tile before normalization.
- GroupNorm writes the last two activated frames directly into storage retained by the next causal convolution. The inference scheduler can pair latent slices, with high-resolution slices capped at four pixel frames of a full-size tile. Full-size pairing requires at least 13 GiB available when the VAE starts. Smaller tiles can pair within the original spatial footprint. Reference mode and the low-memory schedule keep a one-latent limit.

### Full-clip time, memory and quality

The controlled timing above and the validation table below use fresh CLI processes with a warm OS file cache on the WSL display GPU. The previous-release column in the table uses the corresponding earlier validation runs. All long clips have 141 frames. SSIM and luma PSNR compare the decoded output with the same ComfyUI INT8 reference for each input. The worst Δ columns use the difference in frame scores between the fused and previous fast implementations. GroupNorm retains the original spatial extent and group definition. Fusing partial reductions changes their FP32 summation order.

| Input | Previous fast | Fused | Peak GPU-wide MiB | SSIM, fused / previous | Worst frame ΔSSIM | Worst frame ΔPSNR |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 135.3 s | 122.6 s | 15,840 | 0.968091 / 0.967966 | -0.000777 | -0.146 dB |
| 012 | 135.7 s | 121.7 s | 15,907 | 0.965403 / 0.965349 | -0.001448 | -0.209 dB |
| 013 | 132.4 s | 121.7 s | 15,907 | 0.968391 / 0.968266 | -0.000792 | -0.278 dB |
| 025 | 132.1 s | 120.9 s | 14,949 | 0.969615 / 0.969549 | -0.001064 | -0.347 dB |
| street | 136.0 s | 122.1 s | 15,907 | 0.975902 / 0.975898 | -0.000386 | -0.133 dB |
| stress | 14.8 s | 13.5 s | 15,069 | 0.824682 / 0.816424 | -0.000003 | -0.018 dB |

The stress input contains 13 frames of hard cuts, sharp patterns and seeded noise. With the independently replayed ComfyUI NVFP4 encode as the additional comparison, its worst per-frame ΔSSIM was -0.021119 on stress and -0.004775 on shot_001. The six inputs passed the frame count, PTS and audio checks. Reference mode reproduced every decoded Y, U and V byte of the original native NVFP4 stress control. The six-frame VFR fixture retained its nonuniform PTS.

### GPU resource measurements

Windows NVML GPM sampled the physical GPU at about 350 ms intervals during the paired shot_001 runs. Each phase excludes boundary samples. Device traffic is estimated as duration × mean DRAM bandwidth utilization × 960 GB/s. Initial GPU-wide memory was 2,307 MiB for the control and 1,724 MiB for the candidate. The sampled peaks were 14,596 and 15,840 MiB. [NVML GPM metric definitions](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlGpmEnums.html)

| Phase | Previous → fused time | Previous → fused estimated GDDR7 traffic | Previous → fused Tensor activity |
|---|---:|---:|---:|
| VAE encode | 35.0 → 29.5 s | 17.6 → 17.0 TB | 18.7% → 22.6% |
| DiT + merge | 26.7 → 26.6 s | 11.8 → 12.0 TB | 41.0% → 41.9% |
| VAE decode | 72.5 → 62.4 s | 44.0 → 35.5 TB | 20.9% → 24.4% |

Across VAE encode and decode, estimated GDDR7 traffic fell **61.7 → 52.5 TB**, a 14.9% reduction. The corresponding SM clocks remained within 15 MHz across paired phases. A separate Nsight Systems capture of a warm, continuing four-frame 768-pixel decoder tile recorded 5,378 → 2,751 CUDA kernel launches and 6.01 → 2.39 GB of explicit DtoD copies. The capture measures device work on one tile. The full-clip wall times include host and media work.

### Implementation trials

In the sustained 768-pixel tile A/B, carrying four temporal windows in one GEMM batch and fusing residual and statistics epilogues reduced warm decode from about 278 ms to 251–256 ms. Isolated four-frame convolutions measured 8.63 → 7.46 ms for 128→128 channels at 768² and 16.55 → 13.50 ms for 256→128 channels at 768². Explicitly expanding the overlapping temporal windows instead took 13.07 ms and 23.53 ms.

A candidate fused upsampler bias and pixel shuffle into the next input transform. Its full-clip output remained byte-identical and its isolated tile gain was around 1 ms. Another candidate fused GroupNorm, SiLU and the input transform using shared 14×14 patches. It increased the same tile from roughly 274 ms to 285 ms. The shipped fast path uses the direct projection epilogue, a separate efficient GroupNorm pass and shared causal storage.

The contraction count and the optimistic 40.3 s contraction-only bound for the fast schedule are unchanged. Use `tests/count_contractions.py --mode fast --precision nvfp4 --sm-mhz 3090`. `build/validate_vae work/vae` also exercises unequal spatial dimensions in the permuted GEMM output and the original nine-frame reference in single- and two-latent batches.

## Previous NVFP4 release

The default processes all 141 frames of `shot_001` at **1344×768 → 2688×1536** with all 36 SeedVR2-7B blocks. It took **135.3 s** from process launch to exit, compared with **166.6 s** for the earlier native NVFP4 executable and **350.9 s** for a fresh ComfyUI run of the same 7B NVFP4 checkpoint (2.59×). ComfyUI prompt execution took 343.7 s. Both programs had a warm OS file cache. The native timer includes opening the input, loading weights, NVDEC, inference, color processing, NVENC, audio mux and exit.

Measured executable SHA-256 `28afce84a36cc177f9781a5ac1f2d3552f437bd80be577504e545e4661124878`. The default is `--precision nvfp4 --mode fast --chunk 13 --tile 768 --seed 42`. Fast mode uses bilinear chroma reconstruction and spatial F(6,3) Winograd on the larger feature maps with FP32 accumulation. `--mode reference` uses F(4,3) with the original FP32 reduction order and three temporal taps. Kernel selection uses execution mode, precision, tensor shape and stream metadata. The earlier fast arithmetic candidate, which still used the original bicubic chroma filter, took 135.7 s on shot_001.

| Input | Original native NVFP4 | Current default | Native reference mode | Device-wide peak MiB, default |
|---|---:|---:|---:|---:|
| 001 | 166.6 s | 135.3 s | 149.5 s | 14,697 |
| 012 | 184.9 s | 135.7 s | 145.6 s | 14,921 |
| 013 | 176.1 s | 132.4 s | 145.7 s | 14,921 |
| 025 | 197.7 s | 132.1 s | 145.6 s | 14,921 |
| street | 173.7 s | 136.0 s | 144.9 s | 14,921 |
| stress | 17.7 s | 14.8 s | 15.1 s | 14,761 |

Fast mode matches the PyAV bilinear YUV-to-RGB chroma reconstruction used by ComfyUI LoadVideo. The original native input stage used bicubic reconstruction. On the stress clip, that difference produced up to 11.07 RGB8 RMS error on fine colored lines. The corrected input stage stays within 0.12 RGB8 RMS and two RGB8 levels of the PyAV/Pillow output on all 13 frames. An independent metadata test exercised all six signaled H.264 chroma locations on the same coded picture and measured 0.10–0.11 RMS on each. Reference mode retains the original chroma filtering along with the original VAE reduction order.

The project shots and the street sample each contain 141 frames. Project shots 012, 013 and 025 were listed before evaluation. The 10 fps street clip uses independent pedestrian footage. The 13-frame stress clip contains sharp cuts, flat fields, fine moving patterns and seeded noise. Reproduce it with `python tests/stress_clip.py stress.mp4`. Each row is a single cold process on a shared WSL display GPU. A tuning run spent 22.7 s in LAB + NVENC, illustrating the variability of the final transfer and encoding phase. [OpenCV street source](https://github.com/opencv/opencv/blob/92dfc19284b49d6f52556e372b7b7cc60511f1eb/samples/data/vtest.avi)

### Quality across inputs

For each input, both native outputs were scored against the same ComfyUI INT8 reference MP4. The worst frame columns are the minimum of the new-minus-original score for each individual frame. The last column directly compares the two native encodes. It measures a different quantity from the change in their scores against a third reference. Source PTS, frame count and AAC packet payload/timestamps were also checked.

| Input | SSIM, default / original FP4 | Luma PSNR, default | Worst frame ΔSSIM | Worst frame ΔPSNR | Worst increase in temporal MAE | Direct default vs original SSIM |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 0.967966 / 0.967717 | 38.70 dB | -0.000985 | -0.218 dB | +0.021 | 0.972435 |
| 012 | 0.965349 / 0.965094 | 37.91 dB | -0.000799 | -0.288 dB | +0.039 | 0.969352 |
| 013 | 0.968266 / 0.968306 | 37.73 dB | -0.001191 | -0.387 dB | +0.048 | 0.972425 |
| 025 | 0.969549 / 0.969086 | 37.61 dB | -0.000623 | -0.278 dB | +0.028 | 0.973182 |
| street | 0.975898 / 0.975549 | 40.97 dB | -0.000301 | -0.158 dB | +0.044 | 0.978613 |
| stress | 0.816424 / 0.739048 | 23.20 dB | -0.018677 | -1.479 dB | +1.530 | 0.771710 |

Temporal MAE is measured in 8-bit luma levels on differences between consecutive error frames. The exact-reference VAE reproduced the earlier native NVFP4 MP4 byte-for-byte for all six inputs, including every decoded Y, U and V plane. The rebuilt CLI passed `--mode reference` and `--exact-pixels-against` on the stress input. The earlier optimized INT8 run, with bicubic input chroma, processed the five long clips in 145.4–148.0 s and was closer to the ComfyUI INT8 reference on those clips. It had three SSIM, four luma MSE and three temporal regressions against original native FP4 on stress.

#### External ComfyUI NVFP4 comparison

In a second control, only the archived ComfyUI UNETLoader checkpoint changed from INT8 to NVFP4. Both the native and ComfyUI NVFP4 outputs were scored against the same ComfyUI INT8 render. The native execution and encoding backends differ from ComfyUI.

| Input | Native fast FP4 SSIM | ComfyUI FP4 SSIM | Mean ΔSSIM | Worst frame ΔSSIM | Worst frame ΔPSNR | Direct native vs ComfyUI FP4 SSIM |
|---|---:|---:|---:|---:|---:|---:|
| 001 | 0.967966 | 0.967922 | +0.000044 | -0.004860 | -0.564 dB | 0.969509 |
| stress | 0.816424 | 0.826744 | -0.010320 | -0.034306 | -3.077 dB | 0.898253 |

The external stress difference limits the quality claim for arbitrary inputs. Agreement with the earlier native FP4 backend and agreement with ComfyUI FP4 are reported separately.

### Hardware throughput

Physical-GPU NVML GPM counters were sampled from Windows at roughly 350 ms intervals, excluding samples that cross CUDA-synchronized phase boundaries. Tensor activity measures time spent issuing tensor math. DRAM utilization measures bandwidth relative to the theoretical maximum. [NVML metric definitions](https://docs.nvidia.com/deploy/nvml-api/latest/api/group__nvmlGpmEnums.html)

| Default stage, shot_001 | Seconds | Busy SMs | Tensor activity | DRAM bandwidth | SM clock | Power |
|---|---:|---:|---:|---:|---:|---:|
| VAE encode | 33.67 | 85.9% | 19.3% | 54.7% | 2853 MHz | 314 W |
| DiT + merge | 26.48 | 92.5% | 41.2% | 46.4% | 2797 MHz | 345 W |
| VAE decode | 72.11 | 88.2% | 20.9% | 63.2% | 2828 MHz | 329 W |

NVDEC + resize took 1.12 s, and LAB + NVENC took 1.42 s. On the earlier native engine, reducing available SMs from 84 to 48 at the same copy throughput slowed VAE decode by 40% and DiT by 50%. A separate concurrent-copy experiment at fixed SM count slowed decode by 36% and DiT by 29%.

#### NVFP4 projection throughput

The raw GEMM control uses production dimensions, real checkpoint weights and nonconstant packed activations. Six to seven cuBLASLt candidates per shape were exercised in forward and reverse order. The reported rate is the original heuristic with no split-K accumulation change. Peak percentages scale the published dense rate of 900.4 FP4 TFLOP/s at 2617 MHz by the measured SM clock. NVIDIA’s 1801 AI TOPS figure uses 2:4 sparsity. [NVIDIA Blackwell GPU Architecture, Appendix B](https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf#page=50)

| Video projection / rows | Raw GEMM | Clock-scaled dense peak fraction |
|---|---:|---:|
| attn.proj_qkv.vid/64512 | 771.4 TFLOP/s | 80.9% |
| attn.proj_out.vid/64512 | 760.5 TFLOP/s | 78.0% |
| mlp.vid.proj_in/8192 | 761.4 TFLOP/s | 78.1% |
| mlp.vid.proj_out/8192 | 801.0 TFLOP/s | 82.4% |
| mlp.vid.proj_out/7168 | 814.0 TFLOP/s | 83.7% |

On the 7168-row MLP tail, an alternative reached 881.7 TFLOP/s and changed 18 BF16 outputs on the test operands. Complete 8192-row projections delivered 609, 460, 627, 448 effective TOPS for QKV, attention output, MLP input and MLP output respectively. These include activation packing, BF16 output and GELU on MLP output. Reproduce these measurements with `build/bench_nvfp4_gemm` and `build/bench_roofline`.

Nsight Systems traced one warm four-latent-frame forward. NVFP4 packing and global-maximum kernels took 446.6 ms before the final DiT changes and 230.2 ms afterwards. The release classifies exact E2M1 midpoints, computes row maxima inside RMS modulation and evaluates BF16 GELU while packing the MLP activation. `build/validate_fp4` checked every finite BF16 input code, all finite nonnegative E4M3 block scale codes, representative BF16 tensor scales, the GELU monotonicity used by the fast reduction and four complete projection inputs with zero mismatches.

#### FP4 VAE operand experiment

A numerical diagnostic also rounded the weights, activations or both at the large-map VAE Winograd GEMMs to E2M1 with per-16 E4M3 block scales and a per-plane global scale. It dequantized the operands and kept the original FP32 accumulation to isolate representation error. The remaining VAE layers used the release implementation. The nine-frame fixture uses actual checkpoint weights and covers the causal head and two continuing slices. This diagnostic measures accuracy only. The production VAE retains FP16 operands.

| VAE Winograd operands | Worst encode relative RMS | Worst decode relative RMS |
|---|---:|---:|
| FP16 / FP16 | 0.29% | 1.45% |
| FP4 weights / FP16 activations | 32.51% | 71.88% |
| FP16 weights / FP4 activations | 40.69% | 77.06% |
| FP4 weights / FP4 activations | 48.88% | 81.47% |

#### What 10 seconds would require

At 141 frames and default temporal overlap, DiT executes 17 four-latent windows with 96×168 video tokens per latent frame. Four video projections per block require `2 × 17 × 4 × 96 × 168 × 36 × (3 + 1 + 4 + 4) × 3072²` = **8.9422 POp**. The fast VAE adds **4.2434 PFLOP** in spatial Winograd GEMMs and the reference VAE adds **5.3718 PFLOP**. The count for F(4,3) reproduces the shapes and launch counts in the full native trace.

Even at the maximum reported 3090 MHz throughout, the default schedule needs at least **31.9 s for these VAE GEMMs plus 8.4 s for the NVFP4 projections**, or **40.3 s combined**. Reference VAE mode has a combined lower bound of **48.8 s**. These counts omit attention, normalization, transforms, transfers and video I/O. The bounds describe the specified contraction algorithms on this GPU. Use `python tests/count_contractions.py --mode fast --precision nvfp4 --sm-mhz 3090` to reproduce the default estimate.

### Validation and earlier results

The C++23 release uses nvcc 13.3, Clang 21, cuDNN 9.29, CUTLASS 4.9.0 and FFmpeg 9.1. The final rebuild (SHA-256 `50832545437f7dee9276053980d939213534077f417c3a08455969966d8a59bd`) included the updated CLI help and reproduced the measured stress MP4 byte-for-byte. All three model files matched the checksums in `models.sha256`. The QKV fixture matches the reference to better than 1e-6. The full NVFP4 latent still differs from its same-precision ComfyUI fixture by approximately 0.27 relative RMS, above the 0.12 test limit. INT8 passed at 0.042592. A six-frame VFR input preserved both nonuniform intervals.

#### Original native release

##### Workload and measurement

The input is the 141-frame `shot_001` H.264/AAC MP4, 1344×768 at 24 fps. The expected output is 2688×1536, 5.875 seconds. The archived ComfyUI standard 7B INT8 ConvRot render provides the reference for all quality scores. Each native run uses a fresh CLI process, seed 42, a 768-pixel VAE tile, 64-pixel spatial overlap, and LAB color transfer.

The three configurations below ran sequentially on the same WSL2 RTX 5080 and the same executable (SHA-256 `a5feda26e14fac7bd2efdd4628f6837ede390bfab8b7a79691b26b2cdde20110`). Wall time includes loading weights, video I/O, inference, finalization and process exit. GPU-wide memory was sampled approximately every 250 ms. The initial device reading was about 1,352 MiB. The stage timers synchronize CUDA at phase boundaries.

| DiT | Pixel frames per chunk | Wall time | VAE encode | DiT + merge | VAE decode | Peak device memory | SSIM | Luma PSNR | Temporal luma MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| INT8 ConvRot | 13 | 188.4 s | 41.1 s | 52.3 s | 90.5 s | 14,702 MiB | 0.9838 | 43.97 dB | 1.256 |
| NVFP4 | 13 | 166.6 s | 41.1 s | 32.1 s | 90.8 s | 14,706 MiB | 0.9677 | 38.65 dB | 1.819 |
| INT8 ConvRot | 21 | 177.1 s | 41.1 s | 42.5 s | 89.9 s | 14,699 MiB | 0.9520 | 36.08 dB | 2.368 |

INT8 with 13 pixel frames per chunk is the production default. It most closely reproduced the accepted reference. NVFP4 saved 20.2 seconds in the DiT stage. Increasing the INT8 chunk size changed temporal context and produced the largest frame-to-frame residual. All three outputs preserved video PTS and AAC packet payload. Quality comparisons include the effects of the video encoder. Temporal MAE is the mean absolute first difference of the native-minus-reference luma residual, measured in 8-bit luma levels.

##### Fresh ComfyUI replay

A fresh Windows ComfyUI process on the same GPU executed the workflow embedded in the archived output. Startup took **9.18 s**, the prompt took **365.07 s**, and the total was **374.26 s**. Input staging preceded the timer for ComfyUI. The native INT8 CLI opens its input and writes the MP4 within its **188.4 s** wall time. This is **1.99×** against the cold ComfyUI process or **1.94×** against prompt time alone. Both processes used the OS file cache. The fresh and archived ComfyUI outputs had identical decoded luma and SSIM 1.0. Native H.264 uses NVENC P5/QP 16, producing a 42.1 MiB file versus roughly 20 MiB from ComfyUI.

A final rebuild using the default CLI arguments completed the same shot in **185.1 s** wall time (executable SHA-256 `4f8b3067857adc55e8768273c46ebbb85a8a2e0aa7ce85fa9b12a3ac2d8acd8b`). It reached 14,785 MiB total device memory and reproduced the INT8 quality scores in the table against the fresh replay. VAE decode accounted for 89.8 s. This final run was **2.02×** faster than the full fresh ComfyUI process and **1.97×** faster than its prompt alone.

##### Kernel measurements and validation

- The initial native full-shot run took 394.5 s including process exit. The VAE decoder took 249.9 s. Nsight Systems attributed 70% of the initial 768-pixel tile GPU kernel time to cuDNN implicit-GEMM convolution.
- Spatial Winograd convolution, direct reads of the temporal halo and FP32 GEMM accumulation reduced full-shot VAE decode to approximately 90 s. The inverse transform retains FP32 intermediates on deep low-resolution layers.
- FP16 GEMM accumulation improved tile time from approximately 0.34 s to 0.31 s for four decoded frames. It exceeded the VAE fixture's 2.5% relative-RMS limit and was excluded from the production path.
- The first full-resolution resized frame differed from the RGB8/Pillow reference by 0.107 RGB8 levels RMS and at most 2 levels. The nine-frame VAE fixture exercised both the first slice and continued causal history. Encode relative RMS was at most 0.24%, and decode at most 1.29%.
- Both native quantized QKV projections matched the ComfyUI projection fixture to better than 1e-6 relative RMS. The full 36-block test uses a real nine-frame crop, identical conditioning, and the same noise. The production INT8 path passed the 0.12 final-latent relative-RMS limit. NVFP4 remains an experimental comparison path. Its full latent differed from its same-precision ComfyUI reference by approximately 0.27 relative RMS.

A second ComfyUI NVFP4 run on the same crop and noise, using PyTorch efficient attention and disabling BF16 reduced-precision GEMM reduction, differed from the original ComfyUI NVFP4 latent by 0.269 relative RMS. This quantifies sensitivity to backend arithmetic on this crop. INT8 remains the selection for reference fidelity.

A six-frame, audio-free VFR input exercised final padding and trimming. All six input timestamps were reproduced, including the two nonuniform intervals.

##### Reproduction

Use `tests/benchmark.py` and `tests/compare_video.py` as described in the [README](README.md). Keep the same source, frame count, seed, VAE tiles and output codec settings when comparing DiT configurations. Keep other GPU jobs idle during timing.

A final experiment folded the identity residual add into the Winograd inverse transform. The old/new/new/old sequence of 768-pixel tile runs gave median warm times of 0.346 s and 0.347 s per four output frames, respectively. The separate residual add was retained.
