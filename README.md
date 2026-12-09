# SeedVR2 for RTX 5080

A C++23/CUDA video restoration CLI specialized for the standard SeedVR2-7B checkpoint and RTX 5080. It reads 1344×768 H.264 8-bit SDR video in FFmpeg `yuv420p` format and writes 2688×1536 H.264 MP4. It preserves video PTS and copies the first AAC stream when present. Output uses limited-range BT.709 YUV with the sRGB transfer characteristic.

## Build and run

The WSL2 preset uses Clang 21, nvcc 13.3, cuDNN 9.29, CMake, Ninja, yyjson and FFmpeg 9.1 development libraries. CMake downloads the pinned CUTLASS headers on first configuration.

```sh
cmake --preset rtx5080
cmake --build --preset rtx5080
./build/seedvr2 input.mp4 output.mp4
```

The default is `--precision nvfp4 --mode fast --chunk 13 --tile 768 --seed 42`. It uses the standard 7B NVFP4 checkpoint, PyAV-compatible chroma reconstruction and the faster spatial Winograd transform. Use `--mode reference` with NVFP4 to reproduce the original native NVFP4 pixels. `--precision int8` selects the 7B ConvRot checkpoint. Use a new output filename for each run. The program publishes it after the encoder and MP4 muxer finish successfully.

The default model directory is `./models`. Put the following files directly in that directory. The default loads the NVFP4 checkpoint. The INT8 option loads the ConvRot checkpoint.

```text
seedvr2_ema_vae_fp16.safetensors
seedvr2_7b_int8_convrot.safetensors
seedvr2_7b_nvfp4.safetensors
```

```sh
manifest="$(pwd)/models.sha256"
(cd ./models && sha256sum -c "$manifest")
./build/seedvr2 inspect ./models/seedvr2_7b_int8_convrot.safetensors
```

The release checks the tensor shapes, dtypes and quantization scheme before decoding. `--models DIR` selects another copy of the same architecture. [Comfy-Org weights](https://huggingface.co/Comfy-Org/SeedVR2)

## Runtime

1. NVDEC produces CUDA surfaces. In fast mode, CUDA applies bilinear chroma reconstruction at the H.264 sample location, converts to RGB8 and applies separable 2× Lanczos with an RGB8 intermediate, following ComfyUI's PyAV/Pillow input path. Reference mode uses the earlier native bicubic chroma filter.
2. The causal VAE splits space into overlapping tiles and carries per-layer history through time. Fast VAE mode uses spatial Winograd F(6×6, 3×3) for larger feature maps and F(4×4, 3×3) on smaller shapes. It folds the repeated first-frame taps and batches the sliding temporal windows of a Winograd convolution in one cuBLAS call. The inverse transform writes the rounded residual and partial GroupNorm moments for the next layer. GroupNorm writes the final two activated frames directly into the next slice’s causal history. Reference VAE mode uses F(4×4, 3×3), the original temporal tap order and the original FP32 GroupNorm reduction tree. Both modes accumulate Winograd GEMMs in FP32. The bulk fast decoder fuses a continuing 1×1 projection, FP16 bias and spatiotemporal pixel shuffle in a CUTLASS epilogue.
3. NaDiT applies the 36 multimodal transformer blocks, including fixed text conditioning, alternating window layouts, partial 3D RoPE and one-step Euler. INT8 uses a regular 256-element Hadamard transform and per-token activation scaling. The video GEMM epilogue writes scaled, biased BF16 output directly. NVFP4 uses native block-scaled Tensor Core GEMM, exact E2M1 activation packing and cached cuBLASLt plans. The normalization kernel also computes per-row maxima, and MLP activation packing applies BF16 GELU. Both paths use BF16 hidden states. Windows of equal length share attention launches.
4. The default DiT window spans 13 pixel frames, equivalent to four latent frames, with a two-latent-frame overlap. The engine merges these latents before decoding. It handles the first frame separately and crops final padding back to the input frame count.
5. CUDA performs wavelet reconstruction and per-frame LAB histogram matching. NVENC encodes H.264 with preset P5 and constant QP 16. FFmpeg muxes the original audio packets.

Fast VAE mode can process two consecutive latent frames together after the causal head. It uses four-pixel-frame slices at the high-resolution boundaries to limit live activations. The schedule considers tile area and available device memory when the VAE starts. The DiT window and its overlap are independent of this scheduling.

Encoder, DiT and decoder run in successive phases to share the 16 GB device. CUDA events protect two pinned staging slots during tile transfers. The implementation stages resized RGB8 frames in a temporary file. Decoded FP16 tiles use anonymous host memory when the clip fits the host-memory budget and file-backed scratch for larger clips. For the 141-frame workload, allow about 7 GB combined scratch in RAM and temporary storage. Runtime does not load Python, PyTorch or ComfyUI.

## Reproduce validation

The reference exporters use the reference ComfyUI installation's Python interpreter. Run the native checks in WSL. Pass paths in the operating system's own notation when the reference interpreter runs on Windows.

```sh
cmake --build build --target validate_resize validate_vae validate_dit validate_fp4 bench_vae bench_roofline bench_nvfp4_gemm
```

| Check | Generate the fixture | Native check |
|---|---|---|
| First resized frame | `python tests/reference_resize.py INPUT.mp4 resized.rgb` | `build/validate_resize INPUT.mp4 resized.rgb` |
| First, continuing and paired VAE slices, plus the upsampler permutation | `python tests/reference_vae.py COMFY_DIR VAE_FILE FIXTURES` | `build/validate_vae FIXTURES` |
| Nine-frame real crop | `python tests/reference_crop.py COMFY_DIR VAE_FILE INPUT.mp4 crop.f16` | Use the crop in the next row |
| Projection, block 0 and full 7B latent | `python tests/reference_dit.py COMFY_DIR DIT_FILE FIXTURES --latent crop.f16` | `build/validate_dit DIT_FILE FIXTURES` |

Pass `--all-frames` to both resize tools to check chroma reconstruction throughout a clip, including sharp patterns and cuts.

For an end-to-end run, the benchmarking helper records wall time and periodically samples the entire GPU's memory use. The comparison helper checks PTS and AAC payload/timestamps, then reports SSIM, luma PSNR and the mean absolute difference of consecutive luma residuals. These scores measure agreement with the specified reference encode.

```sh
python tests/benchmark.py nvfp4.log ./build/seedvr2 input.mp4 output.mp4
python tests/compare_video.py input.mp4 reference.mp4 output.mp4 --compare-against full-nvfp4.mp4
./build/seedvr2 input.mp4 reference-mode.mp4 --mode reference
python tests/compare_video.py input.mp4 reference.mp4 reference-mode.mp4 --exact-pixels-against full-nvfp4.mp4
```

`tests/benchmark_comfy.py` replays a saved prompt in an isolated local ComfyUI process. Its arguments are the ComfyUI directory, shared model directory, workflow JSON, input MP4 and new output MP4. The `prompt` tag of a reference MP4 contains the workflow. The helper reports process startup and prompt execution separately.

The model architecture and reference fixtures follow the [ByteDance SeedVR implementation](https://github.com/ByteDance-Seed/SeedVR) and the [ComfyUI SeedVR implementation](https://github.com/Comfy-Org/ComfyUI/tree/master/comfy/ldm/seedvr).

Run `build/bench_roofline` on an idle GPU to measure device copy bandwidth, FP16 Winograd GEMMs and the INT8 and NVFP4 projections including activation packing. `build/bench_nvfp4_gemm` times cuBLASLt candidates on the production video shapes and reports how many BF16 outputs differ from the default heuristic. `build/validate_fp4` checks midpoint rounding, BF16 GELU bounds and the fused projection against an explicitly materialized activation. Run `python tests/count_contractions.py --frames 141 --precision nvfp4 --mode fast --sm-mhz 3090` for the corresponding video projection and spatial Winograd operation counts. The comparison reports frame-level margins against the same ComfyUI reference, including the worst SSIM and luma PSNR margins. `--floor-against` enforces a zero-loss threshold. `--exact-pixels-against` compares SHA-256 over decoded Y, U and V bytes.

Full-shot A/B results, hardware counters, per-frame checks and the selected production settings are in the [RTX 5080 benchmark](BENCHMARK.md).
