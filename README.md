# SeedVR2 for RTX 5080

A C++23/CUDA video restoration CLI specialized for the standard SeedVR2-7B checkpoint and RTX 5080. It reads H.264 8-bit SDR video in FFmpeg `yuv420p` format at the input stream’s resolution and writes a scaled H.264 MP4. It preserves video PTS and copies the selected AAC stream when present. Output uses limited-range BT.709 YUV with the sRGB transfer characteristic.

## Run the prebuilt CLI

The [v0.1.0 release](https://github.com/g199209/SeedVR2-RTX5080/releases/tag/v0.1.0) includes a Linux x86_64 binary for the RTX 5080 (SM 12.0), tested on Ubuntu 24.04 under WSL2. Run the following commands in Bash inside Ubuntu. The binary uses CUDA and FFmpeg shared libraries. Model files are downloaded separately.

### 1. Set up the NVIDIA runtime

On WSL2, install a CUDA 13.3-capable NVIDIA driver on **Windows**. Run `nvidia-smi` inside Ubuntu and confirm that it lists your RTX 5080. Install the Ubuntu 24.04 runtime packages below once. These packages supply CUDA Runtime 13.3, cuBLAS/cuBLASLt 13 and cuDNN 9 for CUDA 13. The tested cuDNN version is 9.29. [NVIDIA WSL setup](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl xz-utils
curl -fL --retry 3 -o cuda-keyring.deb \
  https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring.deb
sudo apt-get update
sudo apt-get install -y cuda-cudart-13-3 libcublas-13-3 libcudnn9-cuda-13
```

### 2. Download and extract the release

```bash
release=https://github.com/g199209/SeedVR2-RTX5080/releases/download/v0.1.0
package=seedvr2-v0.1.0-ubuntu24.04-x86_64-sm120
curl -fL --retry 3 -O "$release/$package.tar.gz"
curl -fL --retry 3 -O "$release/SHA256SUMS"
sha256sum --check --ignore-missing SHA256SUMS && tar -xzf "$package.tar.gz"
cd "$package"
```

The CLI uses FFmpeg 9.1 **shared** libraries (`libavformat.so.63`, `libavcodec.so.63`, `libavutil.so.61`) with `h264_cuvid` and `h264_nvenc`. If those libraries are already on the system loader path, continue to step 3. Otherwise extract this Linux build into the package's `ffmpeg/` directory. The binary automatically looks in `ffmpeg/lib`. [FFmpeg shared builds](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases)

```bash
curl -fL --retry 3 -o ffmpeg.tar.xz \
  https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/latest/ffmpeg-n9.1-latest-linux64-gpl-shared-9.1.tar.xz
mkdir -p ffmpeg
tar -xJf ffmpeg.tar.xz --strip-components=1 -C ffmpeg
./bin/seedvr2 --help
```

### 3. Download the two default weights and restore a video

Run from the extracted package directory. The VAE and standard 7B NVFP4 checkpoint total about **4.9 GiB**. If you already have both files, skip the download and pass their directory with `--models DIR`. [Model files](https://huggingface.co/Comfy-Org/SeedVR2/tree/a31b4bb015e3c4c5e0f518cfbe071c808e3929ce)

```bash
weights=https://huggingface.co/Comfy-Org/SeedVR2/resolve/a31b4bb015e3c4c5e0f518cfbe071c808e3929ce
mkdir -p models
curl -fL --retry 3 -C - -o models/seedvr2_ema_vae_fp16.safetensors \
  "$weights/vae/seedvr2_ema_vae_fp16.safetensors"
curl -fL --retry 3 -C - -o models/seedvr2_7b_nvfp4.safetensors \
  "$weights/diffusion_models/seedvr2_7b_nvfp4.safetensors"
grep -E '(_nvfp4|_vae_fp16)\.safetensors$' models.sha256 | (cd models && sha256sum --check -)
```

Replace `input.mp4` with your H.264 8-bit SDR video and choose a new output path. This example restores at 2×. For a fractional scale, use e.g. `--scale 1.5`.

```bash
./bin/seedvr2 input.mp4 output.mp4 --scale 2
```

If the loader reports a missing library, `ldd ./bin/seedvr2` shows the unresolved name. For the default NVFP4 mode, check the NVIDIA driver (including NVML, NVDEC and NVENC), CUDA Runtime/cuBLAS, cuDNN, and the FFmpeg shared libraries above.

## Build from source

The WSL2 preset uses Clang 21, nvcc 13.3, cuDNN 9.29, NVML, CMake, Ninja, yyjson and FFmpeg 9.1 development libraries with NVDEC and NVENC support. CMake downloads the pinned CUTLASS headers on first configuration.

```sh
cmake --preset rtx5080
cmake --build --preset rtx5080
./build/seedvr2 input.mp4 output.mp4 --scale 1.5
```

The `rtx5080-release` configure and build presets produce the binary used in the release layout. Place that executable in `bin/` beside the package's optional `ffmpeg/` directory.

`--scale` accepts a finite number from **1.0 to 4.0** inclusive, default **2.0**. Each scaled picture dimension rounds to the nearest even pixel, with ties rounded up. The model and encoder then use dimensions rounded **up to multiples of 16**. The resized RGB picture extends its right and bottom edge pixels into that alignment area. The complete aligned frame goes through restoration, color transfer and encoding. For example, 962×542 at 1.5× gives a 1444×814 picture in a **1456×816** output. At 1× the engine restores at the input size with the same alignment rule.

The default is `--precision nvfp4 --mode fast --chunk 13 --tile 768 --seed 42`. It uses the standard 7B NVFP4 checkpoint, PyAV-compatible chroma reconstruction and the faster spatial Winograd transform. Use `--mode reference` with NVFP4 for the original native chroma filter and VAE arithmetic. `--precision int8` selects the 7B ConvRot checkpoint. Use a new output filename for each run. The program publishes it after the encoder and MP4 muxer finish successfully.

The CLI and native tools look for models in `./models` relative to the working directory. Set `SEEDVR2_MODEL_DIR` to use a shared model directory. For an individual inference run, `--models DIR` takes precedence. Put the following files directly in the selected directory. The default loads the NVFP4 checkpoint. The INT8 option loads the ConvRot checkpoint.

```text
seedvr2_ema_vae_fp16.safetensors
seedvr2_7b_int8_convrot.safetensors
seedvr2_7b_nvfp4.safetensors
```

```sh
model_dir="${SEEDVR2_MODEL_DIR:-./models}"
manifest="$(pwd)/models.sha256"
(cd "$model_dir" && sha256sum -c "$manifest")
./build/seedvr2 inspect "$model_dir/seedvr2_7b_int8_convrot.safetensors"
```

The release checks the tensor shapes, dtypes and quantization scheme before decoding. [Comfy-Org weights](https://huggingface.co/Comfy-Org/SeedVR2)

## Runtime

1. NVDEC produces CUDA surfaces. In fast mode, CUDA applies bilinear chroma reconstruction at the H.264 sample location, converts to RGB8 and applies separable Lanczos at the requested scale with an RGB8 intermediate, following ComfyUI's PyAV/Pillow input path. Reference mode uses the earlier native bicubic chroma filter.
2. The causal VAE splits space into overlapping tiles and carries per-layer history through each temporal segment. Fast VAE mode uses spatial Winograd F(6×6, 3×3) for larger feature maps and F(4×4, 3×3) on smaller shapes. It folds the repeated first-frame taps and batches the sliding temporal windows of a Winograd convolution in one cuBLAS call. The inverse transform writes the rounded residual and partial GroupNorm moments for the next layer. GroupNorm writes the final two activated frames directly into the next slice’s causal history. Reference VAE mode uses F(4×4, 3×3), the original temporal tap order and the original FP32 GroupNorm reduction tree. Both modes accumulate Winograd GEMMs in FP32. The bulk fast decoder fuses a continuing 1×1 projection, FP16 bias and spatiotemporal pixel shuffle in a CUTLASS epilogue.
3. NaDiT applies the 36 multimodal transformer blocks, including fixed text conditioning, alternating window layouts, partial 3D RoPE and one-step Euler. INT8 uses a regular 256-element Hadamard transform and per-token activation scaling. The video GEMM epilogue writes scaled, biased BF16 output directly. NVFP4 uses native block-scaled Tensor Core GEMM, exact E2M1 activation packing and cached cuBLASLt plans. The normalization kernel also computes per-row maxima, and MLP activation packing applies BF16 GELU. Both paths use BF16 hidden states. Windows of equal length share attention launches.
4. The default DiT window spans 13 pixel frames, equivalent to four latent frames, with a two-latent-frame overlap. The engine merges these latents before decoding. It handles the first frame separately and emits exactly the input frame count.
5. CUDA performs wavelet reconstruction and per-frame LAB histogram matching. NVENC encodes H.264 with preset P5 and constant QP 16. FFmpeg muxes the original audio packets.

### Long videos and memory budgets

The engine reads its input once and keeps one decoder, encoder and MP4 muxer open for the full video. Each segment runs VAE encode, all 36 DiT blocks, VAE decode and color transfer. Completed frames go directly to the encoder with their source timing. The AAC stream is copied during demux. A streamable MP4 such as a faststart input can also be supplied on stdin.

```sh
./build/seedvr2 - output.mp4 < input-faststart.mp4
./build/seedvr2 input.mp4 shorter-segments.mp4 --segment-frames 104
```

- **Host memory.** The CLI budgets 16 GiB for whole-process peak RSS. It assigns up to 8 GiB to resized RGB8 frames and decoded FP16 tiles together. At the 1344×768 → 2688×1536 benchmark geometry and default tile size each input frame needs 41,140,224 bytes for those buffers. At every segment boundary it accounts for current RSS, the two checkpoint mappings and a further 1 GiB for transfers and libraries. The automatic length is a multiple of the DiT temporal stride whenever it fits. This places the start of each segment on the original temporal grid and uses the regular padding and cropping at its end. With the default NVFP4 settings the stride is eight pixel frames. The full allowance at the benchmark geometry gives **208 frames**. Segment capacity is recalculated for the actual aligned output and tile overlap. `--segment-frames N` requests that length when it fits. A multiple of eight preserves the default window phase. The last segment uses the actual remaining frames.
- **Device memory.** The budget is **14 GiB of device-wide NVML memory.used**, including the desktop. After opening the video and compute contexts the CLI sets a physical size limit on a private CUDA memory pool for each segment. It reserves 768 MiB for allocations outside that pool. VAE temporal batches and DiT resident weights use the available allowance. The fast VAE can slice its high-resolution tail down to two pixel frames, and an allocation failure first reclaims completed CUDA allocations. If a smaller schedule is needed, VAE decode resumes at the active spatial tile. The compact VAE keeps original FP16 weights and transforms one convolution filter at a time. The runtime checks device-wide occupancy during inference and stops if another GPU job consumes its remaining headroom.
- **Storage and boundaries.** Large frame and model buffers are bounded by the segment size. The engine writes only the output MP4, under a temporary name until publication. Normal MP4 tables grow with the packet count. Each segment starts with fresh VAE history and its own DiT windows. There is zero extra cross-segment overlap or replay. The DiT windows *within* each segment retain their original overlap. This has the same temporal-context tradeoff as processing independent clips, and the output can differ across a segment boundary.

## Reproduce validation

The reference exporters use the reference ComfyUI installation's Python interpreter. Run the native checks in WSL. Pass paths in the operating system's own notation when the reference interpreter runs on Windows.

```sh
cmake --build build --target validate_resize validate_vae validate_dit validate_fp4 validate_budget bench_vae bench_roofline bench_nvfp4_gemm
./build/validate_budget
```

| Check | Generate the fixture | Native check |
|---|---|---|
| First resized frame | `python tests/reference_resize.py INPUT.mp4 resized.rgb` | `build/validate_resize INPUT.mp4 resized.rgb` |
| First, continuing and paired VAE slices, plus the upsampler permutation | `python tests/reference_vae.py COMFY_DIR VAE_FILE FIXTURES` | `build/validate_vae FIXTURES` |
| Nine-frame real crop | `python tests/reference_crop.py COMFY_DIR VAE_FILE INPUT.mp4 crop.f16` | Use the crop in the next row |
| Projection, block 0 and full 7B latent | `python tests/reference_dit.py COMFY_DIR DIT_FILE FIXTURES --latent crop.f16` | `build/validate_dit DIT_FILE FIXTURES` |

Pass the same `--scale N` to both resize tools and to `tests/compare_video.py` when validating a custom scale. Pass `--all-frames` to both resize tools to check chroma reconstruction throughout a clip, including sharp patterns and cuts.

For an end-to-end run, the benchmarking helper records wall time, peak process RSS from Linux wait4, and device-wide NVML memory.used sampled every 50 ms on GPU 0. The comparison helper checks PTS and AAC payload/timestamps, then reports SSIM, luma PSNR and the mean absolute difference of consecutive luma residuals. These scores measure agreement with the specified reference encode.

```sh
python3 tests/benchmark.py --check-budgets nvfp4.log ./build/seedvr2 input.mp4 output.mp4
python3 tests/compare_video.py input.mp4 output.mp4
python tests/compare_video.py input.mp4 reference.mp4 output.mp4 --compare-against full-nvfp4.mp4
./build/seedvr2 input.mp4 reference-mode.mp4 --mode reference
python tests/compare_video.py input.mp4 reference.mp4 reference-mode.mp4 --exact-pixels-against full-nvfp4.mp4
```

`tests/benchmark_comfy.py` replays a saved prompt in an isolated local ComfyUI process. Its arguments are the ComfyUI directory, shared model directory, workflow JSON, input MP4 and new output MP4. The `prompt` tag of a reference MP4 contains the workflow. The helper reports process startup and prompt execution separately.

The model architecture and reference fixtures follow the [ByteDance SeedVR implementation](https://github.com/ByteDance-Seed/SeedVR) and the [ComfyUI SeedVR implementation](https://github.com/Comfy-Org/ComfyUI/tree/master/comfy/ldm/seedvr).

Run `build/bench_roofline` on an idle GPU to measure device copy bandwidth, FP16 Winograd GEMMs and the INT8 and NVFP4 projections including activation packing. `build/bench_nvfp4_gemm` times cuBLASLt candidates on the production video shapes and reports how many BF16 outputs differ from the default heuristic. `build/validate_fp4` checks midpoint rounding, BF16 GELU bounds and the fused projection against an explicitly materialized activation. Run `python tests/count_contractions.py --frames 141 --precision nvfp4 --mode fast --sm-mhz 3090` for video projection and spatial Winograd operation counts at the original 2688×1536 benchmark geometry. The comparison reports frame-level margins against the same ComfyUI reference, including the worst SSIM and luma PSNR margins. `--floor-against` enforces a zero-loss threshold. `--exact-pixels-against` compares SHA-256 over decoded Y, U and V bytes.

Full-shot A/B results, hardware counters, per-frame checks and the selected production settings are in the [RTX 5080 benchmark](BENCHMARK.md).

## License

This project's source code is licensed under the GNU Affero General Public License version 3 only (`AGPL-3.0-only`). See [LICENSE](LICENSE). Model weights and third-party dependencies are covered by their respective licenses.
