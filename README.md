# SeedVR2 for RTX 5080

A C++23/CUDA video restoration CLI specialized for the standard SeedVR2-7B checkpoint and RTX 5080. It reads 1344×768 H.264 8-bit 4:2:0 SDR video and writes 2688×1536 H.264 MP4. It preserves video PTS and copies the first AAC stream when present. Output uses limited-range BT.709 YUV with the sRGB transfer characteristic.

## Build and run

The WSL2 preset uses Clang 21, nvcc 13.3, cuDNN 9.29, CMake, Ninja, yyjson and FFmpeg 9.1 development libraries. CMake downloads the pinned CUTLASS headers on first configuration.

```sh
cmake --preset rtx5080
cmake --build --preset rtx5080
./build/seedvr2 input.mp4 output.mp4
```

The validated default is `--precision int8 --chunk 13 --tile 768 --seed 42`. Use a new output filename for each run. The program publishes it after the encoder and MP4 muxer finish successfully.

The default model directory is `./models`. Put the following files directly in that directory. The NVFP4 checkpoint is used by `--precision nvfp4`.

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

1. NVDEC produces CUDA surfaces. CUDA kernels reconstruct left-sited chroma, convert to RGB8 and apply separable 2× Lanczos with an RGB8 intermediate, matching the Pillow resize used by the reference.
2. The causal VAE splits space into overlapping tiles and carries per-layer history through time. Its spatial Winograd F(4×4, 3×3) convolution reads the causal halo directly. Transformed weights are cached. GEMM accumulates in FP32. CUTLASS and cuDNN handle the other filter shapes.
3. NaDiT applies the 36 multimodal transformer blocks, including fixed text conditioning, alternating window layouts, partial 3D RoPE and one-step Euler. INT8 uses a regular 256-element Hadamard transform and per-token activation scaling. NVFP4 uses native block-scaled Tensor Core GEMM. Both paths use BF16 hidden states. Windows of equal length share attention launches.
4. The default DiT window spans 13 pixel frames, equivalent to four latent frames, with a two-latent-frame overlap. The engine merges these latents before decoding. It handles the first frame separately and crops final padding back to the input frame count.
5. CUDA performs wavelet reconstruction and per-frame LAB histogram matching. NVENC encodes H.264 with preset P5 and constant QP 16. FFmpeg muxes the original audio packets.

Encoder, DiT and decoder run in successive phases to share the 16 GB device. The implementation stages resized RGB8 frames in a temporary file. Decoded FP16 tiles use anonymous host memory when the clip fits the host-memory budget and file-backed scratch for larger clips. For the 141-frame workload, allow about 7 GB combined scratch in RAM and temporary storage. Runtime does not load Python, PyTorch or ComfyUI.

## Reproduce validation

The reference exporters use the reference ComfyUI installation's Python interpreter. Run the native checks in WSL. Pass paths in the operating system's own notation when the reference interpreter runs on Windows.

```sh
cmake --build build --target validate_resize validate_vae validate_dit bench_vae
```

| Check | Generate the fixture | Native check |
|---|---|---|
| First resized frame | `python tests/reference_resize.py INPUT.mp4 resized.rgb` | `build/validate_resize INPUT.mp4 resized.rgb` |
| First and continuing VAE slices | `python tests/reference_vae.py COMFY_DIR VAE_FILE FIXTURES` | `build/validate_vae FIXTURES` |
| Nine-frame real crop | `python tests/reference_crop.py COMFY_DIR VAE_FILE INPUT.mp4 crop.f16` | Use the crop in the next row |
| Projection, block 0 and full 7B latent | `python tests/reference_dit.py COMFY_DIR DIT_FILE FIXTURES --latent crop.f16` | `build/validate_dit DIT_FILE FIXTURES` |

For an end-to-end run, the benchmarking helper records wall time and periodically samples the entire GPU's memory use. The comparison helper checks PTS and AAC payload/timestamps, then reports SSIM, luma PSNR and the mean absolute difference of consecutive luma residuals. These scores measure agreement with the specified reference encode.

```sh
python tests/benchmark.py int8.log ./build/seedvr2 input.mp4 output.mp4 --precision int8
python tests/compare_video.py input.mp4 reference.mp4 output.mp4
```

`tests/benchmark_comfy.py` replays a saved prompt in an isolated local ComfyUI process. Its arguments are the ComfyUI directory, shared model directory, workflow JSON, input MP4 and new output MP4. The `prompt` tag of a reference MP4 contains the workflow. The helper reports process startup and prompt execution separately.

The model architecture and reference fixtures follow the [ByteDance SeedVR implementation](https://github.com/ByteDance-Seed/SeedVR) and the [ComfyUI SeedVR implementation](https://github.com/Comfy-Org/ComfyUI/tree/master/comfy/ldm/seedvr).

Full-shot A/B results, layer checks and the selected production settings are in the [RTX 5080 benchmark](BENCHMARK.md).
