#include "gpu.cuh"
#include <cstdio>
#include <vector>
// Use real weights with deterministic packed E2M1 operands and unit E4M3 block scales.
__global__ void fill_bytes(uint32_t* p, int n) {
    int i = blockIdx.x * 256 + threadIdx.x;
    if (i < n)
        p[i] = unsigned(i) * 2654435761u + 16909060u;
}
__global__ void mismatch(const Brain* a, const Brain* b, size_t n, unsigned* diff) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    unsigned bad = 0;
    for (; i < n; i += gridDim.x * 256)
        bad += __bfloat16_as_ushort(a[i]) != __bfloat16_as_ushort(b[i]);
    for (int j = 16; j; j /= 2)
        bad += __shfl_down_sync(0xffffffff, bad, j);
    if (threadIdx.x % 32 == 0)
        atomicAdd(diff, bad);
}
int main() try {
    Compute gpu;
    Weights file(std::filesystem::path(model_root) / fp4_name);
    DeviceWeights weights(file, true);
    // The 64512-row matrices cover four full latent frames. MLP projections
    // use 8192-row chunks and a 7168-row tail.
    for (auto [name, rows] : std::vector<std::pair<std::string, int>>{{"attn.proj_qkv.vid", 64512},
                                                                      {"attn.proj_out.vid", 64512},
                                                                      {"mlp.vid.proj_in", 8192},
                                                                      {"mlp.vid.proj_out", 8192},
                                                                      {"mlp.vid.proj_out", 7168}}) {
        std::string key = "blocks.0." + name;
        auto dims = file[key + ".weight"].shape;
        int n = dims[0], k = dims[1] * 2;
        Buffer x(size_t(rows) * k / 2), sx(size_t((rows + 127) / 128 * 128) * k / 16),
            out(size_t(rows) * n * 2), base(size_t(rows) * n * 2), sc(8);
        fill_bytes<<<grid(size_t(rows) * k / 8), 256>>>(x.as<uint32_t>(), size_t(rows) * k / 8);
        GPU(cudaMemsetAsync(sx.storage.get(), 0x38, size_t((rows + 127) / 128 * 128) * k / 16));
        auto w = weights.get(key + ".weight"), scale = weights.get(key + ".weight_scale");
        float constants[] = {.014f, 0.f};
        GPU(cudaMemcpy(sc.storage.get(), constants, 8, cudaMemcpyHostToDevice));
        cublasLtMatmulDesc_t op;
        GPU(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        auto attr = [&](auto tag, auto value) {
            GPU(cublasLtMatmulDescSetAttribute(op, tag, &value, sizeof(value)));
        };
        attr(CUBLASLT_MATMUL_DESC_POINTER_MODE, CUBLASLT_POINTER_MODE_DEVICE);
        attr(CUBLASLT_MATMUL_DESC_TRANSA, CUBLAS_OP_T);
        attr(CUBLASLT_MATMUL_DESC_A_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        attr(CUBLASLT_MATMUL_DESC_B_SCALE_MODE, CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
        attr(CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, scale.storage.get());
        attr(CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, sx.storage.get());
        if (file.contains(key + ".bias")) {
            attr(CUBLASLT_MATMUL_DESC_EPILOGUE, CUBLASLT_EPILOGUE_BIAS);
            attr(CUBLASLT_MATMUL_DESC_BIAS_POINTER, weights.get(key + ".bias").storage.get());
        }
        cublasLtMatrixLayout_t a, b, c;
        GPU(cublasLtMatrixLayoutCreate(&a, CUDA_R_4F_E2M1, k, n, k));
        GPU(cublasLtMatrixLayoutCreate(&b, CUDA_R_4F_E2M1, k, rows, k));
        GPU(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, rows, n));
        cublasLtMatmulPreference_t pref;
        GPU(cublasLtMatmulPreferenceCreate(&pref));
        GPU(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                                 &gpu.scratch, sizeof(gpu.scratch)));
        cublasLtMatmulHeuristicResult_t heur[32]{};
        int count = 0;
        GPU(cublasLtMatmulAlgoGetHeuristic(gpu.lt, op, a, b, c, c, pref, 32, heur, &count));
        if (!count)
            throw std::runtime_error("no NVFP4 heuristic for " + name);
        auto run = [&](int j, Buffer& y) {
            GPU(cublasLtMatmul(gpu.lt, op, sc.as<float>(), w.storage.get(), a, x.storage.get(), b,
                               sc.as<float>() + 1, y.storage.get(), c, y.storage.get(), c,
                               &heur[j].algo, gpu.work.storage.get(), gpu.scratch, 0));
        };
        run(0, base);
        cudaEvent_t t0, t1;
        GPU(cudaEventCreate(&t0));
        GPU(cudaEventCreate(&t1));
        Buffer err(4);
        for (int round = 0; round < 2; ++round)
            for (int z = 0; z < count; ++z) {
                int j = round ? count - z - 1 : z;
                run(j, out);
                GPU(cudaEventRecord(t0));
                for (int r = 0; r < 8; ++r)
                    run(j, out);
                GPU(cudaEventRecord(t1));
                GPU(cudaEventSynchronize(t1));
                float ms;
                GPU(cudaEventElapsedTime(&ms, t0, t1));
                ms /= 8;
                GPU(cudaMemsetAsync(err.storage.get(), 0, 4));
                mismatch<<<1024, 256>>>(base.as<Brain>(), out.as<Brain>(), size_t(rows) * n,
                                        err.as<unsigned>());
                unsigned diff;
                GPU(cudaMemcpy(&diff, err.storage.get(), 4, cudaMemcpyDeviceToHost));
                auto get = [&](auto field) {
                    int v = -1;
                    size_t got = 0;
                    GPU(cublasLtMatmulAlgoConfigGetAttribute(&heur[j].algo, field, &v, sizeof(v),
                                                             &got));
                    return v;
                };
                printf("%s rows%d algo%d id%d tile%d stages%d split%d time %.4f ms %.2f TOPS mismatch "
                       "%u\n",
                       name.c_str(), rows, j, get(CUBLASLT_ALGO_CONFIG_ID),
                       get(CUBLASLT_ALGO_CONFIG_TILE_ID), get(CUBLASLT_ALGO_CONFIG_STAGES_ID),
                       get(CUBLASLT_ALGO_CONFIG_SPLITK_NUM), ms, 2. * rows * n * k / (ms * 1.e9), diff);
                fflush(stdout);
            }
        cudaEventDestroy(t0);
        cudaEventDestroy(t1);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(c);
        cublasLtMatrixLayoutDestroy(b);
        cublasLtMatrixLayoutDestroy(a);
        cublasLtMatmulDescDestroy(op);
    }
} catch (const std::exception& e) {
    fprintf(stderr, "%s\n", e.what());
    return 1;
}
