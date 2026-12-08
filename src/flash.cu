#include "gpu.cuh"
#include "kernel_forward.h"
Tensor flash_attention(const Tensor& q, const Tensor& k, const Tensor& v, int batch) {
    using E = cutlass::bfloat16_t;
    using Kernel = AttentionKernel<E, cutlass::arch::Sm80, true, 64, 64, 128, false, false>;
    typename Kernel::Params p{};
    Tensor out(q.t, q.h, q.w, q.c);
    int length = q.rows() / batch;
    p.query_ptr = reinterpret_cast<E*>(q.data());
    p.key_ptr = reinterpret_cast<E*>(k.data());
    p.value_ptr = reinterpret_cast<E*>(v.data());
    p.output_ptr = reinterpret_cast<E*>(out.data());
    Buffer acc;
    if constexpr (Kernel::kNeedsOutputAccumulatorBuffer) {
        acc = Buffer(out.size() * sizeof(float));
        p.output_accum_ptr = acc.as<float>();
    }
    p.scale = 1.f / std::sqrt(128.f);
    p.num_heads = 24;
    p.num_batches = batch;
    p.head_dim = p.head_dim_value = 128;
    p.num_queries = p.num_keys = length;
    p.q_strideH = p.k_strideH = p.v_strideH = 128;
    p.q_strideM = p.k_strideM = p.v_strideM = p.o_strideM = 3072;
    p.q_strideB = p.k_strideB = p.v_strideB = size_t(length) * 3072;
    constexpr auto fn = attention_kernel_batched_impl<Kernel>;
    constexpr int smem = sizeof(typename Kernel::SharedStorage);
    static bool configured = [] {
        if constexpr (smem > 49152)
            GPU(cudaFuncSetAttribute(attention_kernel_batched_impl<Kernel>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
        return true;
    }();
    (void)configured;
    if (!Kernel::check_supported(p))
        throw std::runtime_error("unsupported attention layout");
    fn<<<p.getBlocksGrid(), p.getThreadsGrid(), smem>>>(p);
    GPU(cudaGetLastError());
    return out;
}
