// CUTLASS EVT writes the final BF16 output directly from the integer accumulator.
#include "int8_gemm.cuh"
#include <cstdlib>
#include <stdexcept>
#include <string>
// CUTLASS 2.x visitors depend on the GEMM kernel definitions.
// clang-format off
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm_universal_adapter.h>
#include <cutlass/gemm/kernel/default_gemm_universal_with_visitor.h>
#include <cutlass/epilogue/threadblock/fusion/visitors.hpp>
// clang-format on
namespace {
using namespace cute;
namespace epi = cutlass::epilogue::threadblock;
using B = cutlass::bfloat16_t;
using RM = cutlass::layout::RowMajor;
using CM = cutlass::layout::ColumnMajor;
template <int M, int N, int K, int WarpM, int WarpN, int Stages>
bool scaled(const int8_t* x, const int8_t* w, const float* xs, const float* ws,
            const __nv_bfloat16* bias, __nv_bfloat16* out, int m, int n, int k) {
    using Block = cutlass::gemm::GemmShape<M, N, K>;
    using Warp = cutlass::gemm::GemmShape<WarpM, WarpN, K>;
    using Threads = epi::OutputTileThreadLayout<Block, Warp, B, 8, 1>;
    using ActivationScale = epi::VisitorColBroadcast<Threads, float, Stride<_1, _0, int32_t>>;
    using WeightScale = epi::VisitorRowBroadcast<Threads, float, Stride<_0, _1, int32_t>>;
    using Bias = epi::VisitorRowBroadcast<Threads, B, Stride<_0, _1, int32_t>>;
    using Mul = epi::VisitorCompute<cutlass::multiplies, float, float,
                                    cutlass::FloatRoundStyle::round_to_nearest>;
    using Fma = epi::VisitorCompute<cutlass::multiply_add, B, float,
                                    cutlass::FloatRoundStyle::round_to_nearest>;
    using AccScaled = epi::Sm80EVT<Mul, epi::VisitorAccFetch, ActivationScale>;
    using Value = epi::Sm80EVT<Fma, AccScaled, WeightScale, Bias>;
    using Store = epi::VisitorAuxStore<Threads, B, cutlass::FloatRoundStyle::round_to_nearest,
                                       Stride<int64_t, _1, int64_t>>;
    using Epilogue = epi::Sm80EVT<Store, Value>;
    using Kernel = typename cutlass::gemm::kernel::DefaultGemmWithVisitor<
        int8_t, RM, cutlass::ComplexTransform::kNone, 16, int8_t, CM, cutlass::ComplexTransform::kNone,
        16, B, RM, 8, int32_t, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80, Block, Warp,
        cutlass::gemm::GemmShape<16, 8, 32>, Epilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, Stages,
        cutlass::arch::OpMultiplyAddSaturate, 1>::GemmKernel;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<Kernel>;
    typename ActivationScale::Arguments xarg{xs, 0.f, {_1{}, _0{}, m}};
    typename WeightScale::Arguments warg{ws, 0.f, {_0{}, _1{}, n}};
    typename Bias::Arguments barg{reinterpret_cast<const B*>(bias), B(0), {_0{}, _1{}, n}};
    typename Epilogue::Arguments ep{{{{}, xarg, {}}, warg, barg, {}},
                                    {reinterpret_cast<B*>(out), {n, _1{}, int64_t(m) * n}}};
    typename Gemm::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm, {m, n, k}, 1, ep, x, w,
                                  nullptr, nullptr, int64_t(m) * k, int64_t(n) * k, 0, 0, k, k, 0, 0);
    Gemm kernel;
    if (kernel.can_implement(args) != cutlass::Status::kSuccess || kernel.get_workspace_size(args))
        return false;
    auto status = kernel(args);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("scaled INT8 GEMM: ") + cutlassGetStatusString(status));
    return true;
}
} // namespace
bool scaled_int8_gemm(const int8_t* x, const int8_t* w, const float* xs, const float* ws,
                      const __nv_bfloat16* bias, __nv_bfloat16* out, int m, int n, int k) {
    if (m < 256)
        return false;
    if (n == 3072 && k == 3072)
        return scaled<128, 128, 64, 64, 64, 4>(x, w, xs, ws, bias, out, m, n, k);
    return scaled<128, 256, 64, 64, 64, 3>(x, w, xs, ws, bias, out, m, n, k);
}
