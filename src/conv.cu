#include "conv.cuh"
#include <cutlass/conv/conv3d_problem_size.h>
#include <cutlass/conv/device/implicit_gemm_convolution.h>
#include <cutlass/conv/kernel/default_conv3d_fprop.h>
namespace {
using H = cutlass::half_t;
using L = cutlass::layout::TensorNDHWC;
template <int M, int N, class Acc>
bool run(const Tensor& x, const half* weight, const half* bias, Tensor& y, int kt, int ks, int st,
         int ss, int pad) {
    using Epilogue = cutlass::epilogue::thread::LinearCombination<H, 8, Acc, float>;
    using Kernel = typename cutlass::conv::kernel::DefaultConv3dFprop<
        H, L, H, L, H, L, Acc, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<M, N, 32>, cutlass::gemm::GemmShape<M / 2, N / 2, 32>,
        cutlass::gemm::GemmShape<16, 8, 16>, Epilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3, cutlass::arch::OpMultiplyAdd,
        cutlass::conv::IteratorAlgorithm::kOptimized>::Kernel;
    using Op = cutlass::conv::device::ImplicitGemmConvolution<Kernel>;
    cutlass::Tensor5DCoord a(1, x.t, x.h, x.w, x.c), b(y.c, kt, ks, ks, x.c), d(1, y.t, y.h, y.w, y.c);
    cutlass::conv::Conv3dProblemSize problem(a, b, cutlass::make_Coord(0, pad, pad),
                                             cutlass::make_Coord(st, ss, ss),
                                             cutlass::make_Coord(1, 1, 1), d);
    auto ptr = [](const half* p) { return reinterpret_cast<H*>(const_cast<half*>(p)); };
    typename Op::Arguments args(problem, {ptr(x.data()), L::packed(a)}, {ptr(weight), L::packed(b)},
                                {ptr(bias), L(0, 0, 0, 0)}, {ptr(y.data()), L::packed(d)}, {1.f, 1.f});
    Op op;
    if (op.can_implement(args) != cutlass::Status::kSuccess || op.get_workspace_size(args))
        return false;
    auto status = op(args);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(std::string("CUTLASS Conv3D: ") + cutlassGetStatusString(status));
    return true;
}
} // namespace
bool fast_conv(const Tensor& x, const half* weight, const half* bias, Tensor& y, int kt, int ks, int st,
               int ss, int pad) {
    if (ks != 3 || x.c % 8 || y.c % 8)
        return false;
    if (x.c >= 512 || y.rows() < 1024)
        return run<64, 64, float>(x, weight, bias, y, kt, ks, st, ss, pad);
    if (y.c >= 256)
        return run<128, 256, H>(x, weight, bias, y, kt, ks, st, ss, pad);
    return run<128, 128, H>(x, weight, bias, y, kt, ks, st, ss, pad);
}
