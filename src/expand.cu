// CUTLASS defines its own Tensor type; include its definitions first.
// clang-format off
#include <cutlass/gemm/device/gemm_universal.h>
#include "conv.cuh"
// clang-format on
namespace {
using H = cutlass::half_t;
using RM = cutlass::layout::RowMajor;
using CM = cutlass::layout::ColumnMajor;

// The logical GEMM is (h*w) by (2*2*ratio*c). Map each vector store
// directly into its temporal phase and its 2x2 spatial phase.
template <int Ratio, int C> struct UpsampleLayout {
    int pixels, width;
    CUTLASS_HOST_DEVICE UpsampleLayout(cutlass::PitchLinearCoord extent, int stride)
        : pixels(extent.strided()), width(stride) {}
    CUTLASS_HOST_DEVICE int64_t operator()(cutlass::PitchLinearCoord coord) const {
        int row = coord.strided(), col = coord.contiguous(), phase = col / C;
        int dy = phase / (2 * Ratio), dx = phase / Ratio % 2, dt = phase % Ratio;
        int64_t spatial = int64_t(row) * 2 + int64_t(row / width + dy) * 2 * width + dx;
        int64_t pixel = int64_t(dt) * 4 * pixels + spatial;
        return pixel * C + col % C;
    }
};
template <int R, int C> bool expand(const Tensor& x, const half* w, const half* bias, Tensor& out) {
    using E = cutlass::epilogue::thread::LinearCombination<
        H, 8, float, H, cutlass::epilogue::thread::ScaleType::NoBetaScaling>;
    using Op = cutlass::gemm::device::GemmUniversal<
        H, RM, H, CM, H, RM, float, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<128, 128, 32>, cutlass::gemm::GemmShape<64, 64, 32>,
        cutlass::gemm::GemmShape<16, 8, 16>, E,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<4>, 3, 8, 8,
        cutlass::arch::OpMultiplyAdd, cutlass::ComplexTransform::kNone,
        cutlass::ComplexTransform::kNone, false, false, false, UpsampleLayout<R, C>>;
    int m = x.h * x.w, n = C * 4 * R;
    // A zero leading dimension broadcasts the FP16 bias across pixels. The
    // output permutation receives the coarse image width via D's stride.
    typename Op::Arguments args(cutlass::gemm::GemmUniversalMode::kBatched, {m, n, C}, x.t,
                                {H(1), H(1)}, x.data(), w, bias, out.data(), int64_t(m) * C, 0, 0,
                                int64_t(m) * n, C, C, 0, x.w);
    Op op;
    if (op.can_implement(args) != cutlass::Status::kSuccess || op.get_workspace_size(args))
        return false;
    auto status = op(args);
    if (status != cutlass::Status::kSuccess)
        throw std::runtime_error(cutlassGetStatusString(status));
    return true;
}
} // namespace
bool shuffled_projection(const Tensor& x, const half* weights, const half* bias, int ratio, Tensor& y) {
    if (ratio == 1 && x.c == 256)
        return expand<1, 256>(x, weights, bias, y);
    if (ratio == 2 && x.c == 512)
        return expand<2, 512>(x, weights, bias, y);
    return false;
}
