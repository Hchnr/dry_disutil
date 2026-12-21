// Vectorized aligned K loads with the original serial BF16 split-output update.
#include <cuda_runtime_api.h>
#include <cutlass/bfloat16.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

using BF = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Output = cutlass::epilogue::thread::LinearCombination<BF, 1, float, float>;

template<int TileM>
int launch(const BF* x, const BF* weights, BF* out, void* scratch,
           int rows, int width, int depth, int parts, cudaStream_t stream) {
  using Gemm = cutlass::gemm::device::Gemm<
      BF, Row, BF, Column, BF, Row, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<TileM, 128, 64>,
      cutlass::gemm::GemmShape<64, 64, 64>,
      cutlass::gemm::GemmShape<16, 8, 8>,
      Output, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
      2, 8, 8, true, cutlass::arch::OpMultiplyAdd>;
  typename Gemm::Arguments args(
      {rows, width, depth}, {x, Row(depth)}, {weights, Column(depth)},
      {out, Row(width)}, {out, Row(width)}, {1.f, 0.f}, parts);
  auto status = Gemm::can_implement(args);
  if (status != cutlass::Status::kSuccess) {
    return static_cast<int>(status);
  }
  Gemm op;
  status = op.initialize(args, scratch, stream);
  return static_cast<int>(status == cutlass::Status::kSuccess ? op(stream) : status);
}

extern "C" int segmented_projection(const void* x, const void* weights, void* out, void* scratch,
                                    int rows, int width, int depth, int parts, int tile_m,
                                    cudaStream_t stream) {
  const auto* input = static_cast<const BF*>(x);
  const auto* linear = static_cast<const BF*>(weights);
  auto* target = static_cast<BF*>(out);
  if (tile_m == 256) {
    return launch<256>(input, linear, target, scratch, rows, width, depth, parts, stream);
  }
  if (tile_m == 128) {
    return launch<128>(input, linear, target, scratch, rows, width, depth, parts, stream);
  }
  return -1;
}
