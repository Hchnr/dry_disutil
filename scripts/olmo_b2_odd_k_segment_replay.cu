// Vectorize aligned input loads while preserving the observed serial BF16 split-K output.
#include <cuda_runtime_api.h>
#include <cutlass/bfloat16.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

using bf = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Output = cutlass::epilogue::thread::LinearCombination<bf, 1, float, float>;

template<int TileM>
int launch(const bf* x, const bf* weight, bf* out, void* workspace,
           int rows, int width, int parts, cudaStream_t stream) {
  using Gemm = cutlass::gemm::device::Gemm<
      bf, Row, bf, Column, bf, Row, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<TileM, 128, 64>,
      cutlass::gemm::GemmShape<64, 64, 64>,
      cutlass::gemm::GemmShape<16, 8, 8>,
      Output, cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>,
      2, 8, 8, true, cutlass::arch::OpMultiplyAdd>;
  typename Gemm::Arguments args(
      {rows, width, 4096}, {x, Row(4096)}, {weight, Column(4096)},
      {out, Row(width)}, {out, Row(width)}, {1.f, 0.f}, parts);
  auto status = Gemm::can_implement(args);
  if (status != cutlass::Status::kSuccess) {
    return static_cast<int>(status);
  }
  Gemm op;
  status = op.initialize(args, workspace, stream);
  return static_cast<int>(status == cutlass::Status::kSuccess ? op(stream) : status);
}

extern "C" int segmented_k(const void* x, const void* weight, void* out, void* workspace,
                            int width, int parts, int tile_m, cudaStream_t stream) {
  if (tile_m == 256) {
    return launch<256>(static_cast<const bf*>(x), static_cast<const bf*>(weight),
                       static_cast<bf*>(out), workspace, 2560, width, parts, stream);
  }
  if (tile_m == 128) {
    return launch<128>(static_cast<const bf*>(x), static_cast<const bf*>(weight),
                       static_cast<bf*>(out), workspace, 2560, width, parts, stream);
  }
  return -1;
}
