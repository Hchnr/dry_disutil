// Each CTA writes one independent K partition. Reduction is launched separately
// so the workspace type and the accumulation/rounding order can be audited.
#include <cuda_runtime_api.h>
#include <cutlass/bfloat16.h>
#include <cutlass/device_kernel.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/kernel/gemm_splitk_parallel.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

using BF = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;

template<typename Workspace, int TileM, int Store>
int launch(const BF* input, const BF* weight, Workspace* partial, int rows, int width,
           int depth, int parts, int segment, cudaStream_t stream) {
  using Epilogue = cutlass::epilogue::thread::LinearCombination<Workspace, Store, float, float>;
  using Tile = cutlass::gemm::GemmShape<TileM, 128, 64>;
  using Base = cutlass::gemm::kernel::DefaultGemm<
      BF, Row, 8, BF, Column, 8, Workspace, Row, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      Tile, cutlass::gemm::GemmShape<64, 64, 64>, cutlass::gemm::GemmShape<16, 8, 8>,
      Epilogue, Swizzle, 2, false, cutlass::arch::OpMultiplyAdd>;
  using Device = cutlass::gemm::kernel::GemmSplitKParallel<typename Base::Mma, typename Base::Epilogue, Swizzle>;
  auto problem = cutlass::gemm::GemmCoord(rows, width, depth);
  auto grid_tiles = Swizzle().get_tiled_shape(problem, {Tile::kM, Tile::kN, Tile::kK}, parts);
  typename Device::Params args(problem, grid_tiles,
      {const_cast<BF*>(input), Row(depth)}, {const_cast<BF*>(weight), Column(depth)},
      {partial, Row(width)}, {1.f, 0.f}, int64_t(rows) * width);
  args.gemm_k_size = segment;
  constexpr int smem = sizeof(typename Device::SharedStorage);
  if (smem >= 48 * 1024) {
    auto status = cudaFuncSetAttribute(cutlass::Kernel<Device>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    if (status != cudaSuccess) return static_cast<int>(status);
  }
  cutlass::Kernel<Device><<<Swizzle().get_grid_shape(grid_tiles), Device::kThreadCount, smem, stream>>>(args);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int parallel_split_projection(const void* x, const void* w, void* scratch,
                                          int rows, int width, int depth, int parts,
                                          int segment, int workspace_bf16, int packed, cudaStream_t stream) {
  const auto* input = static_cast<const BF*>(x);
  const auto* matrix = static_cast<const BF*>(w);
  if (segment <= 0 || segment % 8 || (parts - 1) * segment >= depth) return -1;
  if (workspace_bf16) {
    auto* partial = static_cast<BF*>(scratch);
    return packed ? launch<BF, 128, 8>(input, matrix, partial, rows, width, depth, parts, segment, stream)
                  : launch<BF, 128, 1>(input, matrix, partial, rows, width, depth, parts, segment, stream);
  }
  auto* partial = static_cast<float*>(scratch);
  return packed ? launch<float, 256, 4>(input, matrix, partial, rows, width, depth, parts, segment, stream)
                : launch<float, 256, 1>(input, matrix, partial, rows, width, depth, parts, segment, stream);
}
