// Stage independent K partitions without changing the native BF16 MMA shape.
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

template<int TileM, int TileN, int InstructionK, int Stages>
int launch(const BF* x, const BF* w, float* workspace, int m, int n, int pitch, int k,
           int parts, int segment, cudaStream_t stream) {
  using Epilogue = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
  using Base = cutlass::gemm::kernel::DefaultGemm<
      BF, Row, 8, BF, Column, 8, float, Row, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<TileM, TileN, 64>,
      cutlass::gemm::GemmShape<64, 64, 64>,
      cutlass::gemm::GemmShape<16, 8, InstructionK>,
      Epilogue, Swizzle, Stages, false, cutlass::arch::OpMultiplyAdd>;
  using Device = cutlass::gemm::kernel::GemmSplitKParallel<typename Base::Mma, typename Base::Epilogue, Swizzle>;
  const auto problem = cutlass::gemm::GemmCoord(m, n, k);
  const auto tiled = Swizzle().get_tiled_shape(problem, {TileM, TileN, 64}, parts);
  typename Device::Params params(problem, tiled,
      {const_cast<BF*>(x), Row(k)}, {const_cast<BF*>(w), Column(k)},
      {workspace, Row(pitch)}, {1.f, 0.f}, int64_t(m) * pitch);
  params.gemm_k_size = segment;
  constexpr int shared_bytes = sizeof(typename Device::SharedStorage);
  if (shared_bytes >= 48 * 1024) {
    auto status = cudaFuncSetAttribute(cutlass::Kernel<Device>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       shared_bytes);
    if (status != cudaSuccess) return static_cast<int>(status);
  }
  cutlass::Kernel<Device><<<Swizzle().get_grid_shape(tiled), Device::kThreadCount, shared_bytes, stream>>>(params);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int olmo3_slot_projection(const void* input, const void* weight, void* workspace,
                                     int m, int n, int pitch, int k, int parts, int segment,
                                     int tile_m, int tile_n, int instruction_k, cudaStream_t stream) {
  if (m < 1 || n < 1 || pitch < n || pitch % 8 || k % 64 || parts < 1 || segment % 64 ||
      (parts - 1) * segment >= k)
    return -1;
  auto* x = static_cast<const BF*>(input);
  auto* w = static_cast<const BF*>(weight);
  auto* work = static_cast<float*>(workspace);
  if (instruction_k == 8 && tile_m == 128 && tile_n == 128)
    return launch<128, 128, 8, 2>(x, w, work, m, n, pitch, k, parts, segment, stream);
  if (instruction_k == 8 && tile_m == 256 && tile_n == 128)
    return launch<256, 128, 8, 2>(x, w, work, m, n, pitch, k, parts, segment, stream);
  if (instruction_k == 16 && tile_m == 128 && tile_n == 128)
    return launch<128, 128, 16, 3>(x, w, work, m, n, pitch, k, parts, segment, stream);
  if (instruction_k == 16 && tile_m == 128 && tile_n == 256)
    return launch<128, 256, 16, 3>(x, w, work, m, n, pitch, k, parts, segment, stream);
  return -2;
}
