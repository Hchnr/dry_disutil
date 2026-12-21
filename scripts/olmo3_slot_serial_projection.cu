// Serial native-order split-K with scalar BF16 writeback and a reusable semaphore.
#include <cuda_runtime_api.h>
#include <cutlass/bfloat16.h>
#include <cutlass/device_kernel.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/gemm/kernel/default_gemm.h>
#include <cutlass/gemm/threadblock/threadblock_swizzle.h>

using BF = cutlass::bfloat16_t;
using Row = cutlass::layout::RowMajor;
using Column = cutlass::layout::ColumnMajor;
using Swizzle = cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<8>;

template<int M, int N, int InstructionK, int Stages>
int launch_serial(const BF* input, const BF* weight, BF* output, int* locks, int lock_count,
                  int rows, int width, int parts, int segment, cudaStream_t stream) {
  using Epilogue = cutlass::epilogue::thread::LinearCombination<BF, 1, float, float>;
  using Device = typename cutlass::gemm::kernel::DefaultGemm<
      BF, Row, 8, BF, Column, 8, BF, Row, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<M, N, 64>,
      cutlass::gemm::GemmShape<64, 64, 64>,
      cutlass::gemm::GemmShape<16, 8, InstructionK>,
      Epilogue, Swizzle, Stages, true, cutlass::arch::OpMultiplyAdd>::GemmKernel;
  const auto problem = cutlass::gemm::GemmCoord(rows, width, 4096);
  const auto tiled = Swizzle().get_tiled_shape(problem, {M, N, 64}, parts);
  if (parts > 1 && (locks == nullptr || tiled.m() * tiled.n() > lock_count)) return -3;
  typename Device::Params params(problem, tiled, {const_cast<BF*>(input), Row(4096)},
      {const_cast<BF*>(weight), Column(4096)}, {output, Row(width)}, {output, Row(width)},
      {1.f, 0.f}, locks);
  params.gemm_k_size = segment;
  constexpr int shared_bytes = sizeof(typename Device::SharedStorage);
  if (shared_bytes >= 48 * 1024) {
    auto status = cudaFuncSetAttribute(cutlass::Kernel<Device>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                       shared_bytes);
    if (status != cudaSuccess) return static_cast<int>(status);
  }
  // Each last split returns its semaphore to zero. The caller serializes launches.
  cutlass::Kernel<Device><<<Swizzle().get_grid_shape(tiled), Device::kThreadCount, shared_bytes, stream>>>(params);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int olmo3_slot_serial_projection(const void* input, const void* weight, void* output,
                                             void* locks, int lock_count, int rows, int width,
                                             int parts, int segment, int tile_m, int tile_n,
                                             int instruction_k, cudaStream_t stream) {
  if (rows < 1 || width < 1 || parts < 1 || segment < 64 || segment % 64 || (parts - 1) * segment >= 4096)
    return -1;
  auto* x = static_cast<const BF*>(input);
  auto* w = static_cast<const BF*>(weight);
  auto* out = static_cast<BF*>(output);
  auto* sem = static_cast<int*>(locks);
  if (instruction_k == 8 && tile_m == 128 && tile_n == 128)
    return launch_serial<128, 128, 8, 2>(x, w, out, sem, lock_count, rows, width, parts, segment, stream);
  if (instruction_k == 8 && tile_m == 256 && tile_n == 128)
    return launch_serial<256, 128, 8, 2>(x, w, out, sem, lock_count, rows, width, parts, segment, stream);
  if (instruction_k == 16 && tile_m == 128 && tile_n == 128)
    return launch_serial<128, 128, 16, 3>(x, w, out, sem, lock_count, rows, width, parts, segment, stream);
  if (instruction_k == 16 && tile_m == 128 && tile_n == 256)
    return launch_serial<128, 256, 16, 3>(x, w, out, sem, lock_count, rows, width, parts, segment, stream);
  return -2;
}
