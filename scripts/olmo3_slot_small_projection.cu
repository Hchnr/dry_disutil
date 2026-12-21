// Keep the original split order and tensor instruction while increasing the grid on short inputs.
#define olmo3_slot_projection olmo3_slot_original_projection
#include "olmo3_slot_parallel_projection.cu"
#undef olmo3_slot_projection

template<int M, int N, int WM, int WN, int InstructionK, int Stages>
int launch_small(const BF* x, const BF* w, float* out, int m, int n, int pitch, int k,
                 int parts, int segment, cudaStream_t stream) {
  using Epilogue = cutlass::epilogue::thread::LinearCombination<float, 4, float, float>;
  using Base = cutlass::gemm::kernel::DefaultGemm<
      BF, Row, 8, BF, Column, 8, float, Row, float,
      cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
      cutlass::gemm::GemmShape<M, N, 64>, cutlass::gemm::GemmShape<WM, WN, 64>,
      cutlass::gemm::GemmShape<16, 8, InstructionK>,
      Epilogue, Swizzle, Stages, false, cutlass::arch::OpMultiplyAdd>;
  using Device = cutlass::gemm::kernel::GemmSplitKParallel<typename Base::Mma, typename Base::Epilogue, Swizzle>;
  const auto problem = cutlass::gemm::GemmCoord(m, n, k);
  const auto tiled = Swizzle().get_tiled_shape(problem, {M, N, 64}, parts);
  typename Device::Params params(problem, tiled,
      {const_cast<BF*>(x), Row(k)}, {const_cast<BF*>(w), Column(k)}, {out, Row(pitch)},
      {1.f, 0.f}, int64_t(m) * pitch);
  params.gemm_k_size = segment;
  constexpr int shared_bytes = sizeof(typename Device::SharedStorage);
  if (shared_bytes >= 48 * 1024) {
    const auto status = cudaFuncSetAttribute(cutlass::Kernel<Device>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                             shared_bytes);
    if (status != cudaSuccess) return static_cast<int>(status);
  }
  cutlass::Kernel<Device><<<Swizzle().get_grid_shape(tiled), Device::kThreadCount, shared_bytes, stream>>>(params);
  return static_cast<int>(cudaGetLastError());
}

extern "C" int olmo3_slot_projection(const void* input, const void* weight, void* workspace,
                                     int m, int n, int pitch, int k, int parts, int segment,
                                     int tile_m, int tile_n, int instruction_k, cudaStream_t stream) {
  if (tile_m != 64 && tile_n != 64)
    return olmo3_slot_original_projection(input, weight, workspace, m, n, pitch, k, parts, segment,
                                            tile_m, tile_n, instruction_k, stream);
  if (m < 1 || n < 1 || pitch < n || pitch % 8 || k % 64 || parts < 1 || segment < 64 || segment % 64 ||
      (parts - 1) * segment >= k) return -1;
  auto* x = static_cast<const BF*>(input);
  auto* w = static_cast<const BF*>(weight);
  auto* out = static_cast<float*>(workspace);
  if (instruction_k == 8) {
    if (tile_m == 64 && tile_n == 64)
      return launch_small<64, 64, 32, 32, 8, 2>(x, w, out, m, n, pitch, k, parts, segment, stream);
    if (tile_m == 64 && tile_n == 128)
      return launch_small<64, 128, 32, 64, 8, 2>(x, w, out, m, n, pitch, k, parts, segment, stream);
    if (tile_m == 128 && tile_n == 64)
      return launch_small<128, 64, 64, 32, 8, 2>(x, w, out, m, n, pitch, k, parts, segment, stream);
  }
  if (instruction_k == 16) {
    if (tile_m == 64 && tile_n == 64)
      return launch_small<64, 64, 32, 32, 16, 3>(x, w, out, m, n, pitch, k, parts, segment, stream);
    if (tile_m == 64 && tile_n == 128)
      return launch_small<64, 128, 32, 64, 16, 3>(x, w, out, m, n, pitch, k, parts, segment, stream);
    if (tile_m == 128 && tile_n == 64)
      return launch_small<128, 64, 64, 32, 16, 3>(x, w, out, m, n, pitch, k, parts, segment, stream);
  }
  return -2;
}
