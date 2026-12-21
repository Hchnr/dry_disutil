// Fuse two 4096-wide FP32 energy reductions without changing the native sum tree.
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

using BF = __nv_bfloat16;

namespace {

constexpr int kGroups = 32;
constexpr int kGroupWidth = 128;
constexpr int kWidth = kGroups * kGroupWidth;

__device__ __forceinline__ float squared(BF x) {
  const float value = __bfloat162float(x);
  return __fmul_rn(value, value);
}

__device__ __forceinline__ float short_energy(const BF* carrier) {
  const float a = __fadd_rn(squared(carrier[0]), squared(carrier[4]));
  const float b = __fadd_rn(squared(carrier[1]), squared(carrier[5]));
  const float c = __fadd_rn(squared(carrier[2]), squared(carrier[6]));
  const float d = __fadd_rn(squared(carrier[3]), squared(carrier[7]));
  return __fadd_rn(__fadd_rn(a, c), __fadd_rn(b, d));
}

__global__ void paired_diagonal(const BF* hidden, const float* dq, const float* dk, float* energy_q,
                                float* energy_k, const BF* thin_q, const BF* thin_k, float* rank_q,
                                float* rank_k, int pitch_q, int pitch_k, int keep_q, int keep_k) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  if (tid < kGroups) {
    float q = 0.0f;
    float k = 0.0f;
    // Each lane accumulates terms spaced 32 positions apart, as in GEMV.
    #pragma unroll 16
    for (int i = 0; i < kGroupWidth; ++i) {
      const int col = i * kGroups + tid;
      const float product = squared(hidden[row * kWidth + col]);
      q = __fmaf_rn(product, dq[col], q);
      k = __fmaf_rn(product, dk[col], k);
    }
    for (int offset = 16; offset > 0; offset /= 2) {
      const float other_q = __shfl_down_sync(0xffffffff, q, offset);
      const float other_k = __shfl_down_sync(0xffffffff, k, offset);
      q = __fadd_rn(q, other_q);
      k = __fadd_rn(k, other_k);
    }
    if (tid == 0) {
      energy_q[row] = q;
      energy_k[row] = k;
    }
  } else if (tid == 32 && thin_q != nullptr) {
    rank_q[row] = short_energy(thin_q + row * pitch_q + keep_q);
    rank_k[row] = short_energy(thin_k + row * pitch_k + keep_k);
  }
}

}  // namespace

extern "C" int olmo3_slot_paired_diagonal(const void* hidden, const float* dq, const float* dk, float* energy_q,
                                         float* energy_k, const void* thin_q, const void* thin_k, float* rank_q,
                                         float* rank_k, int rows, int pitch_q, int pitch_k, int keep_q, int keep_k,
                                         cudaStream_t stream) {
  paired_diagonal<<<rows, 128, 0, stream>>>(
      static_cast<const BF*>(hidden), dq, dk, energy_q, energy_k, static_cast<const BF*>(thin_q),
      static_cast<const BF*>(thin_k), rank_q, rank_k, pitch_q, pitch_k, keep_q, keep_k);
  return static_cast<int>(cudaGetLastError());
}
