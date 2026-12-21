// Keep ATen's FP32 RMS order and retain restored BF16 coordinates in shared memory.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace {
using BF = __nv_bfloat16;
constexpr int Width = 4096;
constexpr int HeadWidth = 128;

struct Projection {
  const BF* thin;
  const int* inverse;
  const float* rank;
  const float* diagonal;
  const float* gain;
  BF* output;
  int stride;
  int slot;
  float eps;
};

template <bool Dense>
__device__ BF restored(Projection p, const BF* row, int coord, BF carrier) {
  if constexpr (Dense) {
    return row[coord];
  } else {
    if (coord == p.slot) return carrier;
    const int src = p.inverse[coord];
    return src < 0 ? __float2bfloat16_rn(0.0f) : row[src];
  }
}

__device__ float rounded(float x) {
  return __bfloat162float(__float2bfloat16_rn(x));
}

__device__ float phase(float a, float b, BF cos, BF sin) {
  return __fadd_rn(rounded(__fmul_rn(a, __bfloat162float(cos))),
                  rounded(__fmul_rn(b, __bfloat162float(sin))));
}

__device__ float inverse_rms(float total, float eps) {
  const float input = __fadd_rn(__fmul_rn(total, 1.0f / Width), eps);
  float scale;
  asm("rsqrt.approx.f32 %0, %1;" : "=f"(scale) : "f"(input));
  return scale;
}

__device__ void write_rotated(Projection p, const BF* retained, const BF* cos, const BF* sin, int row,
                              int first, int threads, float scale) {
  BF* output = p.output + row * Width;
  for (int i = first; i < Width / 2; i += threads) {
    const int low_phase = i % (HeadWidth / 2);
    const int high_phase = low_phase + HeadWidth / 2;
    const int low = (i / (HeadWidth / 2)) * HeadWidth + low_phase;
    const int high = low + HeadWidth / 2;
    const float a = rounded(__fmul_rn(p.gain[low], __fmul_rn(__bfloat162float(retained[low]), scale)));
    const float b = rounded(__fmul_rn(p.gain[high], __fmul_rn(__bfloat162float(retained[high]), scale)));
    const float neg_b = __uint_as_float(__float_as_uint(b) ^ 0x80000000u);
    output[low] = __float2bfloat16_rn(phase(a, neg_b, cos[low_phase], sin[low_phase]));
    output[high] = __float2bfloat16_rn(phase(b, a, cos[high_phase], sin[high_phase]));
  }
}

template <bool Dense, int Warps>
__global__ void rms_rope(Projection query, Projection key, const BF* cos, const BF* sin,
                         int rows, int cos_stride, int sin_stride) {
  __shared__ BF retained[Warps][Width];
  const int warp = threadIdx.x / 32;
  const int lane = threadIdx.x % 32;
  const int row = blockIdx.x * Warps + warp;
  if (row >= rows) return;
  const Projection p = blockIdx.y == 0 ? query : key;
  const BF* source = p.thin + row * p.stride;
  BF repair = __float2bfloat16_rn(0.0f);
  if constexpr (!Dense) {
    repair = __float2bfloat16_rn(__fsqrt_rn(__fadd_rn(p.rank[row], p.diagonal[row])));
  }
  float sums[4] = {0, 0, 0, 0};
  // The installed ATen contiguous reduce loads four values per lane. Each
  // accumulator visits one coordinate from each 128-element tile in order.
  #pragma unroll 4
  for (int tile = 0; tile < Width / 128; ++tile) {
    const int start = tile * 128 + 4 * lane;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
      const BF value = restored<Dense>(p, source, start + i, repair);
      retained[warp][start + i] = value;
      const float x = __bfloat162float(value);
      sums[i] = __fadd_rn(sums[i], __fmul_rn(x, x));
    }
  }
  float total = __fadd_rn(__fadd_rn(__fadd_rn(sums[0], sums[1]), sums[2]), sums[3]);
  #pragma unroll
  for (int distance = 16; distance > 0; distance /= 2) {
    total = __fadd_rn(total, __shfl_xor_sync(0xffffffff, total, distance));
  }
  const float scale = inverse_rms(total, p.eps);
  __syncwarp();
  write_rotated(p, retained[warp], cos + row * cos_stride, sin + row * sin_stride, row, lane, 32, scale);
}

template <bool Dense>
__global__ void cta_rms_rope(Projection query, Projection key, const BF* cos, const BF* sin,
                             int cos_stride, int sin_stride) {
  __shared__ BF retained[Width];
  __shared__ float partial[4][32];
  __shared__ float scale;
  const int row = blockIdx.x;
  const int lane = threadIdx.x % 32;
  const int group = threadIdx.x / 32;
  const Projection p = blockIdx.y == 0 ? query : key;
  const BF* source = p.thin + row * p.stride;
  BF repair = __float2bfloat16_rn(0.0f);
  if constexpr (!Dense) {
    repair = __float2bfloat16_rn(__fsqrt_rn(__fadd_rn(p.rank[row], p.diagonal[row])));
  }
  for (int c = threadIdx.x; c < Width; c += 128)
    retained[c] = restored<Dense>(p, source, c, repair);
  __syncthreads();

  // Four warps visit the four independent lane accumulators in parallel.
  float sum = 0.0f;
  #pragma unroll 4
  for (int c = 4 * lane + group; c < Width; c += 128) {
    const float x = __bfloat162float(retained[c]);
    sum = __fadd_rn(sum, __fmul_rn(x, x));
  }
  partial[group][lane] = sum;
  __syncthreads();
  if (group == 0) {
    float total = __fadd_rn(__fadd_rn(__fadd_rn(partial[0][lane], partial[1][lane]),
                                     partial[2][lane]), partial[3][lane]);
    #pragma unroll
    for (int distance = 16; distance > 0; distance /= 2)
      total = __fadd_rn(total, __shfl_xor_sync(0xffffffff, total, distance));
    if (lane == 0) scale = inverse_rms(total, p.eps);
  }
  __syncthreads();
  write_rotated(p, retained, cos + row * cos_stride, sin + row * sin_stride, row, threadIdx.x, 128, scale);
}
}  // namespace

extern "C" int olmo3_slot_shared_rms_rope(
    const BF* q, const BF* k, const int* qi, const int* ki, const float* qr, const float* kr,
    const float* qd, const float* kd, const float* q_gain, const float* k_gain,
    BF* q_out, BF* k_out, const BF* cos, const BF* sin, int rows, int q_stride, int k_stride,
    int q_slot, int k_slot, int cos_stride, int sin_stride, float q_eps, float k_eps,
    int layout, cudaStream_t stream) {
  if (rows < 16 || q_stride < 1 || k_stride < 1 || cos_stride < HeadWidth || sin_stride < HeadWidth)
    return static_cast<int>(cudaErrorInvalidValue);
  const Projection query{q, qi, qr, qd, q_gain, q_out, q_stride, q_slot, q_eps};
  const Projection key{k, ki, kr, kd, k_gain, k_out, k_stride, k_slot, k_eps};
  constexpr int Warps = 4;
  dim3 grid((rows + Warps - 1) / Warps, 2);
  if (layout == 3)
    cta_rms_rope<true><<<dim3(rows, 2), 128, 0, stream>>>(query, key, cos, sin, cos_stride, sin_stride);
  else if (layout == 2)
    cta_rms_rope<false><<<dim3(rows, 2), 128, 0, stream>>>(query, key, cos, sin, cos_stride, sin_stride);
  else if (layout == 1)
    rms_rope<true, Warps><<<grid, 32 * Warps, 0, stream>>>(query, key, cos, sin, rows, cos_stride, sin_stride);
  else
    rms_rope<false, Warps><<<grid, 32 * Warps, 0, stream>>>(query, key, cos, sin, rows, cos_stride, sin_stride);
  return static_cast<int>(cudaGetLastError());
}
