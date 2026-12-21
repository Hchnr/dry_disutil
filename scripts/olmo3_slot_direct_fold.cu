// Reuse the native-order RMS/RoPE arithmetic, folding compact projections at the load.
#include "olmo3_slot_shared_rms_rope.cu"

namespace {

struct FoldedProjection {
  Projection rotary;
  const float* partitions;
  int pitch;
  int parts;
  int order;
  int keep;
};

// Orders match _ordered_fold: FP32 forward, cumulative BF16, BF16 part inputs.
__device__ BF thin_word(FoldedProjection p, int rows, int row, int column) {
  if (p.parts == 0) return p.rotary.thin[row * p.rotary.stride + column];
  const float* origin = p.partitions + row * p.pitch + column;
  const int plane = rows * p.pitch;
  float sum = origin[0];
  if (p.order != 0) sum = rounded(sum);
  for (int i = 1; i < p.parts; ++i) {
    float value = origin[i * plane];
    if (p.order == 2) value = rounded(value);
    sum = __fadd_rn(sum, value);
    if (p.order == 1) sum = rounded(sum);
  }
  return __float2bfloat16_rn(sum);
}

__global__ void direct_fold_rope(FoldedProjection query, FoldedProjection key, const BF* cos, const BF* sin,
                                 int cos_stride, int sin_stride) {
  __shared__ BF retained[Width];
  __shared__ BF repair;
  __shared__ float partial[4][32];
  __shared__ float scale;
  const int rows = gridDim.x;
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int lane = tid % 32;
  const int group = tid / 32;
  const FoldedProjection p = blockIdx.y == 0 ? query : key;
  if (tid < 8) {
    const float term = __bfloat162float(thin_word(p, rows, row, p.keep + tid));
    float sum = __fmul_rn(term, term);
    #pragma unroll
    for (int distance = 4; distance > 0; distance /= 2)
      sum = __fadd_rn(sum, __shfl_xor_sync(0xffu, sum, distance, 8));
    if (tid == 0) repair = __float2bfloat16_rn(__fsqrt_rn(__fadd_rn(sum, p.rotary.diagonal[row])));
  }
  __syncthreads();

  for (int c = tid; c < Width; c += 128) {
    const int from = p.rotary.inverse[c];
    retained[c] = c == p.rotary.slot ? repair :
        from < 0 ? __float2bfloat16_rn(0.0f) : thin_word(p, rows, row, from);
  }
  __syncthreads();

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
    if (lane == 0) scale = inverse_rms(total, p.rotary.eps);
  }
  __syncthreads();
  write_rotated(p.rotary, retained, cos + row * cos_stride, sin + row * sin_stride, row, tid, 128, scale);
}

}  // namespace

extern "C" int olmo3_slot_direct_fold(
    const void* q, const void* k, const int* qi, const int* ki, const float* qd, const float* kd,
    const float* qg, const float* kg, BF* qo, BF* ko, const BF* cos, const BF* sin,
    int rows, int q_pitch, int k_pitch, int q_parts, int k_parts, int q_order, int k_order,
    int q_keep, int k_keep, int q_slot, int k_slot, int cos_stride, int sin_stride,
    float q_eps, float k_eps, cudaStream_t stream) {
  if (rows < 16 || q_pitch < q_keep + 8 || k_pitch < k_keep + 8 ||
      q_parts < 0 || k_parts < 0 || q_parts > 8 || k_parts > 8 ||
      q_order < 0 || k_order < 0 || q_order > 2 || k_order > 2 ||
      cos_stride < HeadWidth || sin_stride < HeadWidth)
    return static_cast<int>(cudaErrorInvalidValue);
  const FoldedProjection query{{static_cast<const BF*>(q), qi, nullptr, qd, qg, qo, q_pitch, q_slot, q_eps},
                                static_cast<const float*>(q), q_pitch, q_parts, q_order, q_keep};
  const FoldedProjection key{{static_cast<const BF*>(k), ki, nullptr, kd, kg, ko, k_pitch, k_slot, k_eps},
                              static_cast<const float*>(k), k_pitch, k_parts, k_order, k_keep};
  direct_fold_rope<<<dim3(rows, 2), 128, 0, stream>>>(query, key, cos, sin, cos_stride, sin_stride);
  return static_cast<int>(cudaGetLastError());
}
