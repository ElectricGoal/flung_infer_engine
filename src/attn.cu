// Flash attention, head_dim 64: 128 block queries vs kv_len cached keys (past + current block).
// No mask inside the range: bidirectional within the block, block-causal by construction of the cache.
#include <cuda_fp8.h>

#include <type_traits>

#include "common.h"
#include "mma.cuh"

namespace {

constexpr int QT = 64, KT = 64, WARPS = 4;

__device__ __forceinline__ int swz(int r, int c) { return r * HD + ((c ^ (r & 7)) << 3); }

// FP8: K/V tiles are copied raw (e4m3) and widened to fp16 in shared memory before the MMAs.
template <bool FP8>
__global__ void __launch_bounds__(WARPS * 32)
    attn_kernel(const half* __restrict__ Q, const void* __restrict__ Kc_, const void* __restrict__ Vc_, half* __restrict__ O,
                int cap, const FwdParams* __restrict__ p) {
  using T = std::conditional_t<FP8, uint8_t, half>;
  constexpr int NBUF = FP8 ? 1 : 2;  // fp16 tiles: double-buffered via cp.async; fp8: raw double buffer below
  __shared__ __align__(16) half sq[QT * HD];
  __shared__ __align__(16) half sk[NBUF][KT * HD];
  __shared__ __align__(16) half sv[NBUF][KT * HD];
  __shared__ __align__(16) uint8_t raw[FP8 ? 2 : 1][2][FP8 ? KT * HD : 16];
  const T* Kc = static_cast<const T*>(Kc_);
  const T* Vc = static_cast<const T*>(Vc_);
  const int h = blockIdx.x, q0 = blockIdx.y * QT;
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int kv_len = p->kv_len;
  const half* q = Q + (static_cast<size_t>(h) * BLK + q0) * HD;
  const T* k = Kc + static_cast<size_t>(h) * cap * HD;
  const T* v = Vc + static_cast<size_t>(h) * cap * HD;

  for (int i = tid; i < QT * 8; i += WARPS * 32) cp_async16(sq + swz(i >> 3, i & 7), q + i * 8);
  auto load_kv = [&](int buf, int t0) {
    if constexpr (FP8) {  // 16 B = 16 elements; rows are 64 B
      for (int i = tid; i < KT * 4; i += WARPS * 32) {
        const size_t off = static_cast<size_t>(t0) * HD + i * 16;
        cp_async16(raw[buf][0] + i * 16, k + off);
        cp_async16(raw[buf][1] + i * 16, v + off);
      }
    } else {
      for (int i = tid; i < KT * 8; i += WARPS * 32) {
        const size_t off = static_cast<size_t>(t0 + (i >> 3)) * HD + (i & 7) * 8;
        cp_async16(sk[buf] + swz(i >> 3, i & 7), k + off);
        cp_async16(sv[buf] + swz(i >> 3, i & 7), v + off);
      }
    }
  };
  // fp8 row exponents follow the [NH][cap][64] codes (kv_layer_bytes)
  const int8_t* kexp = reinterpret_cast<const int8_t*>(Kc + static_cast<size_t>(NH) * cap * HD) + static_cast<size_t>(h) * cap;
  const int8_t* vexp = reinterpret_cast<const int8_t*>(Vc + static_cast<size_t>(NH) * cap * HD) + static_cast<size_t>(h) * cap;
  auto widen = [&](int buf, int t0) {  // raw e4m3 * 2^e -> fp16 swizzled tiles (8 elements per 16 B chunk)
    for (int i = tid; i < KT * 8; i += WARPS * 32) {
      const int r = i >> 3, c = i & 7;
#pragma unroll
      for (int m = 0; m < 2; m++) {
        const half2 sc2 = __float2half2_rn(ldexpf(1.f, (m ? vexp : kexp)[t0 + r]));
        const uint2 src = *reinterpret_cast<const uint2*>(raw[buf][m] + r * HD + c * 8);
        const uint32_t w[2] = {src.x, src.y};
        uint4 dst;
        uint32_t* d = reinterpret_cast<uint32_t*>(&dst);
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(w[j >> 1] >> (16 * (j & 1))), __NV_E4M3);
          d[j] = h2u(__hmul2(u2h(static_cast<uint32_t>(h2.x) | (static_cast<uint32_t>(h2.y) << 16)), sc2));
        }
        *reinterpret_cast<uint4*>((m ? sv[0] : sk[0]) + swz(r, c)) = dst;
      }
    }
  };
  load_kv(0, 0);
  cp_commit();

  const int ntiles = (kv_len + KT - 1) / KT;
  uint32_t qa[4][4];
  float o[8][4] = {};
  float mrow[2] = {-INFINITY, -INFINITY}, lrow[2] = {0.f, 0.f};
  const float sc = 0.125f * 1.4426950408889634f;  // 1/sqrt(64) * log2(e)
  const int g = lane >> 2, tq = lane & 3;

  for (int t = 0; t < ntiles; t++) {
    if (t + 1 < ntiles) load_kv((t + 1) & 1, (t + 1) * KT);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    if constexpr (FP8) {
      widen(t & 1, t * KT);
      __syncthreads();
    }
    if (t == 0) {
#pragma unroll
      for (int ks = 0; ks < 4; ks++) ldmatrix_x4(qa[ks], sq + swz(warp * 16 + (lane & 15), ks * 2 + (lane >> 4)));
    }
    const half* kb = sk[FP8 ? 0 : (t & 1)];
    const half* vb = sv[FP8 ? 0 : (t & 1)];
    float s[8][4] = {};
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int ks2 = 0; ks2 < 2; ks2++) {
        uint32_t b[4];
        ldmatrix_x4(b, kb + swz(j * 8 + (lane & 7), ks2 * 4 + (lane >> 3)));
        mma16816(s[j], qa[2 * ks2], b[0], b[1]);
        mma16816(s[j], qa[2 * ks2 + 1], b[2], b[3]);
      }
    }
    // mask + online softmax (rows g and g+8)
    float mnew[2] = {mrow[0], mrow[1]};
#pragma unroll
    for (int j = 0; j < 8; j++)
#pragma unroll
      for (int e = 0; e < 4; e++) {
        const int key = t * KT + j * 8 + tq * 2 + (e & 1);
        s[j][e] = key < kv_len ? s[j][e] * sc : -INFINITY;
        mnew[e >> 1] = fmaxf(mnew[e >> 1], s[j][e]);
      }
#pragma unroll
    for (int r = 0; r < 2; r++) {
      mnew[r] = fmaxf(mnew[r], __shfl_xor_sync(0xffffffffu, mnew[r], 1));
      mnew[r] = fmaxf(mnew[r], __shfl_xor_sync(0xffffffffu, mnew[r], 2));
    }
    float corr[2], lsum[2] = {0.f, 0.f};
#pragma unroll
    for (int r = 0; r < 2; r++) corr[r] = exp2f(mrow[r] - mnew[r]), mrow[r] = mnew[r];
    uint32_t pa[4][4];
#pragma unroll
    for (int j = 0; j < 8; j++) {
#pragma unroll
      for (int e = 0; e < 4; e++) s[j][e] = exp2f(s[j][e] - mnew[e >> 1]), lsum[e >> 1] += s[j][e];
      // C fragment of keys 8j.. -> A fragment of kstep j/2 (FA2 register reuse)
      pa[j >> 1][(j & 1) * 2 + 0] = h2u(__floats2half2_rn(s[j][0], s[j][1]));
      pa[j >> 1][(j & 1) * 2 + 1] = h2u(__floats2half2_rn(s[j][2], s[j][3]));
    }
#pragma unroll
    for (int r = 0; r < 2; r++) lrow[r] = lrow[r] * corr[r] + lsum[r];
#pragma unroll
    for (int n = 0; n < 8; n++) o[n][0] *= corr[0], o[n][1] *= corr[0], o[n][2] *= corr[1], o[n][3] *= corr[1];
#pragma unroll
    for (int kk = 0; kk < 4; kk++) {
      // A frag order: a0 (row g, keys lo), a1 (row g+8, lo), a2 (row g, hi), a3 (row g+8, hi)
      const uint32_t a[4] = {pa[kk][0], pa[kk][1], pa[kk][2], pa[kk][3]};
#pragma unroll
      for (int n2 = 0; n2 < 4; n2++) {
        uint32_t b[4];
        ldmatrix_x4_trans(b, vb + swz(kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8, n2 * 2 + (lane >> 4)));
        mma16816(o[2 * n2], a, b[0], b[1]);
        mma16816(o[2 * n2 + 1], a, b[2], b[3]);
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int r = 0; r < 2; r++) {
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 1);
    lrow[r] += __shfl_xor_sync(0xffffffffu, lrow[r], 2);
  }
  const int row = q0 + warp * 16 + g;
#pragma unroll
  for (int n = 0; n < 8; n++) {
    const int col = h * HD + n * 8 + tq * 2;
    *reinterpret_cast<half2*>(O + static_cast<size_t>(row) * D + col) = __floats2half2_rn(o[n][0] / lrow[0], o[n][1] / lrow[0]);
    *reinterpret_cast<half2*>(O + static_cast<size_t>(row + 8) * D + col) = __floats2half2_rn(o[n][2] / lrow[1], o[n][3] / lrow[1]);
  }
}

}  // namespace

void attention(const half* Q, const void* Kc, const void* Vc, half* O, int cap, bool fp8, const FwdParams* p,
               cudaStream_t st) {
  if (fp8) attn_kernel<true><<<dim3(NH, BLK / QT), WARPS * 32, 0, st>>>(Q, Kc, Vc, O, cap, p);
  else attn_kernel<false><<<dim3(NH, BLK / QT), WARPS * 32, 0, st>>>(Q, Kc, Vc, O, cap, p);
  CK(cudaGetLastError());
}
