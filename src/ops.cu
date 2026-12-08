// Fused elementwise / normalization kernels around the GEMMs. Residual stream h is fp32 [128, D].
#include <cuda_fp8.h>

#include "common.h"
#include "ops.h"

namespace {

constexpr int ROW_THREADS = 512, PER_T = D / ROW_THREADS;  // 7
static_assert(D % ROW_THREADS == 0);

__device__ __forceinline__ float block_sum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float t = 0.f;
  for (int i = 0; i < nw; i++) t += red[i];
  return t;
}

// y = LN(x) (no affine, eps 1e-6) over D, values held in registers.
__device__ __forceinline__ void layernorm_regs(float (&v)[PER_T], float* red) {
  float s = 0.f;
  for (int i = 0; i < PER_T; i++) s += v[i];
  const float mean = block_sum(s, red) / D;
  float q = 0.f;
  for (int i = 0; i < PER_T; i++) v[i] -= mean, q += v[i] * v[i];
  const float r = rsqrtf(block_sum(q, red) / D + LN_EPS);
  for (int i = 0; i < PER_T; i++) v[i] *= r;
}

// out = (1 + scale) * LN(h) + shift, mod row = p->mod[layer][3*which ..]
__global__ void __launch_bounds__(ROW_THREADS) ln_mod_kernel(const float* __restrict__ h, half* __restrict__ out,
                                                            const FwdParams* __restrict__ p, int layer, int which) {
  __shared__ float red[32];
  const int r = blockIdx.x;
  const half* mod = p->mod + (static_cast<size_t>(layer) * 6 + 3 * which) * D;
  float v[PER_T];
  for (int i = 0; i < PER_T; i++) v[i] = h[static_cast<size_t>(r) * D + threadIdx.x + i * ROW_THREADS];
  layernorm_regs(v, red);
  for (int i = 0; i < PER_T; i++) {
    const int c = threadIdx.x + i * ROW_THREADS;
    out[static_cast<size_t>(r) * D + c] = __float2half((1.f + __half2float(mod[D + c])) * v[i] + __half2float(mod[c]));
  }
}

// norm_out then output_head.norm: LN(LN(h))
__global__ void __launch_bounds__(ROW_THREADS) final_ln_kernel(const float* __restrict__ h, half* __restrict__ out) {
  __shared__ float red[32];
  const int r = blockIdx.x;
  float v[PER_T];
  for (int i = 0; i < PER_T; i++) v[i] = h[static_cast<size_t>(r) * D + threadIdx.x + i * ROW_THREADS];
  layernorm_regs(v, red);
  layernorm_regs(v, red);
  for (int i = 0; i < PER_T; i++) out[static_cast<size_t>(r) * D + threadIdx.x + i * ROW_THREADS] = __float2half(v[i]);
}

__device__ __forceinline__ float sum_splits(const float* C, int splits, size_t stride, size_t i) {
  float a = C[i];
  for (int s = 1; s < splits; s++) a += C[s * stride + i];
  return a;
}

// h (+)= gate * sum_s C[s]   (gate = nullptr: h = sum + bias, the input projection)
__global__ void residual_kernel(float* __restrict__ h, const float* __restrict__ C, int splits,
                                const FwdParams* __restrict__ p, int layer, int which, const float* __restrict__ bias) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(BLK) * D) return;
  const int c = i % D;
  const float a = sum_splits(C, splits, static_cast<size_t>(BLK) * D, i);
  if (bias) {
    h[i] = a + bias[c];
  } else {
    const half* gate = p->mod + (static_cast<size_t>(layer) * 6 + 3 * which + 2) * D;
    h[i] += __half2float(gate[c]) * a;
  }
}

// u = silu(C[:, :FF]) * C[:, FF:]
__global__ void swiglu_kernel(const float* __restrict__ C, int splits, half* __restrict__ u) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<size_t>(BLK) * FF) return;
  const size_t r = i / FF, j = i % FF, stride = static_cast<size_t>(BLK) * 2 * FF;
  const float a = sum_splits(C, splits, stride, r * 2 * FF + j);
  const float b = sum_splits(C, splits, stride, r * 2 * FF + FF + j);
  u[i] = __float2half(a / (1.f + __expf(-a)) * b);
}

// One warp per (token, head, q|k|v): QK-RMSNorm (scale), RoPE on (2i, 2i+1) pairs; write Q [h][tok][64], K/V cache.
__global__ void qkv_post_kernel(const float* __restrict__ C, int splits, const float* __restrict__ qn,
                                const float* __restrict__ kn, const float2* __restrict__ rope, half* __restrict__ Q,
                                void* __restrict__ Kc, void* __restrict__ Vc, int cap, int fp8,
                                const FwdParams* __restrict__ p) {
  const int gw = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (gw >= BLK * NH * 3) return;
  const int tok = gw / (NH * 3), rem = gw % (NH * 3), which = rem / NH, h = rem % NH;
  if (which > 0 && tok >= p->n) return;
  const size_t stride = static_cast<size_t>(BLK) * 3 * D;
  const size_t base = static_cast<size_t>(tok) * 3 * D + which * D + h * HD + 2 * lane;
  float x0 = sum_splits(C, splits, stride, base), x1 = sum_splits(C, splits, stride, base + 1);
  if (which < 2) {
    float ss = x0 * x0 + x1 * x1;
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    const float r = rsqrtf(ss / HD + 1e-6f);
    const float* sc = which == 0 ? qn : kn;
    x0 *= r * sc[2 * lane];
    x1 *= r * sc[2 * lane + 1];
    const float2 cs = rope[static_cast<size_t>(p->pos0 + tok) * (HD / 2) + lane];  // (cos, sin)
    const float y0 = cs.x * x0 - cs.y * x1, y1 = cs.y * x0 + cs.x * x1;
    x0 = y0, x1 = y1;
  }
  const half2 v = __floats2half2_rn(x0, x1);
  if (which == 0) {
    *reinterpret_cast<half2*>(Q + (static_cast<size_t>(h) * BLK + tok) * HD + 2 * lane) = v;
  } else {
    const size_t idx = (static_cast<size_t>(h) * cap + p->past + tok) * HD + 2 * lane;
    void* cache = which == 1 ? Kc : Vc;
    if (fp8) {  // fp8 = 1: per-row power-of-two scale (2: unscaled, e = 0): amax * 2^-e in (224, 448]
      float amax = fmaxf(fabsf(x0), fabsf(x1));
      for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
      const int e = fp8 == 2 || amax == 0.f ? 0 : max(-24, min(7, static_cast<int>(ceilf(log2f(amax / 448.f)))));
      reinterpret_cast<__nv_fp8x2_storage_t*>(cache)[idx / 2] =
          __nv_cvt_float2_to_fp8x2(make_float2(ldexpf(x0, -e), ldexpf(x1, -e)), __NV_SATFINITE, __NV_E4M3);
      if (lane == 0) (static_cast<int8_t*>(cache) + static_cast<size_t>(NH) * cap * HD)[static_cast<size_t>(h) * cap + p->past + tok] = e;
    } else
      *reinterpret_cast<half2*>(static_cast<half*>(cache) + idx) = v;
  }
}

// Clean pass input: x = hint = E'[id] (E' = normalize(E) * 1.2); padding rows zero.
__global__ void clean_embed_kernel(const int* __restrict__ ids, const half* __restrict__ E, half* __restrict__ xin,
                                   const FwdParams* __restrict__ p) {
  const int r = blockIdx.x;
  for (int c = threadIdx.x; c < D; c += blockDim.x) {
    const half v = r < p->n ? E[static_cast<size_t>(ids[r]) * D + c] : __float2half(0.f);
    xin[static_cast<size_t>(r) * 2 * D + c] = v;
    xin[static_cast<size_t>(r) * 2 * D + D + c] = v;
  }
}

}  // namespace

void ln_mod(const float* h, half* out, const FwdParams* p, int layer, int which, cudaStream_t st) {
  ln_mod_kernel<<<BLK, ROW_THREADS, 0, st>>>(h, out, p, layer, which);
}
void final_ln(const float* h, half* out, cudaStream_t st) { final_ln_kernel<<<BLK, ROW_THREADS, 0, st>>>(h, out); }
void residual(float* h, const float* C, int splits, const FwdParams* p, int layer, int which, const float* bias,
              cudaStream_t st) {
  residual_kernel<<<BLK * D / 256, 256, 0, st>>>(h, C, splits, p, layer, which, bias);
}
void swiglu(const float* C, int splits, half* u, cudaStream_t st) {
  swiglu_kernel<<<BLK * FF / 256, 256, 0, st>>>(C, splits, u);
}
void qkv_post(const float* C, int splits, const float* qn, const float* kn, const float2* rope, half* Q, void* Kc,
              void* Vc, int cap, int fp8, const FwdParams* p, cudaStream_t st) {
  qkv_post_kernel<<<BLK * NH * 3 * 32 / 256, 256, 0, st>>>(C, splits, qn, kn, rope, Q, Kc, Vc, cap, fp8, p);
}
void clean_embed(const int* ids, const half* E, half* xin, const FwdParams* p, cudaStream_t st) {
  clean_embed_kernel<<<BLK, 256, 0, st>>>(ids, E, xin, p);
}
